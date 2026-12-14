#!/usr/bin/env python3
"""Train an ANE-friendly gated pooling aggregator over BGE-M3 chunk vectors.

Input:  [B, N, 1024] chunk CLS embeddings + [B, N] mask
Output: [B, 1024] doc embedding, L2-normalized
Target: full-8192 GPU teacher dense (L2-normalized)

The model uses only Linear/GELU/softmax/reduce/LayerNorm so it can be exported
to a fixed-shape fp16 Core AI asset later.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedPooler(nn.Module):
    def __init__(self, dim: int = 1024, hidden: int = 256, out_dim: int = 1024):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        self.out = nn.Linear(dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        pooled = (x * weights.unsqueeze(-1)).sum(dim=1)
        return F.normalize(self.norm(self.out(pooled)), dim=-1)


class LinearPooler(nn.Module):
    """Learned weighted mean with only dim+1 parameters."""

    def __init__(self, dim: int = 1024, **_):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(x).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=1)
        pooled = (x * weights.unsqueeze(-1)).sum(dim=1)
        return F.normalize(pooled, dim=-1)


def mean_baseline(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.float().unsqueeze(-1)
    pooled = (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
    return F.normalize(pooled, dim=-1)


def evaluate(model, x, mask, target):
    model.eval()
    with torch.inference_mode():
        pred = model(x, mask)
        cos = (pred * target).sum(dim=1)
        base = (mean_baseline(x, mask) * target).sum(dim=1)
    return {
        "cos_mean": float(cos.mean()),
        "cos_min": float(cos.min()),
        "cos_max": float(cos.max()),
        "baseline_mean": float(base.mean()),
        "baseline_min": float(base.min()),
        "baseline_max": float(base.max()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", choices=["mlp", "linear"], default="mlp")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data = np.load(args.data)
    doc_ids = [str(x) for x in data["doc_ids"]]
    x_np = data["chunk_emb"].astype(np.float32)
    mask_np = data["chunk_mask"].astype(bool)
    y_np = data["teacher_dense"].astype(np.float32)
    if len(doc_ids) != len(x_np) or len(doc_ids) != len(y_np):
        raise SystemExit("array length mismatch")

    order = np.random.permutation(len(doc_ids))
    val_n = max(1, int(round(len(doc_ids) * args.val_frac)))
    val_idx = order[:val_n]
    train_idx = order[val_n:]
    if len(train_idx) == 0:
        raise SystemExit("empty train split")

    device = args.device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    x = torch.from_numpy(x_np).to(device)
    mask = torch.from_numpy(mask_np).to(device)
    y = torch.from_numpy(y_np).to(device)
    y = F.normalize(y, dim=-1)

    def subset(idx):
        i = torch.from_numpy(np.asarray(idx, dtype=np.int64)).to(device)
        return x[i], mask[i], y[i]

    xtr, mtr, ytr = subset(train_idx)
    xva, mva, yva = subset(val_idx)

    model_cls = GatedPooler if args.arch == "mlp" else LinearPooler
    model = model_cls(
        dim=x_np.shape[-1], hidden=args.hidden, out_dim=y_np.shape[-1]
    ).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best = -1.0
    best_state = None
    bad = 0
    history = []
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(train_idx), device=device)
        total = 0.0
        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            bx, bm, by = xtr[idx], mtr[idx], ytr[idx]
            pred = model(bx, bm)
            loss = (1.0 - (pred * by).sum(dim=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        train_loss = total / len(train_idx)
        va = evaluate(model, xva, mva, yva)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_cos_mean": va["cos_mean"],
                "val_cos_min": va["cos_min"],
                "val_baseline_mean": va["baseline_mean"],
            }
        )
        if va["cos_mean"] > best + 1e-6:
            best = va["cos_mean"]
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            bad = 0
        else:
            bad += 1
        if epoch == 1 or epoch % 10 == 0 or bad == 0:
            print(
                f"epoch {epoch:3d} loss {train_loss:.6f} "
                f"val {va['cos_mean']:.6f} min {va['cos_min']:.6f} "
                f"base {va['baseline_mean']:.6f} best {best:.6f}",
                flush=True,
            )
        if bad >= args.patience and len(train_idx) > 50:
            print(f"early stop at {epoch}", flush=True)
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    train = evaluate(model, xtr, mtr, ytr)
    val = evaluate(model, xva, mva, yva)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "arch": args.arch,
                "dim": x_np.shape[-1],
                "hidden": args.hidden,
                "out_dim": y_np.shape[-1],
                "max_chunks": x_np.shape[1],
                "normalize": True,
            },
            "train_docs": int(len(train_idx)),
            "val_docs": int(len(val_idx)),
            "best_val_cos_mean": best,
        },
        out / "pooler.pt",
    )
    result = {
        "data": str(Path(args.data).resolve()),
        "device": device,
        "threads": torch.get_num_threads(),
        "params": int(params),
        "train_docs": int(len(train_idx)),
        "val_docs": int(len(val_idx)),
        "epochs_run": len(history),
        "elapsed_seconds": round(time.time() - t0, 2),
        "train": train,
        "val": val,
        "best_val_cos_mean": best,
        "history": history,
    }
    (out / "train_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
