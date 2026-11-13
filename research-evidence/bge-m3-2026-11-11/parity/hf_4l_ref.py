#!/usr/bin/env python3
"""Build an HF 4-layer reference (fp32) for the 4L ANE intermediate gate.

The shipped ref JSON is a 24-layer HF reference and MUST NOT be used directly
for the 4-layer asset. This script loads only embeddings + HF layers 0..3 from
the real checkpoint (mmap), runs the selected reference samples at their stored
lengths (<=512), and writes:
  - ref4l_<id>.json : dense/sparse/colbert in the judge schema (fp32 tensors)
  - hidden4l_<id>.f16 : HF hidden after 4 layers, valid rows (1,V,1024) f16
  - cls4l_<id>.f16 : CLS (1024) f32? stored as f16
Heads are applied in fp32 from the official FP16 head weights.

Memory: fp32 word embeddings (~1 GB) + 4 layers (~0.2 GB) + activations at
seq<=512. Estimate 1.5-2 GB. Run alone; check swap/disk. Do not run a 24L HF
reference here.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import resource
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import XLMRobertaConfig, XLMRobertaModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVIDENCE = HERE.parent
HF_CONFIG = EVIDENCE / "hf-config"
DEFAULT_REF = EVIDENCE / "ref-impl/results/bge_m3_reference_fp16.json"
CHECKPOINT = ROOT / "downloads/bge-m3/model/pytorch_model.bin"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prefix_of(state) -> str:
    for p in ("", "roberta."):
        if f"{p}encoder.layer.0.attention.self.query.weight" in state:
            return p
    raise KeyError("checkpoint prefix not found")


def b64(t: torch.Tensor) -> dict:
    t = t.detach().cpu().contiguous().float()
    return {"dtype": "float32", "shape": list(t.shape),
            "data_b64": base64.b64encode(t.numpy().tobytes()).decode("ascii")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(DEFAULT_REF))
    ap.add_argument("--samples", default="zh_long")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ref = json.loads(Path(args.ref).read_text())
    wanted = {x.strip() for x in args.samples.split(",") if x.strip()}
    samples = [s for s in ref["samples"] if s["id"] in wanted]
    if len(samples) != len(wanted):
        raise SystemExit(f"unknown sample ids; known {[s['id'] for s in ref['samples']]}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    state = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
    prefix = prefix_of(state)
    cfg = XLMRobertaConfig.from_pretrained(str(ROOT / "downloads/bge-m3/model/config.json"))
    cfg.num_hidden_layers = 4
    cfg._attn_implementation = "eager"
    model = XLMRobertaModel(cfg, add_pooling_layer=False)

    subset = {}
    for key, value in state.items():
        if not key.startswith(prefix):
            continue
        local = key[len(prefix):]
        if local.startswith("embeddings.") or any(
                local.startswith(f"encoder.layer.{i}.") for i in range(4)):
            subset[local] = value.to(torch.float32)
    missing, unexpected = model.load_state_dict(subset, strict=False)
    allowed = [k for k in missing if k.startswith("pooler.")]
    bad_missing = [k for k in missing if k not in allowed]
    if bad_missing or unexpected:
        raise SystemExit(f"missing={bad_missing[:5]} unexpected={unexpected[:5]}")
    model = model.to(torch.float32).eval()

    colbert = torch.nn.Linear(1024, 1024)
    sparse = torch.nn.Linear(1024, 1)
    cw = torch.load(HF_CONFIG / "colbert_linear.pt", map_location="cpu", weights_only=True)
    sw = torch.load(HF_CONFIG / "sparse_linear.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        colbert.weight.copy_(cw["weight"].float())
        colbert.bias.copy_(cw["bias"].float())
        sparse.weight.copy_(sw["weight"].float())
        sparse.bias.copy_(sw["bias"].float())
    colbert.eval(); sparse.eval()

    sample_out = []
    for s in samples:
        ids = torch.tensor([s["input_ids"]])
        mask = torch.tensor([s["attention_mask"]])
        valid = int(s["valid_tokens"])
        with torch.no_grad():
            hidden = model(input_ids=ids, attention_mask=mask).last_hidden_state
            cls = hidden[:, 0]
            dense = F.normalize(cls, p=2, dim=-1, eps=1e-12)
            col = F.linear(hidden[:, 1:], colbert.weight, colbert.bias)
            col = F.normalize(col, p=2, dim=-1, eps=1e-12)
            keep = mask[:, 1:].unsqueeze(-1).bool()
            col = torch.where(keep, col, torch.zeros_like(col))
            w = F.relu(F.linear(hidden, sparse.weight, sparse.bias)).squeeze(-1)
        sp: dict[str, float] = {}
        for t in range(w.shape[1]):
            tid = int(ids[0, t])
            if tid in (0, 1, 2, 3):
                continue
            val = float(w[0, t])
            if val <= 0.0:
                continue
            key = str(tid)
            if val > sp.get(key, -1e30):
                sp[key] = val
        entry = {
            "id": s["id"],
            "text": s["text"],
            "input_ids": s["input_ids"],
            "attention_mask": s["attention_mask"],
            "position_ids": s["position_ids"],
            "shape": s["shape"],
            "valid_tokens": valid,
            "n_colbert_tokens": int(col.shape[1]),
            "dense": b64(dense[0]),
            "sparse": sp,
            "colbert": b64(col[0]),
            "layers": 4,
            "dtype_hidden": "float32",
        }
        sample_out.append(entry)
        hidden_valid = hidden[0, :valid].detach().cpu().to(torch.float16)
        hidden_valid.numpy().tofile(out_dir / f"hidden4l_{s['id']}.f16")
        cls[0].detach().cpu().to(torch.float16).numpy().tofile(
            out_dir / f"cls4l_{s['id']}.f16")
        print(f"{s['id']}: valid={valid} hidden={tuple(hidden_valid.shape)} "
              f"rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.0f} MB",
              flush=True)

    ref_out = {
        "spec": "HF 4-layer fp32 reference for the 4L ANE intermediate gate",
        "layers": 4,
        "dtype": "float32",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "samples": sample_out,
    }
    (out_dir / "ref4l.json").write_text(json.dumps(ref_out, ensure_ascii=False))
    print("evidence:", out_dir / "ref4l.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
