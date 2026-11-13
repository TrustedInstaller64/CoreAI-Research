#!/usr/bin/env python3
"""Build a sparse/ColBERT candidate from ANE-dumped final hidden states.

The #19 asset exposes only `embed`, `layer_00..23` and `cls`; it has no
sparse/ColBERT head graphs and the runtime has no head implementation. This
script therefore applies the **official FP16 head weights** host-side (CPU
torch, the same operations as `parity_harness.forward_reference`) to the final
hidden states dumped by `BgeParityDumpTests.swift`.

What this validates: the ANE encoder hidden states are sufficient to recover
the official sparse/ColBERT outputs. What it does NOT validate: an ANE/mobile
implementation of the heads (none exists yet), nor head latency/memory.

Hidden dump layout: float16 little-endian, shape (1,1024,1,8192) BC1S.

Usage (bare Terminal, after the Swift dump):
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/host_heads_candidate.py \
    --ref  research-evidence/bge-m3-2026-11-11/ref-impl/results/bge_m3_reference_fp16.json \
    --manifest research-evidence/bge-m3-2026-11-11/parity/results/ane_dump/manifest.json \
    --out research-evidence/bge-m3-2026-11-11/parity/results/candidate_full.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EVIDENCE = Path(__file__).resolve().parents[1]
HF_CONFIG = EVIDENCE / "hf-config"
SPECIAL_IDS = {0, 1, 2, 3}
GRAPH_S = 8192
HIDDEN = 1024


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_head(heads_dir: Path, name: str, in_features: int, out_features: int, dtype: torch.dtype):
    state = torch.load(heads_dir / name, map_location="cpu", weights_only=True)
    linear = torch.nn.Linear(in_features, out_features, bias=True).to(dtype)
    with torch.no_grad():
        linear.weight.copy_(state["weight"].to(dtype))
        linear.bias.copy_(state["bias"].to(dtype))
    linear.eval()
    for p in linear.parameters():
        p.requires_grad_(False)
    return linear


def b64_f16(t: torch.Tensor) -> dict:
    t = t.detach().cpu().contiguous().to(torch.float16)
    return {
        "dtype": "float16",
        "shape": list(t.shape),
        "data_b64": base64.b64encode(t.numpy().tobytes()).decode("ascii"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads-dir", default=str(HF_CONFIG))
    ap.add_argument("--full-colbert", action="store_true",
                    help="store all S-1 rows instead of only valid_tokens-1")
    args = ap.parse_args()

    heads_dir = Path(args.heads_dir)
    if not (heads_dir / "colbert_linear.pt").exists():
        raise SystemExit(f"missing head weights under {heads_dir}")

    dtype = torch.float16  # official M3Embedder use_fp16=True
    colbert = load_head(heads_dir, "colbert_linear.pt", HIDDEN, HIDDEN, dtype)
    sparse = load_head(heads_dir, "sparse_linear.pt", HIDDEN, 1, dtype)

    ref = json.loads(Path(args.ref).read_text())
    ref_by_id = {s["id"]: s for s in ref["samples"]}
    manifest = json.loads(Path(args.manifest).read_text())
    dump_dir = Path(args.manifest).parent

    samples_out = []
    for entry in manifest["samples"]:
        sid = entry["id"]
        dense_path = dump_dir / entry["dense_file"]
        dense = np.fromfile(dense_path, dtype=np.float16)
        if dense.size != HIDDEN:
            raise SystemExit(f"{sid}: dense size {dense.size} != {HIDDEN}")
        out = {
            "id": sid,
            "dense": {
                "dtype": "float16",
                "shape": [HIDDEN],
                "data_b64": base64.b64encode(dense.tobytes()).decode("ascii"),
            },
            "meta": {
                "kind": entry.get("kind", "reference"),
                "token_count": entry.get("token_count"),
                "padded_length": manifest.get("padded_length"),
                "compute": manifest.get("compute"),
                "infer_seconds": entry.get("infer_seconds"),
            },
        }

        if entry.get("kind") == "reference" and entry.get("hidden_file"):
            ref_sample = ref_by_id[sid]
            valid = int(ref_sample["valid_tokens"])
            ref_ids = list(ref_sample["input_ids"])
            if len(ref_ids) > GRAPH_S:
                raise SystemExit(f"{sid}: ids length {len(ref_ids)} > {GRAPH_S}")
            ids = ref_ids + [1] * (GRAPH_S - len(ref_ids))
            if len(ids) != GRAPH_S:
                raise SystemExit(f"{sid}: ids length {len(ids)} != {GRAPH_S}")

            raw = np.fromfile(dump_dir / entry["hidden_file"], dtype=np.float16)
            if raw.size != HIDDEN * GRAPH_S:
                raise SystemExit(f"{sid}: hidden size {raw.size} != {HIDDEN * GRAPH_S}")
            # (1,H,1,S) -> (1,S,H)
            hidden = torch.from_numpy(
                raw.reshape(1, HIDDEN, 1, GRAPH_S).transpose(0, 3, 2, 1).copy()
            ).reshape(1, GRAPH_S, HIDDEN).to(dtype)
            ids_t = torch.tensor([ids], dtype=torch.long)

            with torch.no_grad():
                weights = F.relu(
                    F.linear(hidden, sparse.weight, sparse.bias)
                ).squeeze(-1)

                # ColBERT: skip CLS, keep EOS, per-token L2, pad rows zeroed.
                # The reference implementation normalizes first and then masks
                # (pad rows would be NaN under the official mask-first order).
                vectors = F.linear(hidden[:, 1:], colbert.weight, colbert.bias)
                vectors = F.normalize(vectors, p=2, dim=-1, eps=1e-12)
                keep = (ids_t[:, 1:] != 1).unsqueeze(-1)
                vectors = torch.where(keep, vectors, torch.zeros_like(vectors))

            d: dict[str, float] = {}
            for t in range(GRAPH_S):
                tid = int(ids_t[0, t])
                if tid in SPECIAL_IDS:
                    continue
                w = float(weights[0, t])
                if w <= 0.0:
                    continue
                key = str(tid)
                if w > d.get(key, -math.inf):
                    d[key] = w
            out["sparse"] = d

            rows = GRAPH_S - 1 if args.full_colbert else max(valid - 1, 0)
            out["colbert"] = b64_f16(vectors[0, :rows])
            out["meta"].update({
                "valid_tokens": valid,
                "colbert_rows": rows,
                "heads": "host-side CPU FP16 (official colbert_linear.pt / sparse_linear.pt)",
            })

        samples_out.append(out)

    report = {
        "spec": "Core AI ANE hidden states + host-side official FP16 heads",
        "source_manifest": str(Path(args.manifest)),
        "reference": args.ref,
        "heads_dir": str(heads_dir),
        "dtype": "float16",
        "heads_sha256": {
            "colbert_linear.pt": sha256_file(heads_dir / "colbert_linear.pt"),
            "sparse_linear.pt": sha256_file(heads_dir / "sparse_linear.pt"),
        },
        "caveat": (
            "Sparse/ColBERT are NOT implemented in the Core AI asset or runtime. "
            "This candidate only proves the ANE encoder hidden states reproduce the "
            "official head outputs; it is not an ANE-head parity claim."
        ),
        "samples": samples_out,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), samples={len(samples_out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
