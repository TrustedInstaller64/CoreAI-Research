#!/usr/bin/env python3
"""Calibration: F production layer (blocked/int32) vs HF, 1L/4L at S=1024.

Purpose (team-lead request): decide whether the Q-B 4L fp16 56 dB is normal
FP16 accumulation or an implementation issue. This script computes the F
baseline with the same hidden/mask/weights at the same shape, so the two
numbers are comparable.

Baselines stay separate:
  - this script: F vs HF,
  - qb_parity_report_vs_hf_s1024.json: Q-B vs HF,
  - qb_vs_f_parity.py: Q-B/C vs F.
No threshold is changed; both Gate A minimum (50 dB) and strict (60 dB /
cos 0.99999) are reported.

Do not run under memory pressure. Checkpoint is mmap'd; 4-layer stacks are
~1-2 GB peak with activations. Run alone in a bare Terminal.

Usage:
  PYTHONPATH=coreai-models/python/src deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/f_vs_hf_parity.py \
    --layers 1,4 --dtype fp16 --seq 1024 --valid 896 \
    --out research-evidence/bge-m3-2026-11-11/parity/results/f_vs_hf_layer_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
GRAPH_EXPORT = HERE.parent / "graph-export"
sys.path.insert(0, str(GRAPH_EXPORT))
sys.path.insert(0, str(HERE.parents[2] / "coreai-models/python/src"))

from qb_parity_check import (  # noqa: E402
    CHECKPOINT,
    build_hf_layers,
    checkpoint_prefix,
    extended_mask,
    psnr_cos,
)
from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS  # noqa: E402


def build_f_stack(state_dict, prefix: str, layers: int, dtype):
    modules = []
    for index in range(layers):
        layer = XLMRobertaEncoderLayerForiOS(
            1024,
            16,
            4096,
            layer_norm_eps=1e-5,
            gelu_variant="reauthored",
            mask_mode="int32",
            attention_mode="blocked",
        ).to(dtype)
        layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.{index}.")
        modules.append(layer.eval())
    return modules


def run_f(modules, hidden_bcl: torch.Tensor, int_mask: torch.Tensor) -> torch.Tensor:
    x = hidden_bcl
    with torch.no_grad():
        for layer in modules:
            x = layer(x, int_mask)
    return x.squeeze(2).permute(0, 2, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--layers", default="1,4")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--valid", type=int, default=896)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    layer_counts = [int(x) for x in args.layers.split(",") if x.strip()]
    state_dict = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state_dict)

    int_mask = torch.ones(1, args.seq, dtype=torch.int32)
    int_mask[:, args.valid:] = 0
    ext = extended_mask(1, args.seq, args.valid, dtype)

    cases = {}
    for layers in layer_counts:
        torch.manual_seed(0)
        hidden = torch.randn(1, args.seq, 1024, dtype=dtype)
        hidden_bcl = hidden.permute(0, 2, 1).unsqueeze(2)

        hf = build_hf_layers(state_dict, prefix, layers, dtype)
        with torch.no_grad():
            x_hf = hidden
            for index in range(layers):
                x_hf = hf.encoder.layer[index](x_hf, attention_mask=ext)

        f = build_f_stack(state_dict, prefix, layers, dtype)
        y_f = run_f(f, hidden_bcl, int_mask)

        cases[f"layers{layers}_{args.dtype}"] = {
            "all": psnr_cos(x_hf, y_f),
            "valid": psnr_cos(x_hf[:, : args.valid], y_f[:, : args.valid]),
            "baseline": "F blocked/int32 vs HF eager",
        }
        print(f"[case] layers{layers} done", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "spec": "F production layer emulation vs HF calibration (team-lead request)",
        "checkpoint": str(args.checkpoint),
        "prefix": prefix,
        "seq": args.seq,
        "valid": args.valid,
        "dtype": args.dtype,
        "thresholds": {
            "gate_a_min_psnr_db": 50.0,
            "strict_psnr_db": 60.0,
            "strict_cosine": 0.99999,
        },
        "note": (
            "Layer emulation, not the asset runtime. Compare with the Q-B vs HF "
            "report at the same S=1024/valid=896 to separate FP16 accumulation "
            "from implementation error."
        ),
        "cases": cases,
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for name, c in cases.items():
        m = c["valid"]
        strict = m["psnr_db"] >= 60.0 and m["cosine"] >= 0.99999
        minimum = m["psnr_db"] >= 50.0
        print(
            f"{name}: valid psnr={m['psnr_db']:.2f}dB cos={m['cosine']:.8f} "
            f"max_abs={m['max_abs']:.6f} | 50dB={'PASS' if minimum else 'FAIL'} "
            f"60/0.99999={'PASS' if strict else 'FAIL'}"
        )
    print("evidence:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
