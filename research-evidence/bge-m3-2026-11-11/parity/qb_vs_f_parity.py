#!/usr/bin/env python3
"""Layer-level implementation parity: Q-B (Bidi tiled) vs F (blocked).

This is a PRE-CHECK for #36 quality matrix ① and does NOT replace the asset-level
Q-B vs F comparison. It reuses the #34 layer emulation:
  - same real weights (mmap checkpoint), same hidden input, same int mask,
  - stacks of N encoder layers at S=1024 / valid=896,
  - F stack: attention_mode="blocked"; Q-B stack: attention_mode="bidi_tiled".
Outputs PSNR / cosine / max_abs / mean_abs for all and valid rows.

Baselines are separate:
  - this script: Q-B vs F (implementation parity, same FP16 math),
  - qb_parity_report_vs_hf_s1024.json: Q-B vs HF (numerical baseline).

Do not run under memory pressure. The checkpoint is mmap'd; two 4-layer stacks
at fp16 plus activations are ~1 GB peak. Run in a bare Terminal with swap
headroom, or after #34/#35 finishes.

Usage:
  PYTHONPATH=coreai-models/python/src deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/qb_vs_f_parity.py \
    --layers 1,4 --dtype fp16 --seq 1024 --valid 896 \
    --out research-evidence/bge-m3-2026-11-11/parity/results/qb_vs_f_layer_report.json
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

from qb_parity_check import CHECKPOINT, checkpoint_prefix, psnr_cos  # noqa: E402
from coreai_models.models.ios.xlmr_encoder import (  # noqa: E402
    XLMRobertaEncoderLayerForiOS,
    XLMRobertaMaskForiOS,
)


def build_stack(state_dict, prefix: str, layers: int, dtype, mask_mode: str, attention_mode: str):
    modules = []
    for index in range(layers):
        layer = XLMRobertaEncoderLayerForiOS(
            1024,
            16,
            4096,
            block_size=1024,
            layer_norm_eps=1e-5,
            gelu_variant="reauthored",
            mask_mode=mask_mode,
            attention_mode=attention_mode,
            query_tile_size=256,
        ).to(dtype)
        layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.{index}.")
        modules.append(layer.eval())
    return modules


def run_stack(modules, hidden_bcl: torch.Tensor, layer_mask: torch.Tensor) -> torch.Tensor:
    x = hidden_bcl
    with torch.no_grad():
        for layer in modules:
            x = layer(x, layer_mask)
    return x.squeeze(2).permute(0, 2, 1)


def layer_mask_for(mask_mode: str, int_mask: torch.Tensor, dtype) -> torch.Tensor:
    if mask_mode == "additive_f16":
        return XLMRobertaMaskForiOS().to(dtype)(int_mask)
    return int_mask


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--layers", default="1,4")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--valid", type=int, default=896)
    ap.add_argument("--q-attention-mode", choices=["bidi_tiled", "vec_blocked"],
                    default="bidi_tiled",
                    help="Q-B uses bidi_tiled; C uses vec_blocked")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    layer_counts = [int(x) for x in args.layers.split(",") if x.strip()]
    state_dict = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state_dict)

    int_mask = torch.ones(1, args.seq, dtype=torch.int32)
    int_mask[:, args.valid:] = 0

    cases = {}
    for layers in layer_counts:
        torch.manual_seed(0)
        hidden = torch.randn(1, args.seq, 1024, dtype=dtype)
        hidden_bcl = hidden.permute(0, 2, 1).unsqueeze(2)

        # Production interface: F int32, Q-B additive_f16.
        qmode = args.q_attention_mode
        f = build_stack(state_dict, prefix, layers, dtype, "int32", "blocked")
        q = build_stack(state_dict, prefix, layers, dtype, "additive_f16", qmode)
        y_f = run_stack(f, hidden_bcl, layer_mask_for("int32", int_mask, dtype))
        y_q = run_stack(q, hidden_bcl, layer_mask_for("additive_f16", int_mask, dtype))
        cases[f"layers{layers}_fp16_production_masks"] = {
            "all": psnr_cos(y_f, y_q),
            "valid": psnr_cos(y_f[:, : args.valid], y_q[:, : args.valid]),
            "baseline": f"F blocked/int32 vs {qmode}/additive_f16",
        }

        # Same mask representation: both additive_f16 (isolates attention mode).
        q2 = build_stack(state_dict, prefix, layers, dtype, "additive_f16", qmode)
        f2 = build_stack(state_dict, prefix, layers, dtype, "additive_f16", "blocked")
        y_f2 = run_stack(f2, hidden_bcl, layer_mask_for("additive_f16", int_mask, dtype))
        y_q2 = run_stack(q2, hidden_bcl, layer_mask_for("additive_f16", int_mask, dtype))
        cases[f"layers{layers}_fp16_same_additive_mask"] = {
            "all": psnr_cos(y_f2, y_q2),
            "valid": psnr_cos(y_f2[:, : args.valid], y_q2[:, : args.valid]),
            "baseline": f"F blocked/additive_f16 vs {qmode}/additive_f16",
        }
        print(f"[case] layers{layers} done", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "spec": "Layer-level Q-B vs F implementation parity (pre-check, not asset-level)",
        "checkpoint": str(args.checkpoint),
        "prefix": prefix,
        "seq": args.seq,
        "valid": args.valid,
        "dtype": args.dtype,
        "q_attention_mode": args.q_attention_mode,
        "thresholds": {"psnr_db_min": 60.0, "cosine_min": 0.99999},
        "note": (
            "Same real weights/hidden/mask pattern. Q-B vs F is implementation parity; "
            "Q-B vs HF lives in qb_parity_report_vs_hf_s1024.json. Asset-level 24-layer "
            "comparison still required by #36."
        ),
        "cases": cases,
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for name, c in cases.items():
        m = c["valid"]
        ok = m["psnr_db"] >= 60.0 and m["cosine"] >= 0.99999
        print(f"{name}: valid psnr={m['psnr_db']:.2f}dB cos={m['cosine']:.8f} "
              f"max_abs={m['max_abs']:.6f} -> {'PASS' if ok else 'FAIL'} (pre-check)")
    print("evidence:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
