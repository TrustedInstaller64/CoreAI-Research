#!/usr/bin/env python3
"""Export one single-layer C asset per encoder layer (layer_00..23).

Each asset is a standalone S=8192 graph (hidden_states + attention_mask),
entrypoint "main". Single-layer C assets are fully ANE; the combined 24-function
asset is not, so the validation chain loads these one by one.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/export_c_single_layers.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/Users/TrustedInstaller/Documents/CoreAI")
EVID = ROOT / "research-evidence/bge-m3-2026-11-11"
GRAPH_EXPORT = EVID / "graph-export"
PROBE = EVID / "ane-compiler/probe"
COREAI_PY = ROOT / "coreai-models/python/src"
for p in (COREAI_PY, PROBE, GRAPH_EXPORT):
    sys.path.insert(0, str(p))

from coreai_torch import TorchConverter, get_decomp_table  # noqa: E402
from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS  # noqa: E402
from vec_blocked_reference import VectorizedBlockedSDPA  # noqa: E402
from probe_ane import _graph_stats  # noqa: E402
from qb_parity_check import checkpoint_prefix  # noqa: E402

S = 8192
BLOCK = 256
CHECKPOINT = ROOT / "downloads/bge-m3/model/pytorch_model.bin"
OUT = EVID / "ane-compiler/c_pilot/assets"


def build_layer(state, prefix, index, gelu: str):
    layer = XLMRobertaEncoderLayerForiOS(
        1024, 16, 4096, layer_norm_eps=1e-5,
        gelu_variant=gelu, mask_mode="additive_f16", attention_mode="blocked")
    layer.self_attention.sdpa = VectorizedBlockedSDPA(16, 64, BLOCK)
    layer = layer.to(torch.float16)
    layer.load_hf_state_dict(state, f"{prefix}encoder.layer.{index}.")
    return layer.eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gelu", choices=["reauthored", "exact"], default="reauthored")
    ap.add_argument("--out-assets", default=None)
    args = ap.parse_args()
    out = Path(args.out_assets) if args.out_assets else OUT
    state = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state)
    hidden = torch.zeros(1, 1024, 1, S, dtype=torch.float16)
    mask = torch.zeros(1, S, 1, 1, dtype=torch.float16)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(24):
        asset = out / f"layer{index:02d}_vec_b{BLOCK}_s{S}.aimodel"
        if asset.exists():
            rows.append({"layer": index, "asset": str(asset), "skipped": True})
            print(f"layer_{index:02d} exists", flush=True)
            continue
        layer = build_layer(state, prefix, index, args.gelu)
        with torch.no_grad():
            ep = torch.export.export(layer, args=(hidden, mask))
            ep = ep.run_decompositions(get_decomp_table())
        stats = _graph_stats(ep)
        conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
        conv.add_exported_program(ep, input_names=["hidden_states", "attention_mask"],
                                  output_names=["out"], entrypoint_name="main")
        program = conv.to_coreai()
        program.save_asset(asset)
        sha = hashlib.sha256((asset / "main.mlirb").read_bytes()).hexdigest()
        row = {"layer": index, "asset": str(asset), "sha256": sha,
               "nodes": stats["nodes"], "liveness_mb": stats["unfused_liveness_peak_mb"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out.parent / "single_layers_export.json").write_text(json.dumps({"rows": rows}, indent=1))
    print("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
