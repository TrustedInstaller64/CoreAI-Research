#!/usr/bin/env python3
"""Build a 24-entrypoint C layers asset WITHOUT the mask entrypoint.

The 25-function (mask + 24 layers) export compiled with no ANE regions, while
single-layer C assets are fully ANE. The delivery uses an external/CPU mask, so
this builder adds only layer_00..layer_23 and retests placement.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/export_c_layers24_nomask.py \
    --out-dir research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_layers24_vec_c_nomask_fp16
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


def build_layer(state, prefix, index):
    layer = XLMRobertaEncoderLayerForiOS(
        1024, 16, 4096, layer_norm_eps=1e-5,
        gelu_variant="reauthored", mask_mode="additive_f16", attention_mode="blocked")
    layer.self_attention.sdpa = VectorizedBlockedSDPA(16, 64, BLOCK)
    layer = layer.to(torch.float16)
    layer.load_hf_state_dict(state, f"{prefix}encoder.layer.{index}.")
    return layer.eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    state = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state)
    hidden = torch.zeros(1, 1024, 1, S, dtype=torch.float16)
    mask = torch.zeros(1, S, 1, 1, dtype=torch.float16)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    stats0 = None
    t0 = time.time()
    for i in range(args.start, args.start + args.layers):
        layer = build_layer(state, prefix, i)
        with torch.no_grad():
            ep = torch.export.export(layer, args=(hidden, mask))
            ep = ep.run_decompositions(get_decomp_table())
        stats = _graph_stats(ep)
        if stats0 is None:
            stats0 = stats
        conv.add_exported_program(ep, input_names=["hidden_states", "attention_mask"],
                                  output_names=["out"], entrypoint_name=f"layer_{i:02d}")
        del layer, ep
        print(f"layer_{i:02d} added (nodes {stats['nodes']})", flush=True)
    program = conv.to_coreai()
    asset = out / "bge_m3_encoder_fp16.aimodel"
    if asset.exists():
        import shutil
        shutil.rmtree(asset)
    program.save_asset(asset)
    sha = hashlib.sha256((asset / "main.mlirb").read_bytes()).hexdigest()
    rec = {
        "asset": str(asset), "main_sha256": sha,
        "layers": args.layers, "start": args.start, "S": S, "block": BLOCK,
        "layer_nodes": stats0["nodes"],
        "layer_liveness_mb": stats0["unfused_liveness_peak_mb"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out / "export_report.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
