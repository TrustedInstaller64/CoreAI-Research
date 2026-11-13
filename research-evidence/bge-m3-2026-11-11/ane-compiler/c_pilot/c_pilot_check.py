#!/usr/bin/env python3
"""Standalone C-candidate check: real layer_00 + VectorizedBlockedSDPA B=256.

Does NOT modify the production builder. Builds the production
``XLMRobertaEncoderLayerForiOS`` (post-LN, reauthored GELU, additive f16 mask)
and replaces only its attention primitive with the head-vectorized exact
blocked attention from ``vec_blocked_reference.py``.

Phases:
  --parity-export : HF layer_00 vs ours (fp32/fp16, seq=1024/valid=896) and
                    export a single-layer S=8192 asset.
  --load-only     : cold preferred-ANE load of that asset; parse manifest.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import plistlib
import resource
import sys
import time
from pathlib import Path

import torch

ROOT = Path("/Users/TrustedInstaller/Documents/CoreAI")
GRAPH_EXPORT = ROOT / "research-evidence/bge-m3-2026-11-11/graph-export"
PROBE = ROOT / "research-evidence/bge-m3-2026-11-11/ane-compiler/probe"
COREAI_PY = ROOT / "coreai-models/python/src"
sys.path.insert(0, str(COREAI_PY))
sys.path.insert(0, str(PROBE))
sys.path.insert(0, str(GRAPH_EXPORT))

from coreai_torch import TorchConverter, get_decomp_table  # noqa: E402
from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS  # noqa: E402
from vec_blocked_reference import VectorizedBlockedSDPA  # noqa: E402
from probe_ane import _graph_stats  # noqa: E402
from qb_parity_check import checkpoint_prefix, build_hf_layers, psnr_cos  # noqa: E402

CHECKPOINT = ROOT / "downloads/bge-m3/model/pytorch_model.bin"
OUT = Path(__file__).resolve().parent
def asset_path(block: int) -> Path:
    return OUT / f"layer00_vec_b{block}_s8192.aimodel"


ASSET = asset_path(256)
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def build_ours(state_dict, prefix: str, dtype: torch.dtype, block: int = 256):
    layer = XLMRobertaEncoderLayerForiOS(
        1024,
        16,
        4096,
        layer_norm_eps=1e-5,
        gelu_variant="reauthored",
        mask_mode="additive_f16",
        attention_mode="blocked",  # keeps the blocked forward path: sdpa(q,k,v,mask)
    )
    layer.self_attention.sdpa = VectorizedBlockedSDPA(16, 64, block)
    layer = layer.to(dtype)
    layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.0.")
    return layer.eval()


def extended_mask(batch: int, seq: int, valid: int, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.zeros(batch, 1, seq, seq, dtype=dtype)
    mask[:, :, :, valid:] = torch.finfo(dtype).min
    return mask


def additive_layer_mask(int_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    m = int_mask.to(dtype).unsqueeze(2).unsqueeze(3)  # (1,S,1,1)
    return (torch.ones_like(m) - m) * -40000.0


def run_case(state_dict, prefix: str, dtype: torch.dtype, seq: int, valid: int, block: int,
             layers: int = 1) -> dict:
    torch.manual_seed(0)
    hf_model = build_hf_layers(state_dict, prefix, layers, dtype)
    torch.manual_seed(0)
    hidden = torch.randn(1, seq, 1024, dtype=dtype)
    int_mask = torch.ones(1, seq, dtype=torch.int32)
    int_mask[:, valid:] = 0
    ext = extended_mask(1, seq, valid, dtype)
    layer_mask = additive_layer_mask(int_mask, dtype)
    # Build one C layer per HF layer (real distinct weights).
    ours = []
    for index in range(layers):
        layer = XLMRobertaEncoderLayerForiOS(1024, 16, 4096, layer_norm_eps=1e-5,
                                             gelu_variant="reauthored", mask_mode="additive_f16",
                                             attention_mode="blocked")
        layer.self_attention.sdpa = VectorizedBlockedSDPA(16, 64, block)
        layer = layer.to(dtype)
        layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.{index}.")
        ours.append(layer.eval())
    with torch.no_grad():
        x_hf = hidden
        for index in range(layers):
            x_hf = hf_model.encoder.layer[index](x_hf, attention_mask=ext)
        x_ours = hidden.permute(0, 2, 1).unsqueeze(2)
        for layer in ours:
            x_ours = layer(x_ours, layer_mask)
        x_ours = x_ours.squeeze(2).permute(0, 2, 1)
    return {
        "dtype": str(dtype).split(".")[-1],
        "layers": layers,
        "seq": seq,
        "valid": valid,
        "all": psnr_cos(x_hf, x_ours),
        "valid_rows": psnr_cos(x_hf[:, :valid], x_ours[:, :valid]),
    }


def export_asset(state_dict, prefix: str, seq: int, valid: int, block: int) -> dict:
    layer = build_ours(state_dict, prefix, torch.float16, block)
    hidden = torch.randn(1, 1024, 1, seq, dtype=torch.float16)
    int_mask = torch.ones(1, seq, dtype=torch.int32)
    int_mask[:, valid:] = 0
    mask = additive_layer_mask(int_mask, torch.float16)
    with torch.no_grad():
        ep = torch.export.export(layer, args=(hidden, mask))
        ep = ep.run_decompositions(get_decomp_table())
    stats = _graph_stats(ep)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    conv.add_exported_program(ep, input_names=["hidden_states", "attention_mask"], output_names=["out"],
                              entrypoint_name="main")
    program = conv.to_coreai()
    asset = asset_path(block)
    if asset.exists():
        import shutil

        shutil.rmtree(asset)
    program.save_asset(asset)
    import hashlib

    h = hashlib.sha256((asset / "main.mlirb").read_bytes()).hexdigest()
    return {"asset": str(asset), "main_sha256": h,
            "nodes": stats["nodes"], "max_rank": stats["max_rank"],
            "view_like_ops": stats["view_like_ops"],
            "liveness_mb": stats["unfused_liveness_peak_mb"],
            "residual_named_ops": stats["residual_named_ops"],
            "ops_top": stats["ops_top"],
            "asset_mb": round(sum(p.stat().st_size for p in asset.rglob("*") if p.is_file()) / 1e6, 2)}


async def _load(block: int) -> dict:
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, SpecializationOptions

    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    asset = asset_path(block)
    t = time.monotonic()
    async with AIModelAsset.load(asset).executable(opts) as model:
        fn = model.load_function("main")
        load_s = round(time.monotonic() - t, 2)
        return {"load_s": load_s, "inputs": list(fn.desc.input_names),
                "functions": [n for n in dir(model) if n.startswith("load_")], "rss_mb": round(_rss_mb(), 1)}


def load_only(block: int) -> dict:
    asset = asset_path(block)
    out = asyncio.run(_load(block))
    out["asset"] = str(asset)
    out["max_rss_mb"] = round(_rss_mb(), 1)
    h = (asset / "main.hash").read_bytes().hex()
    out["main_hash"] = h
    pls = list(Path("/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache").glob(f"**/{h}/*/model.aimodelx/**/manifest.plist"))
    if pls:
        pl = plistlib.loads(pls[0].read_bytes())
        s = json.dumps(pl)
        pv = pl.get("Package Version", {}).get("7.0.63", {})
        ar = pv.get("ANERegionsHash", {})
        out["manifest"] = pls[0].as_posix()
        out["manifest_flags"] = [k for k in ("fullyPlacedOnANE", "noGPUActivity", "ane.calleeName", "ANE_region")
                                 if k in s]
        out["aner_regions_hash"] = ar
        out["aner_nonempty"] = bool(ar) and EMPTY_SHA not in json.dumps(ar).lower()
    else:
        out["manifest"] = None
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["parity-export", "load-only"], required=True)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--valid", type=int, default=896)
    ap.add_argument("--export-seq", type=int, default=8192)
    ap.add_argument("--export-valid", type=int, default=7168)
    ap.add_argument("--block", type=int, default=256)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out_path = args.out or OUT / ("report.json" if args.phase == "parity-export" else "load.json")
    if args.phase == "load-only":
        rec = load_only(args.block)
    else:
        state_dict = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
        prefix = checkpoint_prefix(state_dict)
        report = {"checkpoint": str(args.checkpoint), "prefix": prefix, "block": args.block,
                  "cases": []}
        for layers in (1, 4):
            for dtype in (torch.float32, torch.float16):
                report["cases"].append(run_case(state_dict, prefix, dtype, args.seq, args.valid, args.block, layers))
                print(json.dumps(report["cases"][-1]), flush=True)
        report["export"] = export_asset(state_dict, prefix, args.export_seq, args.export_valid, args.block)
        rec = report
    out_path.write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2)[:4000])


if __name__ == "__main__":
    main()
