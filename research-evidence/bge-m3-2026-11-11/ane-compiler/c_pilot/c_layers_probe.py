#!/usr/bin/env python3
"""Validate the C candidate on additional real layers at exact 8192.

For each requested layer: build the C layer with real weights, export a
single-layer S=8192 asset, cold-load on ANE, run on the asset's own layer input
from the exact8192 dump, and compare to HF full-eager and the current Bidi
layer output.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/c_layers_probe.py --layers 0,11
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/Users/TrustedInstaller/Documents/CoreAI")
EVID = ROOT / "research-evidence/bge-m3-2026-11-11"
GRAPH_EXPORT = EVID / "graph-export"
PROBE = EVID / "ane-compiler/probe"
REF_IMPL = EVID / "ref-impl"
COREAI_PY = ROOT / "coreai-models/python/src"
for p in (COREAI_PY, PROBE, GRAPH_EXPORT, REF_IMPL):
    sys.path.insert(0, str(p))

from coreai_torch import TorchConverter, get_decomp_table  # noqa: E402
from coreai.authoring import AIModelAsset  # noqa: E402
from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions  # noqa: E402
from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS  # noqa: E402
from vec_blocked_reference import VectorizedBlockedSDPA  # noqa: E402
from probe_ane import _graph_stats  # noqa: E402
from qb_parity_check import checkpoint_prefix  # noqa: E402
from ane_full_probe import cold_load, manifest_for  # noqa: E402
from bge_m3_ref import BgeM3RefModel, RefConfig, functional_layer  # noqa: E402

S = 8192
BLOCK = 256
CHECKPOINT = ROOT / "downloads/bge-m3/model/pytorch_model.bin"
DUMPS = EVID / "parity/results/exact8192_gate/layers"
OUT = EVID / "ane-compiler/c_pilot/c_layers_probe.json"


def build_c(state, prefix, layer_index, dtype=torch.float16):
    layer = XLMRobertaEncoderLayerForiOS(
        1024, 16, 4096, layer_norm_eps=1e-5,
        gelu_variant="reauthored", mask_mode="additive_f16", attention_mode="blocked")
    layer.self_attention.sdpa = VectorizedBlockedSDPA(16, 64, BLOCK)
    layer = layer.to(dtype)
    layer.load_hf_state_dict(state, f"{prefix}encoder.layer.{layer_index}.")
    return layer.eval()


def metrics(a, b):
    a = a.astype(np.float32); b = b.astype(np.float32)
    d = a - b; mse = float(np.mean(d * d))
    psnr = float("inf") if mse == 0 else float(10 * np.log10(1 / mse))
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = np.divide(num, den, out=np.ones_like(num), where=den > 0)
    return {"psnr_db": psnr, "cos_mean": float(cos.mean()),
            "cos_min": float(cos.min()), "max_abs": float(np.abs(d).max())}


def run_c(asset, x_bc1s, mask):
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())

    async def go():
        async with AIModelAsset.load(asset).executable(opts) as model:
            fn = model.load_function("main")
            out = await fn({"hidden_states": NDArray(x_bc1s), "attention_mask": NDArray(mask)})
            return next(iter(out.values())).numpy().astype(np.float16)
    return asyncio.run(go())[0, :, 0, :].T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", default="0,11")
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x.strip()]

    state = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state)
    md = ROOT / "downloads/bge-m3/model"
    cfg = RefConfig.from_json(md / "config.json")
    hf = BgeM3RefModel(cfg).to(torch.float16)
    hf.load_state_dict(state, strict=False)
    hf.eval()

    mask = torch.zeros(1, S, 1, 1, dtype=torch.float16).numpy()
    rows = []
    for idx in layers:
        prev = "emb" if idx == 0 else f"layer_{idx-1:02d}"
        x = np.fromfile(DUMPS / f"{prev}_zh_exact8192.f16", dtype=np.float16).reshape(S, 1024)
        x_bc1s = x.T.reshape(1, 1024, 1, S).astype(np.float16)
        layer = build_c(state, prefix, idx)
        hidden = torch.zeros(1, 1024, 1, S, dtype=torch.float16)
        m = torch.from_numpy(mask)
        with torch.no_grad():
            ep = torch.export.export(layer, args=(hidden, m))
            ep = ep.run_decompositions(get_decomp_table())
        stats = _graph_stats(ep)
        conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
        conv.add_exported_program(ep, input_names=["hidden_states", "attention_mask"],
                                  output_names=["out"], entrypoint_name="main")
        program = conv.to_coreai()
        asset = EVID / f"ane-compiler/c_pilot/assets/layer{idx:02d}_vec_b{BLOCK}_s{S}.aimodel"
        asset.parent.mkdir(parents=True, exist_ok=True)
        if asset.exists():
            import shutil
            shutil.rmtree(asset)
        program.save_asset(asset)
        sha = hashlib.sha256((asset / "main.mlirb").read_bytes()).hexdigest()
        loaded = asyncio.run(cold_load(asset, "main"))
        man = manifest_for(asset)
        c_out = run_c(asset, x_bc1s, mask)
        cur = np.fromfile(DUMPS / f"layer_{idx:02d}_zh_exact8192.f16", dtype=np.float16).reshape(S, 1024)
        with torch.inference_mode():
            hf_out = functional_layer(
                hf.encoder.layer[idx], torch.from_numpy(x).unsqueeze(0).to(torch.float16),
                cfg.num_attention_heads, None).float().squeeze(0).numpy()
        row = {
            "layer": idx, "asset": str(asset), "asset_sha256": sha,
            "nodes": stats["nodes"], "liveness_mb": stats["unfused_liveness_peak_mb"],
            "cold_load_s": loaded.get("load_s"),
            "manifest": {"fully": man.get("fully"), "nogpu": man.get("nogpu"),
                         "aner_nonempty": man.get("aner_nonempty")},
            "c_vs_hf": metrics(c_out, hf_out),
            "current_bidi_vs_hf": metrics(cur, hf_out),
            "c_vs_current_bidi": metrics(c_out, cur),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    OUT.write_text(json.dumps({"S": S, "block": BLOCK, "rows": rows}, indent=1))
    print("evidence:", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
