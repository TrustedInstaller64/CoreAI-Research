#!/usr/bin/env python3
"""C candidate (vec-blocked exact online softmax) on real layer_23 at exact 8192.

1. Builds layer_23 with real HF weights, replacing Bidi SDPA with
   VectorizedBlockedSDPA(16,64,block=256).
2. Exports a single-layer S=8192 asset (all-valid additive f16 mask), cold-loads
   with preferred ANE, and parses the manifest.
3. Runs it on the asset's own layer_22 input (exact 8192 valid tokens) and
   compares to HF layer_23 full-eager and to the current Bidi asset layer_23.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/c_layer23_exact8192.py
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
from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS  # noqa: E402
from vec_blocked_reference import VectorizedBlockedSDPA  # noqa: E402
from probe_ane import _graph_stats  # noqa: E402
from qb_parity_check import checkpoint_prefix  # noqa: E402
from ane_full_probe import cold_load, manifest_for  # noqa: E402
from bge_m3_ref import BgeM3RefModel, RefConfig, functional_layer  # noqa: E402

LAYER = 23
S = 8192
BLOCK = 256
CHECKPOINT = ROOT / "downloads/bge-m3/model/pytorch_model.bin"
ASSET = EVID / f"ane-compiler/c_pilot/assets/layer{LAYER:02d}_vec_b{BLOCK}_s{S}.aimodel"
LAYER_DUMP = EVID / f"parity/results/exact8192_gate/layers/layer_{LAYER-1:02d}_zh_exact8192.f16"
CUR_ASSET_OUT = EVID / f"parity/results/exact8192_gate/layers/layer_{LAYER:02d}_zh_exact8192.f16"
OUT = EVID / "ane-compiler/c_pilot/c_layer23_exact8192.json"


class LNChunked(torch.nn.Module):
    """fp16 LayerNorm with chunked (tree-like) sums; no fp32 ops."""

    def __init__(self, dim: int, chunks: int = 8, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dim, 1, 1))
        self.bias = torch.nn.Parameter(torch.zeros(1, dim, 1, 1))
        self.chunks = chunks
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        k = self.chunks
        xc = x.reshape(1, k, c // k, 1, x.shape[3])
        mean = xc.sum(dim=2).sum(dim=1, keepdim=True) / c
        xc2 = (x - mean)
        var = (xc2 * xc2).reshape(1, k, c // k, 1, x.shape[3]).sum(dim=2).sum(dim=1, keepdim=True) / c
        inv = torch.rsqrt(var + self.eps)
        return xc2 * inv * self.weight + self.bias


def replace_ln(layer, chunks: int) -> None:
    for name in ("attention_layer_norm", "output_layer_norm"):
        old = getattr(layer, name)
        new = LNChunked(old.weight.shape[1], chunks=chunks, eps=1e-5).to(old.weight.dtype)
        with torch.no_grad():
            new.weight.copy_(old.weight)
            new.bias.copy_(old.bias)
        setattr(layer, name, new)


def build_c_layer(state_dict, prefix: str, dtype=torch.float16, gelu: str = "reauthored",
                  ln: str = "default"):
    layer = XLMRobertaEncoderLayerForiOS(
        1024, 16, 4096, layer_norm_eps=1e-5,
        gelu_variant=gelu, mask_mode="additive_f16", attention_mode="blocked")
    layer.self_attention.sdpa = VectorizedBlockedSDPA(16, 64, BLOCK)
    layer = layer.to(dtype)
    layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.{LAYER}.")
    if ln == "chunked":
        replace_ln(layer, chunks=8)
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--gelu", choices=["reauthored", "exact"], default="reauthored")
    ap.add_argument("--ln", choices=["default", "chunked"], default="default")
    args = ap.parse_args()
    asset = ASSET.parent / f"layer{LAYER:02d}_vec_b{BLOCK}_s{S}_{args.gelu}_{args.ln}.aimodel"
    out = OUT.parent / f"c_layer23_exact8192_{args.gelu}_{args.ln}.json"

    state = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state)
    layer = build_c_layer(state, prefix, gelu=args.gelu, ln=args.ln)

    hidden = torch.zeros(1, 1024, 1, S, dtype=torch.float16)
    mask = torch.zeros(1, S, 1, 1, dtype=torch.float16)
    with torch.no_grad():
        ep = torch.export.export(layer, args=(hidden, mask))
        ep = ep.run_decompositions(get_decomp_table())
    stats = _graph_stats(ep)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    conv.add_exported_program(ep, input_names=["hidden_states", "attention_mask"],
                              output_names=["out"], entrypoint_name="main")
    program = conv.to_coreai()
    asset.parent.mkdir(parents=True, exist_ok=True)
    if asset.exists():
        import shutil
        shutil.rmtree(asset)
    program.save_asset(asset)
    sha = hashlib.sha256((asset / "main.mlirb").read_bytes()).hexdigest()
    print(f"asset {asset} sha={sha[:16]} nodes={stats['nodes']} "
          f"liveness={stats['unfused_liveness_peak_mb']:.1f}MB", flush=True)

    loaded = asyncio.run(cold_load(asset, "main"))
    man = manifest_for(asset)
    print(f"cold load {loaded.get('load_s')}s fully={man.get('fully')} "
          f"nogpu={man.get('nogpu')} aner_nonempty={man.get('aner_nonempty')}", flush=True)

    # Run C on the asset's layer_22 input.
    x = np.fromfile(LAYER_DUMP, dtype=np.float16).reshape(S, 1024)
    hidden_bc1s = x.T.reshape(1, 1024, 1, S).astype(np.float16)
    from coreai.runtime import NDArray
    async def run():
        async with AIModelAsset.load(asset).executable(_opts()) as model:
            fn = model.load_function("main")
            out = await fn({"hidden_states": NDArray(hidden_bc1s),
                            "attention_mask": NDArray(mask.numpy())})
            return next(iter(out.values())).numpy().astype(np.float16)
    def _opts():
        from coreai.runtime import ComputeUnitKind, SpecializationOptions
        return SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    t = time.time()
    c_out = asyncio.run(run())[0, :, 0, :].T  # (S,1024)
    print(f"c infer {time.time()-t:.1f}s", flush=True)
    cur_out = np.fromfile(CUR_ASSET_OUT, dtype=np.float16).reshape(S, 1024)

    report = {
        "layer": LAYER, "S": S, "block": BLOCK,
        "asset": str(asset), "asset_sha256": sha, "gelu": args.gelu, "ln": args.ln,
        "nodes": stats["nodes"], "liveness_mb": stats["unfused_liveness_peak_mb"],
        "cold_load": loaded, "manifest": man,
        "c_vs_current_bidi": metrics(c_out, cur_out),
    }
    if not args.skip_hf:
        md = ROOT / "downloads/bge-m3/model"
        cfg = RefConfig.from_json(md / "config.json")
        hf = BgeM3RefModel(cfg).to(torch.float16)
        st = torch.load(md / "pytorch_model.bin", map_location="cpu", mmap=True, weights_only=True)
        hf.load_state_dict(st, strict=False); del st; hf.eval()
        with torch.inference_mode():
            hf_out = functional_layer(hf.encoder.layer[LAYER],
                                      torch.from_numpy(x).unsqueeze(0).to(torch.float16),
                                      cfg.num_attention_heads, None).float().squeeze(0).numpy()
        report["c_vs_hf"] = metrics(c_out, hf_out)
        report["current_bidi_vs_hf"] = metrics(cur_out, hf_out)
        print("C vs HF:", report["c_vs_hf"], flush=True)
        print("current Bidi vs HF:", report["current_bidi_vs_hf"], flush=True)
    out.write_text(json.dumps(report, indent=1))
    print("evidence:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
