#!/usr/bin/env python3
"""24L layers-only ANE asset vs torch Q-B builder, lockstep per layer.

Target asset:
  research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16_bidi_tiled_layers24_verify
  main SHA ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56
  actual functions: mask + layer_00..23 (sidecar metadata's embed/cls are a
  template and must not be used).

The asset is a fixed S=8192 graph. This script feeds hidden f16
(1,1024,1,8192), int32 mask (1,8192) (first `--valid` = 1), obtains the
additive f16 (1,8192,1,1) mask from the asset's `mask` function, then runs the
asset layers and the torch Q-B builder layers in lockstep and reports per-layer
PSNR / cosine / max_abs / mean_abs.

Torch side: XLMRobertaEncoderLayerForiOS with attention_mode="bidi_tiled",
mask_mode="additive_f16", query_tile_size=256, real layer weights, CPU fp16.
This is builder-vs-export parity, not HF absolute parity and not a 24L HF CPU
reference.

Memory: S=8192, 24 layers of torch builder can use ~1.5-2 GB. Run alone in a
bare Terminal; refuses without --acknowledge-memory. Start with --max-layers 1
or 4 to validate the path before running all 24.

Usage:
  USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/layers24_asset_vs_torch.py \
    --acknowledge-memory --max-layers 1 \
    --out research-evidence/bge-m3-2026-11-11/parity/results/layers24_asset_vs_torch_L1.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GRAPH_EXPORT = HERE.parent / "graph-export"
DEFAULT_BUNDLE = (HERE.parent / "asset-build"
                  / "full_build_hf_fp16_bidi_tiled_layers24_verify")
sys.path.insert(0, str(GRAPH_EXPORT))
sys.path.insert(0, str(ROOT / "coreai-models/python/src"))

from qb_parity_check import CHECKPOINT, checkpoint_prefix, psnr_cos  # noqa: E402
from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def build_qb_layer(state_dict, prefix: str, index: int, dtype):
    layer = XLMRobertaEncoderLayerForiOS(
        1024,
        16,
        4096,
        block_size=1024,
        layer_norm_eps=1e-5,
        gelu_variant="reauthored",
        mask_mode="additive_f16",
        attention_mode="bidi_tiled",
        query_tile_size=256,
    ).to(dtype)
    layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.{index}.")
    return layer.eval()


async def run_asset(asset: Path, hidden: torch.Tensor, int_mask: torch.Tensor,
                    max_layers: int):
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    if not SpecializationOptions.is_supported():
        raise SystemExit("standalone asset run requires USE_OS_COREAI=1")
    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    hidden_np = hidden.numpy().astype(np.float16)
    int_np = int_mask.numpy().astype(np.int32)
    results = []
    t0 = time.time()
    async with AIModelAsset.load(asset).executable(opts) as model:
        mask_fn = model.load_function("mask")
        if mask_fn is None:
            raise SystemExit("asset missing mask function")
        mask_out = await mask_fn({"attention_mask": NDArray(int_np)})
        additive = next(iter(mask_out.values())).numpy().astype(np.float16)
        additive_np = np.ascontiguousarray(additive)

        x = hidden_np
        for index in range(max_layers):
            name = f"layer_{index:02d}"
            fn = model.load_function(name)
            if fn is None:
                raise SystemExit(f"asset missing {name}")
            t = time.time()
            outs = await fn({
                "hidden_states": NDArray(x),
                "attention_mask": NDArray(additive_np),
            })
            x = next(iter(outs.values())).numpy().astype(np.float16)
            results.append({
                "layer": name,
                "seconds": time.time() - t,
                "output": x.copy(),
            })
            print(f"asset {name}: {results[-1]['seconds']:.2f}s", flush=True)
    return results, additive_np, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--valid", type=int, default=7168)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-layers", type=int, default=1,
                    help="run the first N layers (1..24); start small")
    ap.add_argument("--out", required=True)
    ap.add_argument("--acknowledge-memory", action="store_true")
    args = ap.parse_args()

    if not args.acknowledge_memory:
        print("refusing without --acknowledge-memory (S=8192, 1.5-2 GB torch)",
              file=sys.stderr)
        return 2
    if not (1 <= args.max_layers <= 24):
        raise SystemExit("--max-layers must be 1..24")

    bundle = args.bundle.resolve()
    meta = json.loads((bundle / "metadata.json").read_text())
    asset = bundle / meta["assets"]["main"]
    asset_sha = sha256_file(asset / "main.mlirb")
    state_dict = torch.load(args.checkpoint, map_location="cpu", mmap=True,
                            weights_only=True)
    prefix = checkpoint_prefix(state_dict)

    torch.manual_seed(args.seed)
    hidden = torch.randn(1, 1024, 1, args.seq, dtype=torch.float16)
    int_mask = torch.ones(1, args.seq, dtype=torch.int32)
    int_mask[:, args.valid:] = 0
    torch_mask = ((1 - int_mask).to(torch.float16)
                  .unsqueeze(2).unsqueeze(3) * -40000.0)

    print(f"asset: {asset}")
    print(f"sha256: {asset_sha}")
    print(f"seq={args.seq} valid={args.valid} layers={args.max_layers}", flush=True)

    t_asset0 = time.time()
    asset_results, additive_np, _ = asyncio.run(
        run_asset(asset, hidden, int_mask, args.max_layers)
    )
    t_asset = time.time() - t_asset0
    # The asset mask function and the torch mask must agree elementwise.
    mask_diff = float(np.abs(additive_np.astype(np.float32)
                             - torch_mask.numpy().astype(np.float32)).max())
    print(f"mask max_abs(asset vs torch): {mask_diff}", flush=True)

    x_asset = hidden
    x_torch = hidden
    layers = []
    with torch.no_grad():
        for index in range(args.max_layers):
            layer = build_qb_layer(state_dict, prefix, index, torch.float16)
            x_torch = layer(x_torch, torch_mask)
            y_asset = torch.from_numpy(asset_results[index]["output"])
            all_m = psnr_cos(x_torch, y_asset)
            valid_m = psnr_cos(x_torch[:, :, :, : args.valid],
                               y_asset[:, :, :, : args.valid])
            strict = (valid_m["psnr_db"] >= 60.0
                      and valid_m["cosine"] >= 0.99999)
            minimum = valid_m["psnr_db"] >= 50.0
            layers.append({
                "layer": f"layer_{index:02d}",
                "asset_seconds": asset_results[index]["seconds"],
                "all": all_m,
                "valid": valid_m,
                "verdict": {
                    "strict_60_0_99999": "PASS" if strict else "FAIL",
                    "gate_a_min_50db": "PASS" if minimum else "FAIL",
                },
            })
            print(
                f"layer_{index:02d}: valid psnr={valid_m['psnr_db']:.2f}dB "
                f"cos={valid_m['cosine']:.8f} max_abs={valid_m['max_abs']:.6f} "
                f"strict={'PASS' if strict else 'FAIL'}", flush=True
            )
            del layer, y_asset

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "spec": "24L layers-only ANE asset vs torch Q-B builder, lockstep",
        "bundle": str(bundle),
        "asset_main_sha256": asset_sha,
        "actual_functions": "mask + layer_00..23 (sidecar embed/cls are template)",
        "checkpoint": str(args.checkpoint),
        "prefix": prefix,
        "seq": args.seq,
        "valid": args.valid,
        "seed": args.seed,
        "max_layers": args.max_layers,
        "dtype": "float16",
        "mask": "asset mask fn int32 (1,S) -> additive f16 (1,S,1,1); torch same",
        "mask_max_abs_asset_vs_torch": mask_diff,
        "asset_seconds_total": t_asset,
        "rss_mb_max": round(rss_mb(), 1),
        "thresholds": {
            "gate_a_min_psnr_db": 50.0,
            "strict_psnr_db": 60.0,
            "strict_cosine": 0.99999,
        },
        "scope_note": (
            "Builder-vs-export parity at S=8192; not HF absolute parity, not "
            "a 24L HF CPU reference, not dense/sparse/ColBERT. Sidecar "
            "metadata lists embed/cls but the asset has only mask+layers."
        ),
        "layers": layers,
    }
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"evidence: {out}")
    print(f"rss_max={report['rss_mb_max']} MB asset_seconds={t_asset:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
