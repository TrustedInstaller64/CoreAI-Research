#!/usr/bin/env python3
"""C (standalone vec-blocked layer_00 asset) vs F (production blocked layer_00).

C side: ane-compiler's standalone asset
  research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/layer00_vec_b256_s8192.aimodel
  inputs: hidden_states f16 (1,1024,1,8192), attention_mask f16 (1,8192,1,1)
F side: production XLMRobertaEncoderLayerForiOS (blocked, real layer_00 weights,
  same hidden and additive mask, CPU fp16). This is a layer_00 implementation
  parity, NOT a 24-layer asset-level parity.

Memory: S=8192. The F blocked reference can allocate ~1-2 GB; the C asset is
small but specialization may use ANECompiler. Run alone in a bare Terminal with
swap headroom. Refuses without --acknowledge-memory.

C side uses the ane-compiler verified path
`AIModelAsset.load(asset).executable(opts)` (cold 103.51 s, warm repeatable).
The earlier `AIModel.load` wrapper attempt failed with Foundation error 0 and is
not a parity conclusion.

Usage (bare Terminal low-memory window only; check swap first):
  USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/c_vs_f_asset_parity.py \
    --acknowledge-memory --compute ane --seq 8192 --valid 7168 \
    --out research-evidence/bge-m3-2026-11-11/parity/results/c_vs_f_layer00_asset_report.json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
GRAPH_EXPORT = HERE.parent / "graph-export"
C_PILOT = HERE.parent / "ane-compiler/c_pilot"
DEFAULT_ASSET = C_PILOT / "layer00_vec_b256_s8192.aimodel"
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


def build_f_layer(state_dict, prefix: str, dtype):
    # F production layer_00 boundary is int32 (1,S); keep that interface.
    layer = XLMRobertaEncoderLayerForiOS(
        1024,
        16,
        4096,
        block_size=1024,
        layer_norm_eps=1e-5,
        gelu_variant="reauthored",
        mask_mode="int32",
        attention_mode="blocked",
    ).to(dtype)
    layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.0.")
    return layer.eval()


async def run_c_asset(asset: Path, hidden: torch.Tensor, mask: torch.Tensor, compute: str):
    # Use the known-working standalone-asset path from ane-compiler's
    # c_pilot_check.py (`AIModelAsset(...).executable(opts)`), not the
    # AIModel.load wrapper: the latter failed at load_function("main") with a
    # Foundation._GenericObjCError 0 on 2026-11-11.
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    if not SpecializationOptions.is_supported():
        raise SystemExit("standalone C asset requires USE_OS_COREAI=1")
    kind = ComputeUnitKind.neural_engine() if compute == "ane" else ComputeUnitKind.cpu()
    opts = SpecializationOptions.from_preferred_compute_unit_kind(kind)
    feeds = {
        "hidden_states": NDArray(hidden.numpy().astype(np.float16)),
        "attention_mask": NDArray(mask.numpy().astype(np.float16)),
    }
    async with AIModelAsset.load(asset).executable(opts) as model:
        fn = model.load_function("main")
        if fn is None:
            raise SystemExit("C asset missing main function")
        outs = await fn(feeds)
        out = next(iter(outs.values())).numpy()
    return out, f"{compute.upper()} preferred (AIModelAsset.executable)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", type=Path, default=DEFAULT_ASSET)
    ap.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--valid", type=int, default=7168)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compute", choices=["ane", "cpu"], default="ane")
    ap.add_argument("--out", required=True)
    ap.add_argument("--acknowledge-memory", action="store_true")
    args = ap.parse_args()

    if not args.acknowledge_memory:
        print(
            "refusing without --acknowledge-memory: S=8192 single-layer F reference "
            "can use ~1-2 GB; run alone in a bare Terminal with swap headroom.",
            file=sys.stderr,
        )
        return 2

    asset = args.asset.resolve()
    main_mlirb = asset / "main.mlirb"
    asset_sha = sha256_file(main_mlirb)
    state_dict = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state_dict)

    torch.manual_seed(args.seed)
    hidden = torch.randn(1, 1024, 1, args.seq, dtype=torch.float16)
    int_mask = torch.ones(1, args.seq, dtype=torch.int32)
    int_mask[:, args.valid:] = 0
    # C asset boundary: f16 additive (1,S,1,1), (1-int_mask) * -40000.
    c_mask = ((1 - int_mask).to(torch.float16)
              .unsqueeze(2).unsqueeze(3) * -40000.0)

    f_layer = build_f_layer(state_dict, prefix, torch.float16)
    with torch.no_grad():
        y_f = f_layer(hidden, int_mask)
    y_c_np, runtime_label = asyncio.run(run_c_asset(asset, hidden, c_mask, args.compute))

    if tuple(y_c_np.shape) != tuple(y_f.shape):
        raise SystemExit(f"shape mismatch C {y_c_np.shape} vs F {tuple(y_f.shape)}")
    y_c = torch.from_numpy(y_c_np)

    metrics_all = psnr_cos(y_f, y_c)
    metrics_valid = psnr_cos(y_f[:, :, :, : args.valid], y_c[:, :, :, : args.valid])
    strict = metrics_valid["psnr_db"] >= 60.0 and metrics_valid["cosine"] >= 0.99999
    minimum = metrics_valid["psnr_db"] >= 50.0

    report = {
        "spec": "C standalone vec-blocked layer_00 asset vs F production blocked layer_00",
        "asset": str(asset),
        "asset_main_sha256": asset_sha,
        "checkpoint": str(args.checkpoint),
        "prefix": prefix,
        "seq": args.seq,
        "valid": args.valid,
        "seed": args.seed,
        "dtype": "float16",
        "c_runtime": runtime_label,
        "mask": "F int32 (1,S); C additive f16 (1,S,1,1), 0/-40000; same underlying int_mask",
        "thresholds": {
            "gate_a_min_psnr_db": 50.0,
            "strict_psnr_db": 60.0,
            "strict_cosine": 0.99999,
        },
        "all": metrics_all,
        "valid_rows": metrics_valid,
        "verdict": {
            "strict_60_0_99999": "PASS" if strict else "FAIL",
            "gate_a_min_50db": "PASS" if minimum else "FAIL",
        },
        "scope_note": (
            "Layer_00 implementation parity only. F is emulated on CPU; C is the "
            "standalone asset. Not 24-layer, not dense/sparse/ColBERT, not final "
            "asset-level parity."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["verdict"], indent=1))
    print(
        f"valid psnr={metrics_valid['psnr_db']:.2f}dB cos={metrics_valid['cosine']:.8f} "
        f"max_abs={metrics_valid['max_abs']:.6f}"
    )
    print("asset_sha256:", asset_sha)
    print("evidence:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
