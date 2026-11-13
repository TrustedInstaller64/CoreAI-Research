#!/usr/bin/env python3
"""Apply the prepost cls entrypoint to a BC1S hidden dump."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import numpy as np

EVID = Path("/Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11")
BUNDLE = EVID / "asset-build/bge_m3_multi_asset_fp16"
SEQ = 8192


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden-in", required=True)
    ap.add_argument("--dense-out", required=True)
    args = ap.parse_args()
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine())
    hidden = np.fromfile(args.hidden_in, dtype=np.float16).reshape(1, 1024, 1, SEQ)
    async with AIModelAsset.load(BUNDLE / "assets/prepost.aimodel").executable(opts) as pre:
        cls = pre.load_function("cls")
        out = await cls({"hidden_states": NDArray(hidden)})
        dense = next(iter(out.values())).numpy().astype(np.float16).reshape(-1)
    dense.tofile(args.dense_out)
    print(f"dense norm {np.linalg.norm(dense.astype(np.float32)):.8f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
