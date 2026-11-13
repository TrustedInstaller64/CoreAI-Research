#!/usr/bin/env python3
"""Run one 4-layer phase of the C chain in a fresh process.

Loads single-layer C assets [start, end) sequentially (max 4 ANE contexts per
process), applies them to the hidden input, and writes the updated hidden in
BC1S (1,1024,1,8192) f16.

Usage:
  python run_c_phase.py --start 4 --end 8 --hidden-in <f16> --hidden-out <f16>
"""

from __future__ import annotations

import argparse
import asyncio
import time
from pathlib import Path

import numpy as np

EVID = Path("/Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11")
ASSETS = EVID / "ane-compiler/c_pilot/assets"
SEQ = 8192


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--hidden-in", required=True)
    ap.add_argument("--hidden-out", required=True)
    ap.add_argument("--layout-in", choices=["rowmajor", "bc1s"], default="bc1s")
    ap.add_argument("--assets-dir", default=str(ASSETS))
    args = ap.parse_args()
    assets = Path(args.assets_dir)
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine())
    raw = np.fromfile(args.hidden_in, dtype=np.float16)
    if raw.size != SEQ * 1024:
        raise SystemExit(f"unexpected hidden size {raw.size}")
    if args.layout_in == "rowmajor":
        hidden = raw.reshape(SEQ, 1024).T.reshape(1, 1024, 1, SEQ).astype(np.float16)
    else:
        hidden = raw.reshape(1, 1024, 1, SEQ).astype(np.float16)
    mask = np.zeros((1, SEQ, 1, 1), dtype=np.float16)
    for index in range(args.start, args.end):
        asset = assets / f"layer{index:02d}_vec_b256_s{SEQ}.aimodel"
        t = time.time()
        async with AIModelAsset.load(asset).executable(opts) as model:
            fn = model.load_function("main")
            out = await fn({"hidden_states": NDArray(hidden),
                            "attention_mask": NDArray(mask)})
            hidden = next(iter(out.values())).numpy().astype(np.float16)
        print(f"layer_{index:02d} {time.time()-t:.2f}s", flush=True)
    hidden.tofile(args.hidden_out)
    print(f"wrote {args.hidden_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
