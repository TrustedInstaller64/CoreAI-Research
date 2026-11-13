#!/usr/bin/env python3
"""E3: measure Python-runtime RSS before/after loading and releasing blocks."""

from __future__ import annotations

import asyncio
import ctypes
import gc
import os
import subprocess
import time
from pathlib import Path

import numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions

ASSET = Path(__file__).resolve().parent / "qwen3_blocks.aimodel"


def rss_mb() -> float:
    out = subprocess.check_output(["ps", "-p", str(os.getpid()), "-o", "rss="], text=True)
    return int(out.strip()) / 1024


def _state(fn, name: str) -> NDArray:
    d = fn.desc.state_descriptor(name)
    shape = tuple(int(x) for x in d.shape)
    return NDArray(np.zeros(shape, dtype=np.dtype(str(d.dtype))))


async def main() -> None:
    print(f"pid={os.getpid()} rss_start={rss_mb():.1f} MiB")
    options = SpecializationOptions.cpu_only()
    t0 = time.time()
    model = await AIModel.load(ASSET, specialization_options=options)
    print(f"rss_after_load={rss_mb():.1f} MiB load={time.time()-t0:.1f}s functions={model.function_names}")
    f0 = model.load_function("block0")
    f1 = model.load_function("block1")
    print(f"rss_after_functions={rss_mb():.1f} MiB")
    s0 = {n: _state(f0, n) for n in f0.desc.state_names}
    s1 = {n: _state(f1, n) for n in f1.desc.state_names}
    hidden = NDArray(np.zeros((1, 8, 1, 1024), dtype=np.float16))
    pos = NDArray(np.arange(8, dtype=np.int32)[None, :])
    step = NDArray(np.zeros((1,), dtype=np.int32))
    mask = NDArray(np.zeros((1, 256, 1, 8), dtype=np.float16))
    inputs = {
        "transformer_input": hidden,
        "position_ids": pos,
        "in_step": step,
        "causal_mask": mask,
    }
    t0 = time.time()
    out0 = await f0(inputs, state=s0)
    h = out0["hidden_states"]
    inputs2 = dict(inputs)
    inputs2["transformer_input"] = h
    out1 = await f1(inputs2, state=s1)
    print(f"rss_after_run={rss_mb():.1f} MiB run={time.time()-t0:.1f}s out={tuple(out1['hidden_states'].shape)}")
    del out0, out1, h, inputs, inputs2, s0, s1, hidden, pos, step, mask
    del f0, f1, model
    gc.collect()
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.malloc_zone_pressure_relief(None, 0)
    except Exception as exc:
        print(f"malloc_zone_pressure_relief failed: {exc!r}")
    await asyncio.sleep(1.0)
    print(f"rss_after_drop={rss_mb():.1f} MiB (no explicit unload API)")
    for cmd in (["footprint", "-p", str(os.getpid())], ["vmmap", "-summary", str(os.getpid())]):
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
            print(f"--- {cmd[0]} ---")
            print("\n".join(out.splitlines()[:28]))
        except Exception as exc:
            print(f"{cmd[0]} failed: {exc!r}")


if __name__ == "__main__":
    asyncio.run(main())
