#!/usr/bin/env python3
"""E3b: distinguish RSS from physical footprint across sequential assets."""
from __future__ import annotations
import asyncio, gc, os, re, subprocess
from pathlib import Path
import numpy as np
from coreai.runtime import AIModel, NDArray, SpecializationOptions

BASE = Path(__file__).resolve().parent

def rss_mb() -> float:
    return int(subprocess.check_output(["ps","-p",str(os.getpid()),"-o","rss="],text=True).strip())/1024

def footprint_mb() -> float:
    out = subprocess.check_output(["footprint","-p",str(os.getpid())],text=True,stderr=subprocess.STDOUT)
    m = re.search(r"Footprint:\s*([0-9.]+)\s*(KB|MB|GB)", out)
    if not m: return -1
    value, unit = float(m.group(1)), m.group(2)
    return value/1024 if unit=="KB" else value*1024 if unit=="GB" else value

def state(fn, name):
    d = fn.desc.state_descriptor(name)
    return NDArray(np.zeros(tuple(int(x) for x in d.shape), dtype=np.dtype(str(d.dtype))))

def inputs(fn):
    out = {}
    for n in fn.desc.input_names:
        d = fn.desc.input_descriptor(n)
        if n == "position_ids":
            out[n] = NDArray(np.arange(8, dtype=np.int32)[None, :])
        elif n == "in_step":
            out[n] = NDArray(np.zeros((1,), dtype=np.int32))
        else:
            out[n] = NDArray(np.zeros(tuple(int(x) for x in d.shape), dtype=np.dtype(str(d.dtype))))
    return out

async def run_asset(path: Path):
    print(f"--- {path.name} before load rss={rss_mb():.1f} footprint={footprint_mb():.1f} ---")
    model = await AIModel.load(path, specialization_options=SpecializationOptions.cpu_only())
    f0 = model.load_function("block0"); f1 = model.load_function("block1")
    s0 = {n: state(f0,n) for n in f0.desc.state_names}
    s1 = {n: state(f1,n) for n in f1.desc.state_names}
    x0 = inputs(f0); x1 = inputs(f1)
    o0 = await f0(x0, state=s0)
    x1["transformer_input"] = o0["hidden_states"]
    o1 = await f1(x1, state=s1)
    print(f"{path.name} ran rss={rss_mb():.1f} footprint={footprint_mb():.1f} out={tuple(o1['hidden_states'].shape)}")
    del o0,o1,x0,x1,s0,s1,f0,f1,model
    gc.collect()
    await asyncio.sleep(0.5)
    print(f"{path.name} after drop rss={rss_mb():.1f} footprint={footprint_mb():.1f}")

async def main():
    await run_asset(BASE/"qwen3_blocks.aimodel")
    await run_asset(BASE/"qwen3_blocks_fp32.aimodel")
    print(f"final rss={rss_mb():.1f} footprint={footprint_mb():.1f}")

if __name__ == "__main__":
    asyncio.run(main())
