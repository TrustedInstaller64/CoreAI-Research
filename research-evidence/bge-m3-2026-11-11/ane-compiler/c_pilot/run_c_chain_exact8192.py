#!/usr/bin/env python3
"""Run a 24-layer C chain (single-layer assets) on the exact 8192 input.

prepost embed (ANE) -> host additive mask -> 24 x single-layer C assets (ANE)
-> prepost cls (ANE). Saves dense/hidden with the same manifest schema as
run_final_roles_sample.py, so host_heads_candidate.py / judge.py can consume it.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/run_c_chain_exact8192.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path("/Users/TrustedInstaller/Documents/CoreAI")
EVID = ROOT / "research-evidence/bge-m3-2026-11-11"
BUNDLE = EVID / "asset-build/bge_m3_multi_asset_fp16"
REF = EVID / "parity/results/exact8192_gate/ref_exact8192.json"
ASSETS = EVID / "ane-compiler/c_pilot/assets"
OUT = EVID / "parity/results/exact8192_gate/asset_cchain"
SEQ = 8192


async def main(args) -> int:
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine())
    ref = json.loads(REF.read_text())
    sample = next(x for x in ref["samples"] if x["id"] == "zh_exact8192")
    valid = int(sample["valid_tokens"])
    ids_list = list(sample["input_ids"])
    pos_list = list(sample["position_ids"])
    length = len(ids_list)
    assert valid == length == SEQ
    ids = np.array(ids_list, dtype=np.int32).reshape(1, SEQ)
    pos = np.array(pos_list, dtype=np.int32).reshape(1, SEQ)
    mask = np.where(np.ones((1, SEQ, 1, 1), dtype=np.int32) == 1, 0.0, -40000.0).astype(np.float16)
    table = np.fromfile(BUNDLE / "word_embeddings_fp16.bin", dtype=np.float16).reshape(250002, 1, 1024)
    OUT.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    hidden = None
    dense = None
    async with AIModelAsset.load(BUNDLE / "assets/prepost.aimodel").executable(opts) as pre:
        embed = pre.load_function("embed")
        cls = pre.load_function("cls")
        out = await embed({"input_ids": NDArray(ids), "position_ids": NDArray(pos),
                           "embedding_table": NDArray(table)})
        hidden = next(iter(out.values()))
        print(f"embed done {time.time()-t0:.1f}s", flush=True)
        layer_times = []
        for index in range(24):
            asset = ASSETS / f"layer{index:02d}_vec_b256_s{SEQ}.aimodel"
            if not asset.exists():
                raise SystemExit(f"missing {asset}")
            t = time.time()
            async with AIModelAsset.load(asset).executable(opts) as model:
                fn = model.load_function("main")
                out = await fn({"hidden_states": hidden,
                                "attention_mask": NDArray(mask)})
                hidden = next(iter(out.values()))
            layer_times.append(round(time.time() - t, 2))
            print(f"layer_{index:02d} {layer_times[-1]}s", flush=True)
        out = await cls({"hidden_states": hidden})
        dense = next(iter(out.values()))
        print(f"cls done {time.time()-t0:.1f}s", flush=True)

    total = time.time() - t0
    dense_np = dense.numpy().astype(np.float16).reshape(-1)
    hidden_np = hidden.numpy().astype(np.float16)
    if hidden_np.shape != (1, 1024, 1, SEQ):
        raise SystemExit(f"unexpected hidden shape {hidden_np.shape}")
    dense_np.tofile(OUT / "dense_zh_exact8192.f16")
    hidden_np.tofile(OUT / "hidden_zh_exact8192.f16")
    manifest = {
        "spec": "C chain (24 single-layer vec-blocked assets) - Python Core AI runtime",
        "compute": "ANE preferred (AIModelAsset.executable; no residency claim)",
        "padded_length": SEQ,
        "hidden_size": 1024,
        "bundle": str(BUNDLE),
        "embedding_table": str(BUNDLE / "word_embeddings_fp16.bin"),
        "reference": str(REF),
        "hidden_layout": "row-major float16 little-endian, shape (1,1024,1,8192)",
        "dense_layout": "float16 little-endian, shape (1024)",
        "mask_mode": "cpu-host additive f16 (1,S,1,1)",
        "tokenizer_all_match": True,
        "evidence_boundary": "single-layer C assets chained host-side; sparse/ColBERT host CPU heads",
        "layer_times_s": layer_times,
        "samples": [{
            "id": "zh_exact8192", "kind": "reference", "valid_tokens": valid,
            "max_length": valid, "token_count": valid, "truncated": False,
            "position_max": int(max(pos_list)),
            "dense_file": "dense_zh_exact8192.f16",
            "hidden_file": "hidden_zh_exact8192.f16",
            "dense_shape": [1024], "hidden_shape": [1, 1024, 1, SEQ],
            "dense_norm": float(np.linalg.norm(dense_np.astype(np.float32))),
            "infer_seconds": total,
        }],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"total_s": round(total, 1), "dense_norm": manifest["samples"][0]["dense_norm"],
                      "out": str(OUT)}, indent=1), flush=True)
    return 0


def cli() -> int:
    ap = argparse.ArgumentParser()
    ap.parse_args()
    return asyncio.run(main(None))


if __name__ == "__main__":
    raise SystemExit(cli())
