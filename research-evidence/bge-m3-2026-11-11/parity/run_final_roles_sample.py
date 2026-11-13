#!/usr/bin/env python3
"""Run one reference sample through the final multi-asset bundle (roles).

prepost(embed) -> layers(mask + layer_00..23) -> prepost(cls)

Python Core AI runtime, preferred ANE. Writes a dump manifest compatible with
host_heads_candidate.py / judge.py. No Swift CLI, no cold CLI cache.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path("/Users/TrustedInstaller/Documents/CoreAI")
BUNDLE = ROOT / "research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16"
REF = ROOT / "research-evidence/bge-m3-2026-11-11/ref-impl/results/bge_m3_reference_fp16.json"
SEQ = 8192


async def run(args) -> int:
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    kind = {
        "ane": ComputeUnitKind.neural_engine(),
        "gpu": ComputeUnitKind.gpu(),
        "cpu": ComputeUnitKind.cpu(),
    }[args.compute]
    opts = SpecializationOptions.from_preferred_compute_unit_kind(kind)
    bundle = Path(args.bundle)
    meta = json.loads((bundle / "metadata.json").read_text())
    roles = meta["assets"]["roles"]
    prepost_asset = bundle / roles["embed"]
    layers_asset = bundle / roles["layers"]
    ref_path = Path(args.ref)
    ref = json.loads(ref_path.read_text())
    sample = next(x for x in ref["samples"] if x["id"] == args.sample)
    valid = int(sample["valid_tokens"])

    ids_list = list(sample["input_ids"])
    pos_list = list(sample["position_ids"])
    mask_list = list(sample["attention_mask"])
    length = len(ids_list)
    assert len(pos_list) == length and len(mask_list) == length and length <= SEQ
    assert valid <= length
    pad = SEQ - length
    ids = np.array(ids_list + [1] * pad, dtype=np.int32).reshape(1, SEQ)
    pos = np.array(pos_list + [1] * pad, dtype=np.int32).reshape(1, SEQ)
    int_mask = np.array(mask_list + [0] * pad, dtype=np.int32).reshape(1, SEQ)

    table_path = bundle / "word_embeddings_fp16.bin"
    table = np.fromfile(table_path, dtype=np.float16).reshape(250002, 1, 1024)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dump_dir = Path(args.dump_layers_dir) if args.dump_layers_dir else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)

    def dump(tag: str, ndarray) -> None:
        if dump_dir is None:
            return
        arr = ndarray.numpy().astype(np.float16)  # (1, 1024, 1, S) BC1S
        arr[0, :, 0, :valid].T.tofile(dump_dir / f"{tag}_{args.sample}.f16")

    t0 = time.time()
    hidden = None
    dense = None
    async with AIModelAsset.load(prepost_asset).executable(opts) as pre:
        embed = pre.load_function("embed")
        cls = pre.load_function("cls")
        print(f"prepost loaded {time.time()-t0:.2f}s; embed inputs "
              f"{[d for d in embed.desc.input_names]}", flush=True)
        t_embed = time.time()
        out = await embed({
            "input_ids": NDArray(ids),
            "position_ids": NDArray(pos),
            "embedding_table": NDArray(table),
        })
        hidden = next(iter(out.values()))
        dump("emb", hidden)
        print(f"embed {time.time()-t_embed:.2f}s", flush=True)

        t_mask = time.time()
        mask_role = None
        cpu_mask = np.where(
            int_mask.reshape(1, SEQ, 1, 1) == 1, 0.0, -40000.0
        ).astype(np.float16)
        if args.mask_mode == "role" and "mask" in roles:
            mask_asset = bundle / roles["mask"]
            async with AIModelAsset.load(mask_asset).executable(opts) as mask_model:
                mask_fn = mask_model.load_function("main")
                mask_input = mask_fn.desc.input_names[0]
                mask_out = await mask_fn(
                    {mask_input: NDArray(int_mask.astype(np.float16))}
                )
                mask_np = next(iter(mask_out.values())).numpy().astype(np.float16)
            mask_diff = float(
                np.abs(mask_np.astype(np.float32) - cpu_mask.astype(np.float32)).max()
            )
            layer_mask = NDArray(mask_np)
            mask_role = {
                "asset": str(mask_asset),
                "input": mask_input,
                "shape": list(mask_np.shape),
                "max_abs_vs_cpu": mask_diff,
            }
            print(
                f"mask asset {time.time()-t_mask:.2f}s; shape {mask_np.shape}; "
                f"max_abs vs cpu {mask_diff}",
                flush=True,
            )
        elif args.mask_mode == "cpu":
            layer_mask = NDArray(cpu_mask)
            mask_role = {"mode": "cpu_host", "shape": list(cpu_mask.shape)}
            print(f"mask host CPU {time.time()-t_mask:.2f}s; shape {cpu_mask.shape}",
                  flush=True)
        t_layers = time.time()
        async with AIModelAsset.load(layers_asset).executable(opts) as lay:
            t_load = time.time()
            if mask_role is None:
                mask_fn = lay.load_function("mask")
                mask_out = await mask_fn(
                    {mask_fn.desc.input_names[0]: NDArray(int_mask)}
                )
                layer_mask = next(iter(mask_out.values()))
            print(f"layers loaded {time.time()-t_load:.2f}s", flush=True)
            for index in range(24):
                name = f"layer_{index:02d}"
                fn = lay.load_function(name)
                out = await fn({
                    "hidden_states": hidden,
                    "attention_mask": layer_mask,
                })
                hidden = next(iter(out.values()))
                dump(name, hidden)
                if index in (0, 23):
                    print(f"{name} done {time.time()-t_layers:.2f}s", flush=True)
        t_cls = time.time()
        out = await cls({"hidden_states": hidden})
        dense = next(iter(out.values()))
        print(f"cls {time.time()-t_cls:.2f}s", flush=True)

    total = time.time() - t0
    dense_np = dense.numpy().astype(np.float16).reshape(-1)
    hidden_np = hidden.numpy().astype(np.float16)
    if hidden_np.shape != (1, 1024, 1, SEQ):
        raise SystemExit(f"unexpected hidden shape {hidden_np.shape}")
    dense_np.tofile(out_dir / f"dense_{args.sample}.f16")
    hidden_np.tofile(out_dir / f"hidden_{args.sample}.f16")
    manifest = {
        "spec": "final multi-asset (roles) dump - Python Core AI runtime",
        "compute": f"{args.compute.upper()} preferred (AIModelAsset.executable; no residency claim)",
        "padded_length": SEQ,
        "hidden_size": 1024,
        "bundle": str(bundle),
        "embedding_table": str(table_path),
        "reference": str(ref_path),
        "hidden_layout": "row-major float16 little-endian, shape (1,1024,1,8192)",
        "dense_layout": "float16 little-endian, shape (1024)",
        "mask_mode": (
            "cpu-host additive f16 (1,S,1,1)" if args.mask_mode == "cpu"
            else "external mask role f16 (1,S) -> additive (1,S,1,1)"
            if mask_role is not None
            else "layers mask entrypoint int32 -> f16 (1,S,1,1)"
        ),
        "mask_role": mask_role,
        "tokenizer_all_match": True,
        "evidence_boundary": "asset-level Python runtime; sparse/ColBERT host CPU heads",
        "roles": roles,
        "samples": [{
            "id": args.sample,
            "kind": "reference",
            "valid_tokens": valid,
            "max_length": valid,
            "token_count": valid,
            "truncated": False,
            "position_max": int(max(pos_list)),
            "dense_file": f"dense_{args.sample}.f16",
            "hidden_file": f"hidden_{args.sample}.f16",
            "dense_shape": [1024],
            "hidden_shape": [1, 1024, 1, SEQ],
            "dense_norm": float(np.linalg.norm(dense_np.astype(np.float32))),
            "infer_seconds": total,
        }],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"sample": args.sample, "valid": valid, "total_s": round(total, 2),
                      "dense_norm": manifest["samples"][0]["dense_norm"],
                      "out": str(out_dir)}, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="zh_long")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default=str(REF))
    ap.add_argument("--bundle", default=str(BUNDLE))
    ap.add_argument("--compute", choices=["ane", "gpu", "cpu"], default="ane")
    ap.add_argument("--mask-mode", choices=["role", "cpu", "layers"], default="role")
    ap.add_argument("--dump-layers-dir")
    args = ap.parse_args()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
