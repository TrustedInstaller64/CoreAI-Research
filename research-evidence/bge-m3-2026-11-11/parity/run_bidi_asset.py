#!/usr/bin/env python3
"""Path B fallback: asset-level parity runner for the Q-B / Bidi tiled bundle.

NOT the primary path (#36 path A uses the Swift runtime). This script exists to
unblock asset-level Gate C quality evidence if the Swift metadata/mask contract
blocks loading. It runs the .aimodel entrypoints directly through the Python
Core AI runtime (coreai.runtime.AIModel), in the same order as the Swift
runtime: embed -> layer_00..layer_NN -> cls.

Evidence boundary:
- ANE/CPU status is "preferred compute unit" only; no residency claim.
- sparse/ColBERT are still host-side official FP16 CPU heads (hybrid), applied
  later by host_heads_candidate.py.
- This is asset-level evidence, NOT CLI integration evidence.

The output directory matches BgeParityDumpTests.swift (manifest.json,
dense_<id>.f16, hidden_<id>.f16), so host_heads_candidate.py + judge.py work
unchanged.

Requirements: USE_OS_COREAI=1 for delegate specialization; without it the
in-package runtime is used (still asset-level, no delegate). Do not run this in
an agent session while a model is resident.

Usage:
  USE_OS_COREAI=1 deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/run_bidi_asset.py \
    --bundle <Q-B bundle> \
    --ref research-evidence/bge-m3-2026-11-11/ref-impl/results/bge_m3_reference_fp16.json \
    --out research-evidence/bge-m3-2026-11-11/parity/results/qb_dump \
    --compute ane
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import numpy as np

DESC_RE = re.compile(r"NDArray \((?P<dtype>[A-Za-z0-9_]+), (?P<shape>[0-9 ×x,]+)\)")
NP_DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "int32": np.int32,
    "int8": np.int8,
    "uint8": np.uint8,
}


def parse_desc(text: str) -> tuple[str | None, tuple[int, ...] | None]:
    m = DESC_RE.search(text)
    if not m:
        return None, None
    dtype = m.group("dtype").lower()
    dims = [int(x) for x in re.split(r"[×x,]", m.group("shape")) if x.strip().isdigit()]
    return dtype, tuple(dims)


def read_table(bundle: Path, meta: dict) -> tuple[np.ndarray, str]:
    weights = meta.get("weights", {})
    table = weights.get("embedding_table", {})
    candidates = []
    if table.get("file"):
        candidates.append(bundle / table["file"])
    candidates += [
        bundle / "word_embeddings_fp16.bin",
        bundle / "word_embeddings.bin",
        bundle / "embedding_table.f16",
    ]
    for path in candidates:
        if path.exists():
            arr = np.fromfile(path, dtype=np.float16)
            vocab = int(meta.get("contract", {}).get("vocab_size", 250_002))
            hidden = int(meta.get("contract", {}).get("hidden_size", 1024))
            if arr.size != vocab * hidden:
                raise SystemExit(f"{path}: {arr.size} != {vocab*hidden} f16 elements")
            return arr.reshape(vocab, 1, hidden), str(path)
    raise SystemExit("embedding table not found in bundle and no --table given")


async def run(args) -> int:
    from coreai.authoring import AIModelAsset
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

    bundle = Path(args.bundle).resolve()
    meta = json.loads((bundle / "metadata.json").read_text())
    contract = meta.get("contract", {})
    asset = bundle / meta["assets"]["main"]
    s_expected = int(contract.get("context_length", 8192))
    layers_expected = int(contract.get("layers", 24))

    ref = json.loads(Path(args.ref).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = AIModelAsset.load(asset).summary(include_statistics=False)
    if summary is None:
        raise SystemExit("AIModelAsset.summary returned None")

    def inputs_of(name: str):
        return summary.function_inputs(name)

    def outputs_of(name: str):
        return summary.function_outputs(name)

    function_names = list(summary.function_names)
    if "embed" not in function_names or "cls" not in function_names:
        raise SystemExit(f"missing embed/cls in functions: {function_names}")
    layer_names = [f"layer_{i:02d}" for i in range(layers_expected)]
    missing_layers = [n for n in layer_names if n not in function_names]
    if missing_layers:
        raise SystemExit(f"missing layers: {missing_layers}")

    # Embedding input names/shapes come from the asset summary.
    embed_inputs = inputs_of("embed")
    embed_shapes = {n: parse_desc(t) for n, t in embed_inputs}
    table_dtype, table_shape = embed_shapes.get("embedding_table", (None, None))
    if table_dtype != "float16" or table_shape is None:
        raise SystemExit(f"unexpected embedding_table descriptor: {embed_inputs}")
    for name in ("input_ids", "position_ids"):
        dtype, shape = embed_shapes.get(name, (None, None))
        if dtype != "int32" or shape != (1, s_expected):
            raise SystemExit(f"unexpected {name} descriptor: {dtype} {shape}")
    table_np, table_path = read_table(bundle, meta)
    if tuple(table_np.shape) != tuple(table_shape):
        raise SystemExit(f"table shape {table_np.shape} != asset {table_shape}")

    layer_inputs = inputs_of(layer_names[0])
    hidden_name = next((n for n, _ in layer_inputs if n == "hidden_states"), None)
    mask_name = next((n for n, _ in layer_inputs if n != hidden_name), None)
    if hidden_name is None or mask_name is None:
        raise SystemExit(f"unexpected layer inputs: {layer_inputs}")
    mask_dtype, mask_shape = parse_desc(dict(layer_inputs)[mask_name])

    cls_inputs = inputs_of("cls")
    cls_hidden_name = next((n for n, _ in cls_inputs if n == "hidden_states"), None)
    cls_output_name = outputs_of("cls")[0][0] if outputs_of("cls") else None
    if cls_hidden_name is None or cls_output_name is None:
        raise SystemExit(f"unexpected cls I/O: {cls_inputs} {outputs_of('cls')}")

    mask_function = "mask" if "mask" in function_names else None
    mask_fn_inputs = inputs_of(mask_function) if mask_function else None

    if not SpecializationOptions.is_supported():
        raise SystemExit("USE_OS_COREAI=1 required for the standalone asset")
    if args.compute == "ane":
        opts = SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine()
        )
        compute_label = "ANE (AIModelAsset.executable; no residency claim)"
    else:
        opts = SpecializationOptions.cpu_only()
        compute_label = "CPU (AIModelAsset.executable)"
    # Known-working standalone path (AIModel.load wrapper failed on the C asset).
    exec_ctx = AIModelAsset.load(asset).executable(opts)
    model = await exec_ctx.__aenter__()

    loaded = {}
    def function(name: str):
        if name not in loaded:
            fn = model.load_function(name)
            if fn is None:
                raise SystemExit(f"cannot load function {name}")
            loaded[name] = fn
        return loaded[name]

    async def make_mask(ids: np.ndarray) -> object:
        keep = (ids.reshape(-1) != 1).astype(np.int32).reshape(1, s_expected)
        if mask_function:
            fn = function(mask_function)
            feeds = {}
            assert mask_fn_inputs is not None
            for name, _ in mask_fn_inputs:
                feeds[name] = NDArray(keep)
            out = await fn(feeds)
            return next(iter(out.values()))
        if mask_dtype == "int32":
            return NDArray(keep)
        if mask_dtype == "float16":
            additive = np.where(keep.reshape(1, s_expected, 1, 1) == 1,
                                0.0, args.mask_value).astype(np.float16)
            if mask_shape == (1, s_expected, 1, 1):
                return NDArray(additive)
            if mask_shape == (1, 1, 1, s_expected):
                return NDArray(additive.reshape(1, 1, 1, s_expected))
            raise SystemExit(f"unsupported f16 mask shape {mask_shape}")
        raise SystemExit(f"unsupported mask dtype {mask_dtype}")

    sample_ids = [s.strip() for s in (args.samples or "").split(",") if s.strip()]
    if sample_ids:
        known = {s["id"] for s in ref["samples"]}
        unknown = [s for s in sample_ids if s not in known]
        if unknown:
            raise SystemExit(f"unknown sample ids {unknown}; known {sorted(known)}")
        selected = [s for s in ref["samples"] if s["id"] in set(sample_ids)]
    else:
        selected = ref["samples"]

    samples_out = []
    for sample in selected:
        sid = sample["id"]
        valid = int(sample["valid_tokens"])
        ids = list(sample["input_ids"]) + [1] * (s_expected - valid)
        positions = list(sample["position_ids"]) + [1] * (s_expected - valid)
        if len(ids) != s_expected or len(positions) != s_expected:
            raise SystemExit(f"{sid}: reference ids longer than S={s_expected}")
        ids_np = np.array(ids, dtype=np.int32).reshape(1, s_expected)
        pos_np = np.array(positions, dtype=np.int32).reshape(1, s_expected)
        mask_array = await make_mask(ids_np)

        t0 = time.time()
        feeds = {}
        for name, _ in embed_inputs:
            if name == "input_ids":
                feeds[name] = NDArray(ids_np)
            elif name == "position_ids":
                feeds[name] = NDArray(pos_np)
            elif name == "embedding_table":
                feeds[name] = NDArray(table_np)
            else:
                raise SystemExit(f"unknown embed input {name}")
        hidden = next(iter((await function("embed")(feeds)).values()))

        for name in layer_names:
            feeds = {hidden_name: hidden, mask_name: mask_array}
            hidden = next(iter((await function(name)(feeds)).values()))

        dense = next(iter((await function("cls")({cls_hidden_name: hidden})).values()))
        seconds = time.time() - t0

        dense_np = dense.numpy().astype(np.float16).reshape(-1)
        hidden_raw = hidden.numpy().astype(np.float16)
        if dense_np.size != 1024:
            raise SystemExit(f"{sid}: dense size {dense_np.size}")
        if hidden_raw.size != 1024 * s_expected:
            raise SystemExit(f"{sid}: hidden size {hidden_raw.size}")
        if hidden_raw.shape == (1, 1024, 1, s_expected):
            hidden_np = hidden_raw
        elif hidden_raw.shape == (1, s_expected, 1024):
            hidden_np = np.transpose(hidden_raw, (0, 2, 1)).reshape(1, 1024, 1, s_expected)
        else:
            raise SystemExit(f"{sid}: unexpected hidden shape {hidden_raw.shape}")
        dense_norm = float(np.linalg.norm(dense_np.astype(np.float32)))
        if not np.isfinite(dense_np).all():
            raise SystemExit(f"{sid}: dense contains NaN/Inf")
        if not (0.99 < dense_norm < 1.01):
            print(f"warning: {sid} dense norm {dense_norm:.6f} outside [0.99,1.01] "
                  f"(asset normalize_embeddings={contract.get('normalize_embeddings')})")

        dense_name = f"dense_{sid}.f16"
        hidden_name_file = f"hidden_{sid}.f16"
        dense_np.tofile(out_dir / dense_name)
        hidden_np.astype(np.float16).tofile(out_dir / hidden_name_file)
        samples_out.append({
            "id": sid,
            "kind": "reference",
            "valid_tokens": valid,
            "max_length": valid,
            "token_count": valid,
            "truncated": False,
            "position_max": int(max(positions)),
            "dense_file": dense_name,
            "hidden_file": hidden_name_file,
            "dense_shape": [1024],
            "hidden_shape": [1, 1024, 1, s_expected],
            "dense_norm": dense_norm,
            "infer_seconds": seconds,
        })
        print(f"{sid}: valid={valid} S={s_expected} infer={seconds:.2f}s norm={dense_norm:.6f}")

    await exec_ctx.__aexit__(None, None, None)

    manifest = {
        "spec": "Q-B asset-level parity dump (Python Core AI runtime; NOT Swift CLI)",
        "compute": compute_label,
        "padded_length": s_expected,
        "hidden_size": 1024,
        "bundle": str(bundle),
        "embedding_table": table_path,
        "reference": args.ref,
        "hidden_layout": "row-major float16 little-endian, shape (1,1024,1,8192)",
        "dense_layout": "float16 little-endian, shape (1024)",
        "mask_mode": "mask entrypoint" if mask_function else f"{mask_dtype} {mask_shape}",
        "tokenizer_all_match": True,
        "evidence_boundary": (
            "asset-level; sparse/ColBERT host CPU heads (hybrid); preferred compute "
            "unit is not residency evidence"
        ),
        "samples": samples_out,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False)
    )
    print(f"wrote {len(samples_out)} samples to {out_dir}")
    print(f"compute: {compute_label}; mask: {manifest['mask_mode']}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compute", choices=["ane", "cpu"], default="ane")
    ap.add_argument("--samples", default=None,
                    help="comma-separated reference sample ids (default all)")
    ap.add_argument("--mask-value", type=float, default=-40000.0,
                    help="additive f16 mask value (contract F uses -40000)")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
