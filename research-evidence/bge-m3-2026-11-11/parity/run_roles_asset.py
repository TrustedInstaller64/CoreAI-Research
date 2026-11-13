#!/usr/bin/env python3
"""Minimal Python runtime roles runner for the final multi-asset bundle.

Runs the bundle roles in one process, matching the Swift runtime order:
  prepost.aimodel: embed -> (layers.aimodel: mask -> layer_00..layer_23)
  prepost.aimodel: cls

This is the warm Python path requested for the 24L final HF gate. It is
asset-level evidence (not CLI); sparse/ColBERT remain host CPU heads applied by
host_heads_candidate.py. Preferred compute unit is not a residency claim.

Requires USE_OS_COREAI=1. Output matches BgeParityDumpTests/run_bidi_asset
manifest so host_heads_candidate.py + judge.py work unchanged.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import resource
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


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


async def run(args) -> int:
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    bundle = Path(args.bundle).resolve()
    meta = json.loads((bundle / "metadata.json").read_text())
    contract = meta.get("contract", {})
    roles = meta["assets"]["roles"]
    s_expected = int(contract.get("context_length", 8192))
    layers_expected = int(contract.get("layers", 24))
    prepost = bundle / roles["embed"]
    layers = bundle / roles["layers"]
    cls_asset = bundle / roles["cls"]
    if cls_asset.resolve() != prepost.resolve():
        raise SystemExit("runner expects cls role to reuse the prepost asset")

    table_meta = meta["weights"]["embedding_table"]
    table_path = bundle / table_meta["file"]
    vocab = int(contract.get("vocab_size", 250_002))
    hidden_size = int(contract.get("hidden_size", 1024))
    table = np.fromfile(table_path, dtype=np.float16)
    if table.size != vocab * hidden_size:
        raise SystemExit(f"table size {table.size} != {vocab*hidden_size}")
    table = table.reshape(vocab, 1, hidden_size)

    ref = json.loads(Path(args.ref).read_text())
    sample_ids = [s.strip() for s in (args.samples or "zh_long").split(",") if s.strip()]
    known = {s["id"]: s for s in ref["samples"]}
    missing = [s for s in sample_ids if s not in known]
    if missing:
        raise SystemExit(f"unknown sample ids {missing}")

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

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load0 = time.time()
    p_ctx = AIModelAsset.load(prepost).executable(opts)
    l_ctx = AIModelAsset.load(layers).executable(opts)
    p_model = None
    l_model = None
    try:
        p_model = await p_ctx.__aenter__()
        l_model = await l_ctx.__aenter__()
        p_fns = {}
        l_fns = {}

        def p_fn(name: str):
            if name not in p_fns:
                fn = p_model.load_function(name)
                if fn is None:
                    raise SystemExit(f"cannot load prepost function {name}")
                p_fns[name] = fn
            return p_fns[name]

        def l_fn(name: str):
            if name not in l_fns:
                fn = l_model.load_function(name)
                if fn is None:
                    raise SystemExit(f"cannot load layers function {name}")
                l_fns[name] = fn
            return l_fns[name]

        layer_names = [f"layer_{i:02d}" for i in range(layers_expected)]
        load_seconds = time.time() - t_load0
        print(f"loaded prepost+layers in {load_seconds:.2f}s rss={rss_mb():.0f} MB", flush=True)

        samples_out = []
        for sid in sample_ids:
            sample = known[sid]
            valid = int(sample["valid_tokens"])
            ids = list(sample["input_ids"]) + [1] * (s_expected - valid)
            positions = list(sample["position_ids"]) + [1] * (s_expected - valid)
            keep = list(sample["attention_mask"]) + [0] * (s_expected - valid)
            if len(ids) != s_expected or len(positions) != s_expected:
                raise SystemExit(f"{sid}: reference longer than S={s_expected}")
            ids_np = np.array(ids, dtype=np.int32).reshape(1, s_expected)
            pos_np = np.array(positions, dtype=np.int32).reshape(1, s_expected)
            keep_np = np.array(keep, dtype=np.int32).reshape(1, s_expected)

            t0 = time.time()
            hidden = next(iter((await p_fn("embed")({
                "input_ids": NDArray(ids_np),
                "position_ids": NDArray(pos_np),
                "embedding_table": NDArray(table),
            })).values()))
            t_embed = time.time() - t0

            t1 = time.time()
            additive = next(iter((await l_fn("mask")({
                "attention_mask": NDArray(keep_np),
            })).values()))
            t_mask = time.time() - t1

            layer_times = []
            for name in layer_names:
                t2 = time.time()
                hidden = next(iter((await l_fn(name)({
                    "hidden_states": hidden,
                    "attention_mask": additive,
                })).values()))
                layer_times.append(time.time() - t2)

            t3 = time.time()
            dense = next(iter((await p_fn("cls")({
                "hidden_states": hidden,
            })).values()))
            t_cls = time.time() - t3
            infer_seconds = time.time() - t0

            dense_np = dense.numpy().astype(np.float16).reshape(-1)
            hidden_raw = hidden.numpy().astype(np.float16)
            if dense_np.size != hidden_size:
                raise SystemExit(f"{sid}: dense size {dense_np.size}")
            if hidden_raw.size != hidden_size * s_expected:
                raise SystemExit(f"{sid}: hidden size {hidden_raw.size}")
            if hidden_raw.shape == (1, hidden_size, 1, s_expected):
                hidden_np = hidden_raw
            elif hidden_raw.shape == (1, s_expected, hidden_size):
                hidden_np = np.transpose(hidden_raw, (0, 2, 1)).reshape(
                    1, hidden_size, 1, s_expected)
            else:
                raise SystemExit(f"{sid}: unexpected hidden shape {hidden_raw.shape}")
            dense_norm = float(np.linalg.norm(dense_np.astype(np.float32)))
            if not np.isfinite(dense_np).all() or not np.isfinite(hidden_np).all():
                raise SystemExit(f"{sid}: NaN/Inf in output")

            dense_name = f"dense_{sid}.f16"
            hidden_file = f"hidden_{sid}.f16"
            dense_np.tofile(out_dir / dense_name)
            hidden_np.astype(np.float16).tofile(out_dir / hidden_file)
            samples_out.append({
                "id": sid,
                "kind": "reference",
                "valid_tokens": valid,
                "max_length": valid,
                "token_count": valid,
                "truncated": False,
                "position_max": int(max(positions)),
                "dense_file": dense_name,
                "hidden_file": hidden_file,
                "dense_shape": [hidden_size],
                "hidden_shape": [1, hidden_size, 1, s_expected],
                "dense_norm": dense_norm,
                "infer_seconds": infer_seconds,
                "phase_seconds": {
                    "embed": t_embed,
                    "mask": t_mask,
                    "layers_total": float(sum(layer_times)),
                    "cls": t_cls,
                },
            })
            print(
                f"{sid}: valid={valid} S={s_expected} infer={infer_seconds:.2f}s "
                f"embed={t_embed:.3f}s mask={t_mask:.3f}s layers={sum(layer_times):.2f}s "
                f"cls={t_cls:.3f}s norm={dense_norm:.6f} rss={rss_mb():.0f} MB",
                flush=True,
            )

        manifest = {
            "spec": "Final #42 multi-asset roles dump (Python Core AI runtime; NOT Swift CLI)",
            "compute": compute_label,
            "padded_length": s_expected,
            "hidden_size": hidden_size,
            "bundle": str(bundle),
            "roles": roles,
            "embedding_table": str(table_path),
            "reference": args.ref,
            "hidden_layout": f"row-major float16 little-endian, shape (1,{hidden_size},1,{s_expected})",
            "dense_layout": f"float16 little-endian, shape ({hidden_size})",
            "mask_mode": "layers.mask entrypoint (int32 keep -> f16 additive)",
            "ids_from_reference": True,
            "load_seconds": load_seconds,
            "max_rss_mb": rss_mb(),
            "evidence_boundary": (
                "asset-level Python runtime; sparse/ColBERT host CPU heads (hybrid); "
                "preferred compute unit is not residency evidence"
            ),
            "samples": samples_out,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=1, ensure_ascii=False))
        print(f"wrote {len(samples_out)} samples to {out_dir}", flush=True)
    finally:
        if l_model is not None:
            try:
                await l_ctx.__aexit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                print(f"warning: layers exit: {exc}", flush=True)
        if p_model is not None:
            try:
                await p_ctx.__aexit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                print(f"warning: prepost exit: {exc}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compute", choices=["ane", "cpu"], default="ane")
    ap.add_argument("--samples", default="zh_long")
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
