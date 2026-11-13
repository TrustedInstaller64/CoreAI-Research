#!/usr/bin/env python3
"""Split-process S=8192 asset parity: layers-only (ANE) vs 24L full (MPSGraph).

Per team-lead direction (2026-11-11), each side runs in its own process so only
one 24L asset is resident at a time; a light numpy script compares outputs.

A side: layers-only asset
  asset-build/full_build_hf_fp16_bidi_tiled_layers24_verify
  main SHA ba55af2c..., actual functions mask + layer_00..23 (fully ANE).
B side: 24L full asset
  asset-build/full_build_hf_fp16_bidi_tiled
  main SHA bae130bc..., MPSGraph fallback (no ANE regions).

Both get the SAME deterministic hidden f16 (1,1024,1,8192) and the SAME int32
mask (1,8192), valid=7168. This is asset equivalence at S=8192 (same weights /
primitive), NOT HF parity and NOT an ANE-residency claim for the full asset.

Usage:
  # side A (layers-only), layer_00 only
  USE_OS_COREAI=1 ... python layers_vs_full_s8192.py run --side layers \
    --max-layers 1 --acknowledge-memory \
    --output results/layers_vs_full_s8192/A_L1.f16 \
    --meta results/layers_vs_full_s8192/A_L1.json
  # side B (full asset), layer_00 only
  ... run --side full --max-layers 1 --acknowledge-memory \
    --output results/layers_vs_full_s8192/B_L1.f16 \
    --meta results/layers_vs_full_s8192/B_L1.json
  # offline compare
  ... compare --a .../A_L1.f16 --b .../B_L1.f16 --valid 7168 \
    --out results/layers_vs_full_s8192.json

For 24 layers use --max-layers 24 (each side still one asset). If OOM, fall
back to an S=1024 layers-only verify asset (needs asset-build) with explicit
shape boundary. Do not run a 24L torch 8192 reference.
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

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
DEFAULT_LAYERS = (EVIDENCE / "asset-build"
                  / "full_build_hf_fp16_bidi_tiled_layers24_verify")
DEFAULT_FULL = EVIDENCE / "asset-build" / "full_build_hf_fp16_bidi_tiled"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def vector_metrics(a: np.ndarray, b: np.ndarray) -> dict:
    af = a.astype(np.float32).reshape(-1)
    bf = b.astype(np.float32).reshape(-1)
    d = af - bf
    mse = float(np.mean(d * d))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))
    na, nb = float(np.linalg.norm(af)), float(np.linalg.norm(bf))
    cos = 1.0 if na == 0 and nb == 0 else (
        0.0 if na == 0 or nb == 0 else float(np.dot(af, bf) / (na * nb)))
    return {
        "psnr_db": psnr,
        "cosine": cos,
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
    }


def host_cls(hidden_bc1s: np.ndarray) -> np.ndarray:
    # CLS = position 0 row; L2 normalize (host CLS per #40).
    cls = hidden_bc1s[:, :, :, 0].astype(np.float32).reshape(1, 1024)
    norm = np.linalg.norm(cls, axis=-1, keepdims=True)
    return np.divide(cls, norm, out=np.zeros_like(cls), where=norm > 0)


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    af = a.astype(np.float32)
    bf = b.astype(np.float32)
    d = af - bf
    mse = float(np.mean(d * d))
    psnr = float("inf") if mse == 0.0 else float(10.0 * np.log10(1.0 / mse))
    A = np.moveaxis(af, 1, -1).reshape(-1, 1024)
    B = np.moveaxis(bf, 1, -1).reshape(-1, 1024)
    num = np.sum(A * B, axis=1)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    cos = np.divide(num, den, out=np.ones_like(num), where=den > 0)
    return {
        "psnr_db": psnr,
        "cosine_mean": float(cos.mean()),
        "cosine_min": float(cos.min()),
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
    }


async def run_asset(asset: Path, hidden: np.ndarray, int_mask: np.ndarray,
                    max_layers: int, per_layer_dir: Path | None, compute: str):
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions

    if not SpecializationOptions.is_supported():
        raise SystemExit("requires USE_OS_COREAI=1")
    opts = (SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()) if compute == "ane"
        else SpecializationOptions.cpu_only())
    local_mask = ((1 - int_mask.astype(np.int16)).astype(np.float16)
                  .reshape(1, int_mask.shape[1], 1, 1) * np.float16(-40000.0))
    timings = []
    t0 = time.time()
    async with AIModelAsset.load(asset).executable(opts) as model:
        mask_fn = model.load_function("mask")
        if mask_fn is None:
            raise SystemExit("asset missing mask function")
        mask_out = await mask_fn({"attention_mask": NDArray(int_mask)})
        asset_mask = next(iter(mask_out.values())).numpy().astype(np.float16)
        mask_diff = float(np.abs(asset_mask.astype(np.float32)
                                 - local_mask.astype(np.float32)).max())
        x = hidden.astype(np.float16)
        for index in range(max_layers):
            name = f"layer_{index:02d}"
            fn = model.load_function(name)
            if fn is None:
                raise SystemExit(f"asset missing {name}")
            t = time.time()
            outs = await fn({
                "hidden_states": NDArray(x),
                "attention_mask": NDArray(asset_mask),
            })
            x = next(iter(outs.values())).numpy().astype(np.float16)
            timings.append({"layer": name, "seconds": time.time() - t,
                            "norm": float(np.linalg.norm(x.astype(np.float32)))})
            if per_layer_dir is not None:
                per_layer_dir.mkdir(parents=True, exist_ok=True)
                np.ascontiguousarray(x).tofile(per_layer_dir / f"{name}.f16")
            print(f"{name}: {timings[-1]['seconds']:.2f}s "
                  f"norm={timings[-1]['norm']:.4f}", flush=True)
    return x, asset_mask, mask_diff, timings, time.time() - t0


def cmd_run(args) -> int:
    if not args.acknowledge_memory:
        print("refusing without --acknowledge-memory (S=8192, ~2.3 GB)", file=sys.stderr)
        return 2
    bundle = args.layers_bundle if args.side == "layers" else args.full_bundle
    bundle = bundle.resolve()
    meta = json.loads((bundle / "metadata.json").read_text())
    asset = bundle / meta["assets"]["main"]
    asset_sha = sha256_file(asset / "main.mlirb")

    rng = np.random.default_rng(args.seed)
    hidden = rng.standard_normal((1, 1024, 1, args.seq)).astype(np.float16)
    int_mask = np.ones((1, args.seq), dtype=np.int32)
    int_mask[:, args.valid:] = 0

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    per_layer_dir = Path(args.per_layer_dir) if args.per_layer_dir else None
    print(f"side={args.side} asset={asset}")
    print(f"sha256={asset_sha} seq={args.seq} valid={args.valid} "
          f"layers={args.max_layers}", flush=True)
    x, asset_mask, mask_diff, timings, total = asyncio.run(
        run_asset(asset, hidden, int_mask, args.max_layers, per_layer_dir,
                  args.compute)
    )
    np.ascontiguousarray(x).tofile(out)
    if per_layer_dir is not None:
        per_layer_dir.mkdir(parents=True, exist_ok=True)
        np.ascontiguousarray(x).tofile(per_layer_dir / "final.f16")
    meta_out = {
        "side": args.side,
        "bundle": str(bundle),
        "asset": str(asset),
        "asset_main_sha256": asset_sha,
        "seq": args.seq,
        "valid": args.valid,
        "seed": args.seed,
        "max_layers": args.max_layers,
        "compute": args.compute,
        "mask_max_abs_vs_local": mask_diff,
        "seconds_total": total,
        "timings": timings,
        "rss_mb_max": round(rss_mb(), 1),
        "output": str(out),
        "output_sha256": sha256_file(out),
        "note": ("layers-only asset" if args.side == "layers"
                 else "24L full asset (MPSGraph fallback; no ANE regions)"),
    }
    Path(args.meta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.meta).write_text(json.dumps(meta_out, indent=2))
    print(f"wrote {out} and {args.meta}; rss_max={meta_out['rss_mb_max']} MB")
    return 0


def cmd_compare(args) -> int:
    a = np.fromfile(args.a, dtype=np.float16)
    b = np.fromfile(args.b, dtype=np.float16)
    if a.size != b.size:
        raise SystemExit(f"size mismatch {a.size} vs {b.size}")
    # Inferred BC1S shape.
    seq = a.size // 1024
    a = a.reshape(1, 1024, 1, seq)
    b = b.reshape(1, 1024, 1, seq)
    valid = min(args.valid, seq)
    m_all = metrics(a, b)
    m_valid = metrics(a[:, :, :, :valid], b[:, :, :, :valid])
    strict = m_valid["psnr_db"] >= 60.0 and m_valid["cosine_mean"] >= 0.99999
    minimum = m_valid["psnr_db"] >= 50.0
    cls_m = vector_metrics(host_cls(a), host_cls(b))
    a_meta = json.loads(Path(args.a_meta).read_text()) if args.a_meta else {}
    b_meta = json.loads(Path(args.b_meta).read_text()) if args.b_meta else {}
    report = {
        "spec": "Split-process S=8192 asset parity: layers-only vs 24L full",
        "a": {"file": args.a, "meta": a_meta},
        "b": {"file": args.b, "meta": b_meta},
        "seq": seq,
        "valid": valid,
        "all": m_all,
        "valid_rows": m_valid,
        "host_cls": {
            **cls_m,
            "verdict": {
                "cos_0_9999": "PASS" if cls_m["cosine"] >= 0.9999 else "FAIL",
                "cos_0_99999": "PASS" if cls_m["cosine"] >= 0.99999 else "FAIL",
                "psnr_50db": "PASS" if cls_m["psnr_db"] >= 50.0 else "FAIL",
            },
        },
        "thresholds": {"gate_a_min_psnr_db": 50.0,
                       "strict_psnr_db": 60.0, "strict_cosine": 0.99999,
                       "cls_cosine_min_0_9999": 0.9999,
                       "cls_cosine_min_0_99999": 0.99999},
        "verdict": {
            "strict_60_0_99999": "PASS" if strict else "FAIL",
            "gate_a_min_50db": "PASS" if minimum else "FAIL",
        },
        "scope_note": (
            "Asset equivalence at S=8192 (same weights/primitive). Layers-only "
            "is fully ANE; full asset is MPSGraph fallback with no ANE regions. "
            "NOT HF parity; exact 8192 HF remains UNVERIFIED."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["verdict"], indent=1))
    print(f"valid psnr={m_valid['psnr_db']:.2f}dB "
          f"cos_mean={m_valid['cosine_mean']:.8f} "
          f"cos_min={m_valid['cosine_min']:.8f} "
          f"max_abs={m_valid['max_abs']:.6f}")
    print("evidence:", out)
    return 0


def cmd_compare_series(args) -> int:
    a_dir = Path(args.a_dir)
    b_dir = Path(args.b_dir)
    layers = []
    for index in range(args.max_layers):
        name = f"layer_{index:02d}"
        a = np.fromfile(a_dir / f"{name}.f16", dtype=np.float16)
        b = np.fromfile(b_dir / f"{name}.f16", dtype=np.float16)
        if a.size != b.size:
            raise SystemExit(f"{name}: size mismatch")
        seq = a.size // 1024
        a = a.reshape(1, 1024, 1, seq)
        b = b.reshape(1, 1024, 1, seq)
        valid = min(args.valid, seq)
        m_all = metrics(a, b)
        m_valid = metrics(a[:, :, :, :valid], b[:, :, :, :valid])
        strict = m_valid["psnr_db"] >= 60.0 and m_valid["cosine_mean"] >= 0.99999
        minimum = m_valid["psnr_db"] >= 50.0
        layers.append({
            "layer": name,
            "all": m_all,
            "valid": m_valid,
            "verdict": {
                "strict_60_0_99999": "PASS" if strict else "FAIL",
                "gate_a_min_50db": "PASS" if minimum else "FAIL",
            },
        })
        print(f"{name}: valid psnr={m_valid['psnr_db']:.2f}dB "
              f"cos_mean={m_valid['cosine_mean']:.8f} strict={'PASS' if strict else 'FAIL'}")

    a_final = np.fromfile(a_dir / "final.f16", dtype=np.float16)
    b_final = np.fromfile(b_dir / "final.f16", dtype=np.float16)
    seq = a_final.size // 1024
    a_final = a_final.reshape(1, 1024, 1, seq)
    b_final = b_final.reshape(1, 1024, 1, seq)
    valid = min(args.valid, seq)
    final_all = metrics(a_final, b_final)
    final_valid = metrics(a_final[:, :, :, :valid], b_final[:, :, :, :valid])
    cls_m = vector_metrics(host_cls(a_final), host_cls(b_final))
    report = {
        "spec": "Split-process S=8192 asset parity, per-layer + final + host CLS",
        "a_dir": str(a_dir),
        "b_dir": str(b_dir),
        "max_layers": args.max_layers,
        "valid": valid,
        "layers": layers,
        "final": {
            "all": final_all,
            "valid": final_valid,
            "verdict": {
                "strict_60_0_99999": (
                    "PASS" if final_valid["psnr_db"] >= 60.0
                    and final_valid["cosine_mean"] >= 0.99999 else "FAIL"),
                "gate_a_min_50db": (
                    "PASS" if final_valid["psnr_db"] >= 50.0 else "FAIL"),
            },
        },
        "host_cls": {
            **cls_m,
            "verdict": {
                "cos_0_9999": "PASS" if cls_m["cosine"] >= 0.9999 else "FAIL",
                "cos_0_99999": "PASS" if cls_m["cosine"] >= 0.99999 else "FAIL",
                "psnr_50db": "PASS" if cls_m["psnr_db"] >= 50.0 else "FAIL",
            },
        },
        "scope_note": (
            "Asset equivalence at S=8192 (layers-only ANE vs full MPSGraph). "
            "Cross-engine; NOT HF parity. host CLS = position 0 + L2."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report["final"]["verdict"], indent=1))
    print(f"final valid psnr={final_valid['psnr_db']:.2f}dB "
          f"cos_mean={final_valid['cosine_mean']:.8f}")
    print(f"host CLS cos={cls_m['cosine']:.8f} psnr={cls_m['psnr_db']:.2f}dB")
    print("evidence:", out)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    r = sub.add_parser("run")
    r.add_argument("--side", choices=["layers", "full"], required=True)
    r.add_argument("--layers-bundle", type=Path, default=DEFAULT_LAYERS)
    r.add_argument("--full-bundle", type=Path, default=DEFAULT_FULL)
    r.add_argument("--seq", type=int, default=8192)
    r.add_argument("--valid", type=int, default=7168)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-layers", type=int, default=1)
    r.add_argument("--compute", choices=["ane", "cpu"], default="ane",
                   help="cpu = same-engine diagnostic for export numerics")
    r.add_argument("--output", required=True)
    r.add_argument("--meta", required=True)
    r.add_argument("--per-layer-dir")
    r.add_argument("--acknowledge-memory", action="store_true")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--a-meta")
    c.add_argument("--b-meta")
    c.add_argument("--valid", type=int, default=7168)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_compare)

    s = sub.add_parser("compare-series")
    s.add_argument("--a-dir", required=True)
    s.add_argument("--b-dir", required=True)
    s.add_argument("--max-layers", type=int, default=24)
    s.add_argument("--valid", type=int, default=7168)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_compare_series)

    args = ap.parse_args()
    if args.mode == "run" and not (1 <= args.max_layers <= 24):
        raise SystemExit("--max-layers 1..24")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
