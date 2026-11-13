#!/usr/bin/env python3
"""Compare ANE asset final hidden states to an HF reference hidden (valid rows).

Inputs:
  --manifest  : ANE dump manifest.json (hidden_file, valid_tokens)
  --hf-dir    : directory containing hidden4l_<id>.f16 (1,V,1024), f16
  --out       : report JSON

Used by the 4L HF intermediate gate next round. Thresholds: hidden valid-token
PSNR >= 50 dB (team-lead), plus cosine/max_abs reported; CLS is covered by the
dense/sparse/colbert judge.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def metrics(ref: np.ndarray, cand: np.ndarray) -> dict:
    r = ref.astype(np.float32)
    c = cand.astype(np.float32)
    d = r - c
    mse = float(np.mean(d * d))
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))
    R = r.reshape(-1, r.shape[-1])
    C = c.reshape(-1, c.shape[-1])
    num = np.sum(R * C, axis=1)
    den = np.linalg.norm(R, axis=1) * np.linalg.norm(C, axis=1)
    cos = np.divide(num, den, out=np.ones_like(num), where=den > 0)
    return {
        "psnr_db": psnr,
        "cosine_mean": float(cos.mean()),
        "cosine_min": float(cos.min()),
        "max_abs": float(np.abs(d).max()),
        "mean_abs": float(np.abs(d).mean()),
        "finite": bool(np.isfinite(c).all()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--psnr-min", type=float, default=50.0)
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    dump_dir = Path(args.manifest).parent
    hf_dir = Path(args.hf_dir)
    samples = []
    for entry in manifest["samples"]:
        sid = entry["id"]
        if not entry.get("hidden_file"):
            continue
        valid = int(entry["valid_tokens"])
        ane = np.fromfile(dump_dir / entry["hidden_file"], dtype=np.float16)
        seq = ane.size // 1024
        if seq < valid:
            raise SystemExit(f"{sid}: ANE hidden seq {seq} < valid {valid}")
        # BC1S -> (1,S,1024) -> first valid rows.
        ane = ane.reshape(1, 1024, 1, seq).transpose(0, 3, 2, 1)[:, :valid, 0, :]
        hf_path = hf_dir / f"hidden4l_{sid}.f16"
        hf = np.fromfile(hf_path, dtype=np.float16)
        hf = hf.reshape(1, valid, 1024)
        m = metrics(hf, ane)
        strict = m["psnr_db"] >= args.psnr_min and m["finite"]
        samples.append({
            "id": sid,
            "valid_tokens": valid,
            "hidden": m,
            "verdict": {"hidden_psnr_50db": "PASS" if strict else "FAIL"},
        })
        print(f"{sid}: hidden psnr={m['psnr_db']:.2f}dB "
              f"cos_mean={m['cosine_mean']:.8f} max_abs={m['max_abs']:.6f} "
              f"{'PASS' if strict else 'FAIL'}")

    report = {
        "spec": "ANE asset hidden vs HF hidden (valid rows)",
        "manifest": str(Path(args.manifest)),
        "hf_dir": str(hf_dir),
        "thresholds": {"hidden_psnr_min_db": args.psnr_min},
        "samples": samples,
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("evidence:", args.out)
    return 0 if all(s["verdict"]["hidden_psnr_50db"] == "PASS" for s in samples) else 1


if __name__ == "__main__":
    raise SystemExit(main())
