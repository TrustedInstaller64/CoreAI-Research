#!/usr/bin/env python3
"""Implementation-parity comparison: Q-B (Bidi) candidate vs F production candidate.

Both inputs are candidate JSONs produced by the same dump pipeline:
  {"samples":[{"id","dense":{dtype,shape,data_b64},"sparse":{...},
               "colbert":{dtype,shape,data_b64},
               "meta":{"valid_tokens":n,...}}]}

The reference for this comparison is the **F production asset**
`asset-build/full_build_hf_fp16` (int32, 26 entrypoints, SHA eeb08e9e…).
`full_build_hf_fp16_additive` is a #33 probe variant and must not be used as
the production baseline.

Thresholds (architecture #7 / #36 quality matrix):
  dense:   cosine >= 0.99999 and PSNR(peak=1) >= 60 dB
  colbert: mean token cosine >= 0.99999 and PSNR >= 60 dB (min reported)
  sparse:  jaccard >= 0.99, score ratio in [0.999,1.001], full PSNR >= 60 dB

Latency is NOT a parity gate (user decision: gate = ANE structure + parity;
latency reported separately by #27/#37).
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np

SPARSE_VOCAB = 250_002
NP_DTYPES = {"float16": np.float16, "float32": np.float32, "float64": np.float64}


def decode(obj: dict) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(obj["data_b64"]), dtype=NP_DTYPES[obj["dtype"]])
    return arr.reshape(obj["shape"]).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def psnr_db(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((peak * peak) / mse))


def compare_sample(f: dict, q: dict, th: dict) -> dict:
    sid = f["id"]
    valid = int(f.get("meta", {}).get("valid_tokens")
                or q.get("meta", {}).get("valid_tokens") or 0)
    if valid <= 0:
        raise SystemExit(f"{sid}: missing valid_tokens in candidate meta")
    out = {"id": sid, "valid_tokens": valid}

    # dense
    fd = decode(f["dense"])
    qd = decode(q["dense"])
    dense_cos = cosine(fd, qd)
    dense_psnr = psnr_db(fd, qd)
    dense_max = float(np.abs(fd - qd).max())
    dense_pass = dense_cos >= th["dense_cos_min"] and dense_psnr >= th["dense_psnr_min"]
    out["dense"] = {
        "cosine": dense_cos, "psnr_db": dense_psnr, "max_abs": dense_max,
        "status": "PASS" if dense_pass else "FAIL",
        "thresholds": {"cosine_min": th["dense_cos_min"], "psnr_min": th["dense_psnr_min"]},
    }

    # sparse
    fs = {str(k): float(v) for k, v in f["sparse"].items()}
    qs = {str(k): float(v) for k, v in q["sparse"].items()}
    keys_f, keys_q = set(fs), set(qs)
    union = keys_f | keys_q
    common = keys_f & keys_q
    jaccard = len(common) / len(union) if union else 1.0
    dot = sum(fs[k] * qs[k] for k in union)
    self_f = sum(v * v for v in fs.values())
    score_ratio = dot / self_f if self_f > 0 else 1.0
    fv = np.zeros(SPARSE_VOCAB, dtype=np.float32)
    qv = np.zeros(SPARSE_VOCAB, dtype=np.float32)
    for k, v in fs.items():
        fv[int(k)] = v
    for k, v in qs.items():
        qv[int(k)] = v
    sparse_psnr = psnr_db(fv, qv)
    sparse_cos = cosine(fv, qv)
    sparse_max = float(np.abs(fv - qv).max())
    sparse_pass = (
        jaccard >= th["sparse_jaccard_min"]
        and th["sparse_ratio_min"] <= score_ratio <= th["sparse_ratio_max"]
        and sparse_psnr >= th["sparse_psnr_min"]
    )
    out["sparse"] = {
        "jaccard": jaccard, "score_ratio": score_ratio,
        "cosine": sparse_cos, "psnr_db": sparse_psnr, "max_abs": sparse_max,
        "keys_f": len(fs), "keys_q": len(qs),
        "status": "PASS" if sparse_pass else "FAIL",
        "thresholds": {
            "jaccard_min": th["sparse_jaccard_min"],
            "ratio_range": [th["sparse_ratio_min"], th["sparse_ratio_max"]],
            "psnr_min": th["sparse_psnr_min"],
        },
    }

    # colbert
    fc = decode(f["colbert"])
    qc = decode(q["colbert"])
    rows = valid - 1
    if fc.shape[0] < rows or qc.shape[0] < rows or fc.shape[1] != qc.shape[1]:
        raise SystemExit(f"{sid}: colbert shapes {fc.shape}/{qc.shape} < rows {rows}")
    fv2, qv2 = fc[:rows], qc[:rows]
    token_cos = np.array([cosine(a, b) for a, b in zip(fv2, qv2)])
    colbert_psnr = psnr_db(fv2, qv2)
    colbert_max = float(np.abs(fv2 - qv2).max())
    colbert_pass = (
        float(token_cos.mean()) >= th["colbert_cos_mean_min"]
        and colbert_psnr >= th["colbert_psnr_min"]
    )
    out["colbert"] = {
        "token_cosine_min": float(token_cos.min()),
        "token_cosine_mean": float(token_cos.mean()),
        "psnr_db": colbert_psnr, "max_abs": colbert_max,
        "rows": rows,
        "status": "PASS" if colbert_pass else "FAIL",
        "thresholds": {
            "cosine_mean_min": th["colbert_cos_mean_min"],
            "psnr_min": th["colbert_psnr_min"],
        },
        "min_note": "token cosine min reported but not part of the pass gate",
    }

    out["status"] = (
        "PASS" if all(out[h]["status"] == "PASS" for h in ("dense", "sparse", "colbert"))
        else "FAIL"
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--f", required=True, help="F production candidate JSON (int32 asset)")
    ap.add_argument("--q", required=True, help="Q-B candidate JSON")
    ap.add_argument("--out", required=True)
    ap.add_argument("--f-label", default="F production (full_build_hf_fp16, int32)")
    ap.add_argument("--q-label", default="Q-B (Bidi tiled)")
    ap.add_argument("--dense-cos-min", type=float, default=0.99999)
    ap.add_argument("--dense-psnr-min", type=float, default=60.0)
    ap.add_argument("--colbert-cos-mean-min", type=float, default=0.99999)
    ap.add_argument("--colbert-psnr-min", type=float, default=60.0)
    ap.add_argument("--sparse-jaccard-min", type=float, default=0.99)
    ap.add_argument("--sparse-ratio-min", type=float, default=0.999)
    ap.add_argument("--sparse-ratio-max", type=float, default=1.001)
    ap.add_argument("--sparse-psnr-min", type=float, default=60.0)
    args = ap.parse_args()

    th = {
        "dense_cos_min": args.dense_cos_min,
        "dense_psnr_min": args.dense_psnr_min,
        "colbert_cos_mean_min": args.colbert_cos_mean_min,
        "colbert_psnr_min": args.colbert_psnr_min,
        "sparse_jaccard_min": args.sparse_jaccard_min,
        "sparse_ratio_min": args.sparse_ratio_min,
        "sparse_ratio_max": args.sparse_ratio_max,
        "sparse_psnr_min": args.sparse_psnr_min,
    }

    f = json.loads(Path(args.f).read_text())
    q = json.loads(Path(args.q).read_text())
    q_by_id = {s["id"]: s for s in q.get("samples", [])}
    samples = []
    for fs in f.get("samples", []):
        qs = q_by_id.get(fs["id"])
        if qs is None:
            samples.append({"id": fs["id"], "status": "UNVERIFIED",
                            "reason": "missing from Q-B candidate"})
            continue
        samples.append(compare_sample(fs, qs, th))

    summary = {"PASS": 0, "FAIL": 0, "UNVERIFIED": 0}
    for s in samples:
        summary[s["status"]] += 1
    report = {
        "spec": "Q-B vs F implementation parity (same real weights, same ids/mask, S=8192)",
        "f": {"path": args.f, "label": args.f_label},
        "q": {"path": args.q, "label": args.q_label},
        "thresholds": th,
        "latency_note": (
            "speed is recorded only, not a rejection gate; user priority is "
            "FULL ANE > full performance/quality > speed (latency reported by #27/#37)"
        ),
        "samples": samples,
        "summary": summary,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))

    print(json.dumps(summary, indent=1))
    for s in samples:
        if s["status"] == "UNVERIFIED":
            print(f"{s['id']}: UNVERIFIED ({s.get('reason')})")
            continue
        d, sp, c = s["dense"], s["sparse"], s["colbert"]
        print(
            f"{s['id']}: {s['status']} | dense cos={d['cosine']:.8f} "
            f"psnr={d['psnr_db']:.1f}dB max={d['max_abs']:.5f} | "
            f"sparse jac={sp['jaccard']:.4f} ratio={sp['score_ratio']:.6f} "
            f"psnr={sp['psnr_db']:.1f}dB | colbert cos_mean={c['token_cosine_mean']:.8f} "
            f"min={c['token_cosine_min']:.8f} psnr={c['psnr_db']:.1f}dB"
        )
    print("evidence:", out)
    return 0 if summary["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
