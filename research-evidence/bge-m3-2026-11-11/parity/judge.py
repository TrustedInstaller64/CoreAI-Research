#!/usr/bin/env python3
"""Judge a Core AI BGE-M3 candidate against the HF reference.

Candidate schema (same tensor encoding as the reference):
  {"samples": [{
      "id": "en_short",
      "dense":   {"dtype": "float16", "shape": [1024], "data_b64": "..."},
      "sparse":  {"123": 0.5, ...},
      "colbert": {"dtype": "float16", "shape": [n, 1024], "data_b64": "..."}
  }, ...]}
Missing head keys are reported as UNVERIFIED, not silently skipped.

Verdicts:
  exact_parity is PASS only in `same-pad` mode (candidate padded to the same
  sequence length as the reference). In `cross-pad` mode the graph always runs
  at S=8192 while the reference samples have length 2..512, so exact parity is
  UNVERIFIED; the tolerance verdict uses measured FP16 padding corridors and is
  a separate claim.

This script does no model loading and needs only numpy.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

DEFAULT_THRESHOLDS = {
    "same-pad": {
        "dense_cosine_min": 0.9999,
        "dense_max_abs_max": 0.01,
        "colbert_cosine_min": 0.9999,
        "colbert_cosine_mean_min": 0.99995,
        "colbert_max_abs_max": 0.01,
        "sparse_cosine_min": 0.999,
        "sparse_jaccard_min": 0.98,
        "sparse_common_max_abs_max": 0.01,
        "sparse_score_ratio_min": 0.99,
        "sparse_score_ratio_max": 1.01,
        "sparse_self_ratio_min": 0.98,
        "sparse_self_ratio_max": 1.02,
        "dense_psnr_min": 50.0,
        "colbert_psnr_min": 50.0,
        "sparse_psnr_min": 50.0,
    },
    "cross-pad": {
        # FP16 padding-length change measured up to dense max_abs 0.046 by #12;
        # the corridor is deliberately wider than the same-pad budget.
        "dense_cosine_min": 0.999,
        "dense_max_abs_max": 0.06,
        "colbert_cosine_min": 0.999,
        "colbert_cosine_mean_min": 0.9995,
        "colbert_max_abs_max": 0.06,
        "sparse_cosine_min": 0.999,
        "sparse_jaccard_min": 0.98,
        "sparse_common_max_abs_max": 0.01,
        "sparse_score_ratio_min": 0.99,
        "sparse_score_ratio_max": 1.01,
        "sparse_self_ratio_min": 0.98,
        "sparse_self_ratio_max": 1.02,
        "dense_psnr_min": 50.0,
        "colbert_psnr_min": 50.0,
        "sparse_psnr_min": 50.0,
    },
    # Acceptance convention for an FP16 asset compared to the official FP16
    # reference (FlagEmbedding use_fp16=True). The per-token ColBERT minimum is
    # diagnostic only: the official HF-FP16 reference itself scores min 0.9951
    # vs HF-FP32 on zh_long (#48), so a token-min hard gate is not attainable
    # in FP16. The hard ColBERT gate is the distribution (mean) plus the
    # retrieval-relevant MaxSim difference.
    "fp16-stats": {
        "dense_cosine_min": 0.9999,
        "dense_max_abs_max": 0.01,
        "colbert_cosine_min": None,
        "colbert_cosine_mean_min": 0.999,
        "colbert_max_abs_max": 0.06,
        "colbert_maxsim_abs_diff_max": 0.001,
        "sparse_cosine_min": 0.999,
        "sparse_jaccard_min": 0.98,
        "sparse_common_max_abs_max": 0.01,
        "sparse_score_ratio_min": 0.99,
        "sparse_score_ratio_max": 1.01,
        "sparse_self_ratio_min": 0.98,
        "sparse_self_ratio_max": 1.02,
        "dense_psnr_min": 50.0,
        "colbert_psnr_min": 50.0,
        "sparse_psnr_min": 50.0,
    },
}

SPARSE_VOCAB = 250_002


def psnr_db(ref: np.ndarray, cand: np.ndarray, peak: float = 1.0) -> float:
    """PSNR with a fixed peak of 1.0 (same convention as the #8 probe).

    dense/ColBERT are unit-norm; sparse weights are not normalized, so this
    sparse PSNR is scale-sensitive and is reported alongside the dict metrics.
    """
    mse = float(np.mean((ref.astype(np.float64) - cand.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((peak * peak) / mse))

NP_DTYPES = {"float16": np.float16, "float32": np.float32, "float64": np.float64}


def decode(obj: dict) -> np.ndarray:
    dtype = NP_DTYPES[obj["dtype"]]
    arr = np.frombuffer(base64.b64decode(obj["data_b64"]), dtype=dtype)
    return arr.reshape(obj["shape"]).astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def judge_sample(ref: dict, cand: dict, mode: str, th: dict) -> dict:
    sid = ref["id"]
    s = {"id": sid, "heads": {}}

    def verdict(metrics: dict, present: bool, failures: list[str]) -> dict:
        if not present:
            return {"status": "UNVERIFIED", "reason": "candidate has no such head output",
                    "metrics": metrics}
        return {"status": "FAIL" if failures else "PASS", "metrics": metrics,
                "failures": failures}

    # --- dense ---------------------------------------------------------------
    dmetrics: dict = {}
    dfail: list[str] = []
    if "dense" in cand:
        r = decode(ref["dense"])
        c = decode(cand["dense"])
        if r.shape != c.shape:
            dfail.append(f"shape {c.shape} != {r.shape}")
            dmetrics["shape"] = [list(c.shape), list(r.shape)]
        else:
            cos = cosine(r, c)
            mabs = float(np.abs(r - c).max())
            psnr = psnr_db(r, c)
            dmetrics.update({
                "cosine": cos,
                "max_abs": mabs,
                "psnr_db": psnr,
                "norm_ref": float(np.linalg.norm(r)),
                "norm_candidate": float(np.linalg.norm(c)),
            })
            if cos < th["dense_cosine_min"]:
                dfail.append(f"cosine {cos:.8f} < {th['dense_cosine_min']}")
            if mabs > th["dense_max_abs_max"]:
                dfail.append(f"max_abs {mabs:.6f} > {th['dense_max_abs_max']}")
            if psnr < th["dense_psnr_min"]:
                dfail.append(f"psnr {psnr:.2f} dB < {th['dense_psnr_min']} dB")
    s["heads"]["dense"] = verdict(dmetrics, "dense" in cand, dfail)

    # --- sparse --------------------------------------------------------------
    smetrics: dict = {}
    sfail: list[str] = []
    if "sparse" in cand:
        ref_d = {str(k): float(v) for k, v in ref["sparse"].items()}
        cand_d = {str(k): float(v) for k, v in cand["sparse"].items()}
        keys = set(ref_d) | set(cand_d)
        missing = sorted(set(ref_d) - set(cand_d), key=int)
        extra = sorted(set(cand_d) - set(ref_d), key=int)
        common = set(ref_d) & set(cand_d)
        dot = sum(ref_d.get(k, 0.0) * cand_d.get(k, 0.0) for k in keys)
        self_r = sum(v * v for v in ref_d.values())
        self_c = sum(v * v for v in cand_d.values())
        denom = (self_r ** 0.5) * (self_c ** 0.5)
        cos = dot / denom if denom > 0 else (1.0 if not keys else 0.0)
        # The official sparse score is a raw dict dot product, not a cosine:
        # a global weight-scale error changes retrieval scores even when the
        # dict direction is unchanged. Keep both scale-sensitive ratios.
        score_ratio = dot / self_r if self_r > 0 else 1.0
        self_ratio = self_c / self_r if self_r > 0 else 1.0
        union = set(ref_d) | set(cand_d)
        jaccard = len(common) / len(union) if union else 1.0
        common_max = max((abs(ref_d[k] - cand_d[k]) for k in common), default=0.0)
        smetrics.update({
            "keys_ref": len(ref_d),
            "keys_candidate": len(cand_d),
            "missing_keys": missing[:20],
            "missing_key_count": len(missing),
            "extra_keys": extra[:20],
            "extra_key_count": len(extra),
            "jaccard": jaccard,
            "cosine": cos,
            "dot": dot,
            "self_ref": self_r,
            "self_candidate": self_c,
            "score_ratio": score_ratio,
            "self_ratio": self_ratio,
            "common_max_abs": common_max,
        })
        if cos < th["sparse_cosine_min"]:
            sfail.append(f"sparse cosine {cos:.8f} < {th['sparse_cosine_min']}")
        if jaccard < th["sparse_jaccard_min"]:
            sfail.append(f"jaccard {jaccard:.5f} < {th['sparse_jaccard_min']}")
        if common_max > th["sparse_common_max_abs_max"]:
            sfail.append(
                f"common max_abs {common_max:.6f} > {th['sparse_common_max_abs_max']}")
        if not (th["sparse_score_ratio_min"] <= score_ratio <= th["sparse_score_ratio_max"]):
            sfail.append(
                f"score_ratio {score_ratio:.6f} outside "
                f"[{th['sparse_score_ratio_min']}, {th['sparse_score_ratio_max']}]")
        if not (th["sparse_self_ratio_min"] <= self_ratio <= th["sparse_self_ratio_max"]):
            sfail.append(
                f"self_ratio {self_ratio:.6f} outside "
                f"[{th['sparse_self_ratio_min']}, {th['sparse_self_ratio_max']}]")

        # Full-vocabulary projection for cosine/PSNR/max_abs (specials are not
        # stored in the public dict, so they stay zero on both sides).
        ref_full = np.zeros(SPARSE_VOCAB, dtype=np.float32)
        cand_full = np.zeros(SPARSE_VOCAB, dtype=np.float32)
        for k, v in ref_d.items():
            ref_full[int(k)] = v
        for k, v in cand_d.items():
            cand_full[int(k)] = v
        sparse_psnr = psnr_db(ref_full, cand_full)
        smetrics.update({
            "full_cosine": cosine(ref_full, cand_full),
            "full_max_abs": float(np.abs(ref_full - cand_full).max()),
            "full_psnr_db": sparse_psnr,
            "psnr_peak": 1.0,
            "psnr_note": "sparse weights are unnormalized; PSNR(peak=1) is scale-sensitive",
        })
        if sparse_psnr < th["sparse_psnr_min"]:
            sfail.append(f"full-vector psnr {sparse_psnr:.2f} dB < {th['sparse_psnr_min']} dB")
    s["heads"]["sparse"] = verdict(smetrics, "sparse" in cand, sfail)

    # --- colbert -------------------------------------------------------------
    cmetrics: dict = {}
    cfail: list[str] = []
    if "colbert" in cand:
        r = decode(ref["colbert"])
        c = decode(cand["colbert"])
        rows = int(ref["valid_tokens"]) - 1
        cmetrics["rows"] = [list(c.shape), list(r.shape)]
        cmetrics["expected_valid_rows"] = rows
        if c.shape[0] < rows or r.shape[0] < rows or c.shape[1] != r.shape[1]:
            cfail.append(f"shape {list(c.shape)} / {list(r.shape)} cannot supply {rows} rows")
        elif rows > 0:
            rv, cv = r[:rows], c[:rows]
            token_cos = np.array([cosine(a, b) for a, b in zip(rv, cv)])
            mabs = float(np.abs(rv - cv).max())
            # MaxSim(q=ref, p=candidate) vs MaxSim(ref, ref). Both passages are the
            # same text, so a correct candidate reproduces the reference's own score.
            sim_ref_cand = rv @ cv.T
            sim_ref_ref = rv @ rv.T
            maxsim_ref_cand = float(sim_ref_cand.max(axis=1).mean())
            maxsim_ref_ref = float(sim_ref_ref.max(axis=1).mean())
            colbert_psnr = psnr_db(rv, cv)
            cmetrics.update({
                "token_cosine_min": float(token_cos.min()),
                "token_cosine_mean": float(token_cos.mean()),
                "max_abs": mabs,
                "psnr_db": colbert_psnr,
                "maxsim_ref_candidate": maxsim_ref_cand,
                "maxsim_ref_ref": maxsim_ref_ref,
                "maxsim_abs_diff": abs(maxsim_ref_cand - maxsim_ref_ref),
                "row_norm_ref_minmax": [float(np.linalg.norm(rv, axis=1).min()),
                                        float(np.linalg.norm(rv, axis=1).max())],
                "row_norm_candidate_minmax": [float(np.linalg.norm(cv, axis=1).min()),
                                              float(np.linalg.norm(cv, axis=1).max())],
            })
            min_gate = th.get("colbert_cosine_min")
            if min_gate is not None and token_cos.min() < min_gate:
                cfail.append(
                    f"token cosine min {token_cos.min():.8f} < {min_gate}")
            if token_cos.mean() < th["colbert_cosine_mean_min"]:
                cfail.append(
                    f"token cosine mean {token_cos.mean():.8f} < {th['colbert_cosine_mean_min']}")
            if mabs > th["colbert_max_abs_max"]:
                cfail.append(f"max_abs {mabs:.6f} > {th['colbert_max_abs_max']}")
            if "colbert_maxsim_abs_diff_max" in th:
                maxsim_diff = abs(maxsim_ref_cand - maxsim_ref_ref)
                if maxsim_diff > th["colbert_maxsim_abs_diff_max"]:
                    cfail.append(
                        f"maxsim abs diff {maxsim_diff:.6f} > "
                        f"{th['colbert_maxsim_abs_diff_max']}")
            if colbert_psnr < th["colbert_psnr_min"]:
                cfail.append(f"psnr {colbert_psnr:.2f} dB < {th['colbert_psnr_min']} dB")
        cmetrics["finite"] = bool(np.isfinite(c).all())
        if not cmetrics["finite"]:
            cfail.append("candidate colbert contains NaN/Inf")
    s["heads"]["colbert"] = verdict(cmetrics, "colbert" in cand, cfail)

    statuses = [h["status"] for h in s["heads"].values()]
    if "FAIL" in statuses:
        s["status"] = "FAIL"
    elif statuses and all(x == "PASS" for x in statuses):
        s["status"] = "PASS"
    else:
        s["status"] = "UNVERIFIED"
    return s


def summarize(samples: list[dict]) -> dict:
    heads = ["dense", "sparse", "colbert"]
    out = {}
    for h in heads:
        statuses = [s["heads"][h]["status"] for s in samples]
        out[h] = {
            "PASS": statuses.count("PASS"),
            "FAIL": statuses.count("FAIL"),
            "UNVERIFIED": statuses.count("UNVERIFIED"),
        }
    out["overall"] = {
        "PASS": sum(1 for s in samples if s["status"] == "PASS"),
        "FAIL": sum(1 for s in samples if s["status"] == "FAIL"),
        "UNVERIFIED": sum(1 for s in samples if s["status"] == "UNVERIFIED"),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--mode", choices=["same-pad", "cross-pad", "fp16-stats"],
                    default="cross-pad")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-candidate-sha256", default=None,
                    help="Fail unless the candidate file SHA-256 matches this value")
    ap.add_argument("--dense-cosine-min", type=float)
    ap.add_argument("--dense-max-abs", type=float)
    ap.add_argument("--dense-psnr-min", type=float)
    ap.add_argument("--colbert-psnr-min", type=float)
    ap.add_argument("--sparse-psnr-min", type=float)
    args = ap.parse_args()

    candidate_path = Path(args.candidate)
    candidate_sha256 = sha256_file(candidate_path)
    if args.expect_candidate_sha256 and candidate_sha256 != args.expect_candidate_sha256:
        raise SystemExit(
            f"candidate SHA-256 mismatch: {candidate_sha256} != "
            f"{args.expect_candidate_sha256}"
        )
    ref = json.loads(Path(args.ref).read_text())
    cand = json.loads(candidate_path.read_text())
    cand_by_id = {c["id"]: c for c in cand.get("samples", [])}
    th = dict(DEFAULT_THRESHOLDS[args.mode])
    if args.dense_cosine_min is not None:
        th["dense_cosine_min"] = args.dense_cosine_min
    if args.dense_max_abs is not None:
        th["dense_max_abs_max"] = args.dense_max_abs
    if args.dense_psnr_min is not None:
        th["dense_psnr_min"] = args.dense_psnr_min
    if args.colbert_psnr_min is not None:
        th["colbert_psnr_min"] = args.colbert_psnr_min
    if args.sparse_psnr_min is not None:
        th["sparse_psnr_min"] = args.sparse_psnr_min

    samples = []
    for r in ref["samples"]:
        c = cand_by_id.get(r["id"])
        if c is None:
            samples.append({
                "id": r["id"],
                "status": "UNVERIFIED",
                "heads": {h: {"status": "UNVERIFIED", "reason": "sample missing from candidate"}
                          for h in ("dense", "sparse", "colbert")},
            })
            continue
        samples.append(judge_sample(r, c, args.mode, th))

    report = {
        "spec": "Core AI vs HF/FlagEmbedding BGE-M3 parity judge",
        "mode": args.mode,
        "thresholds": th,
        "reference": args.ref,
        "candidate": args.candidate,
        "candidate_sha256": candidate_sha256,
        "candidate_bytes": candidate_path.stat().st_size,
        "candidate_mtime_ns": candidate_path.stat().st_mtime_ns,
        "candidate_meta": {k: v for k, v in cand.items() if k != "samples"},
        "exact_parity": (
            "PASS" if args.mode == "same-pad" and all(s["status"] == "PASS" for s in samples)
            else "UNVERIFIED"
        ),
        "exact_parity_note": (
            "Candidate runs at S=8192; same-pad mode requires a reference generated at "
            "S=8192. Cross-pad mode only supports the declared tolerance corridor."
            if args.mode == "cross-pad" else
            "FP16 statistical acceptance: per-token ColBERT minimum is diagnostic; "
            "dense/sparse keep their thresholds, ColBERT is gated on token-cosine mean "
            "and MaxSim difference (the official FP16 reference itself does not meet a "
            "token-min gate vs FP32)."
            if args.mode == "fp16-stats" else
            "Same-pad mode: candidate padded to the reference sequence length."
        ),
        "samples": samples,
        "summary": summarize(samples),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report["summary"], indent=1))
    for s in samples:
        line = f"{s['id']}: {s['status']}"
        for h in ("dense", "sparse", "colbert"):
            hh = s["heads"][h]
            extra = ""
            if hh["status"] != "UNVERIFIED":
                m = hh.get("metrics", {})
                if h == "dense" and "cosine" in m:
                    extra = (f" cos={m['cosine']:.7f} max_abs={m['max_abs']:.5f}"
                             f" psnr={m['psnr_db']:.1f}dB")
                elif h == "sparse" and "cosine" in m:
                    extra = (f" cos={m['cosine']:.6f} jac={m['jaccard']:.4f}"
                             f" sratio={m.get('score_ratio', float('nan')):.5f}"
                             f" psnr={m['full_psnr_db']:.1f}dB")
                elif h == "colbert" and "token_cosine_min" in m:
                    extra = (f" tokcos_min={m['token_cosine_min']:.7f}"
                             f" psnr={m['psnr_db']:.1f}dB")
            line += f" | {h}:{hh['status']}{extra}"
        print(line)
    print("exact_parity:", report["exact_parity"], "| evidence:", out)
    return 0 if report["summary"]["overall"]["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
