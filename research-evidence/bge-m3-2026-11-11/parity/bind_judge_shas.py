#!/usr/bin/env python3
"""Bind a judge report to its candidate file by SHA-256 (Gate C P0).

Writes a sidecar because a judge JSON cannot contain its own final hash without
changing it. The judge report itself embeds candidate_sha256 (judge.py), and this
binder independently re-hashes candidate + judge, verifies the embedded value,
and records sizes/mtimes so a later candidate change cannot be mistaken for the
judged artifact.

Exit 0 only when:
  - candidate SHA equals --expect-candidate-sha256 (if supplied);
  - judge's embedded candidate_sha256 equals the recomputed candidate SHA;
  - judge mode/summary are present.
No model loading; hashing only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect-candidate-sha256", default=None)
    args = ap.parse_args()

    candidate = Path(args.candidate)
    judge = Path(args.judge)
    cand_sha = sha256_file(candidate)
    judge_sha = sha256_file(judge)
    report = json.loads(judge.read_text())

    if args.expect_candidate_sha256 and cand_sha != args.expect_candidate_sha256:
        raise SystemExit(
            f"candidate SHA-256 mismatch: {cand_sha} != {args.expect_candidate_sha256}")
    embedded = report.get("candidate_sha256")
    if embedded != cand_sha:
        raise SystemExit(
            f"judge embedded candidate_sha256={embedded} != recomputed {cand_sha}")
    if "mode" not in report or "summary" not in report:
        raise SystemExit("judge report lacks mode/summary")

    binding = {
        "spec": "Gate C candidate/judge SHA-256 binding",
        "candidate": {
            "path": str(candidate),
            "sha256": cand_sha,
            "bytes": candidate.stat().st_size,
            "mtime_ns": candidate.stat().st_mtime_ns,
        },
        "judge": {
            "path": str(judge),
            "sha256": judge_sha,
            "bytes": judge.stat().st_size,
            "mtime_ns": judge.stat().st_mtime_ns,
            "mode": report.get("mode"),
            "exact_parity": report.get("exact_parity"),
            "summary": report.get("summary"),
        },
        "checks": {
            "expected_candidate_sha256": args.expect_candidate_sha256,
            "candidate_matches_expected": (
                None if not args.expect_candidate_sha256
                else cand_sha == args.expect_candidate_sha256
            ),
            "judge_embedded_candidate_sha256_matches": embedded == cand_sha,
        },
        "note": "judge_sha256 is computed after the judge file is written; the judge "
                "itself embeds candidate_sha256. Re-run the binder after any judge "
                "regeneration.",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(binding, indent=1, ensure_ascii=False))
    print(json.dumps({
        "candidate_sha256": cand_sha,
        "judge_sha256": judge_sha,
        "mode": report.get("mode"),
        "summary": report.get("summary"),
        "binding": str(out),
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
