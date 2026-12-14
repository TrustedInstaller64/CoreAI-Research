#!/usr/bin/env python3
"""Merge per-NUMA-worker teacher dense shards into one npz.

Each shard is the `teacher_dense_N<node>.npz` written by
gen_teacher_hf_docs.py with a distinct --final-tag. The merged file has the
same doc_ids/teacher_dense contract consumed by merge_docagg_subset.py.

Duplicate doc ids are allowed only when their vectors are identical; a
mismatch is treated as a bug. The expected count, when provided, must match.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

DIM = 1024


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected", type=int, default=0)
    ap.add_argument("--manifest", default="")
    args = ap.parse_args()

    doc_ids: list[str] = []
    vectors: list[np.ndarray] = []
    seen: dict[str, np.ndarray] = {}
    duplicates = 0
    shards = []

    for path_str in args.inputs:
        path = Path(path_str)
        with np.load(path, allow_pickle=False) as data:
            if "doc_ids" not in data or "teacher_dense" not in data:
                raise SystemExit(f"{path}: missing doc_ids/teacher_dense")
            ids = [str(x) for x in data["doc_ids"]]
            arr = data["teacher_dense"].astype(np.float32)
        if arr.ndim != 2 or arr.shape[1] != DIM:
            raise SystemExit(f"{path}: teacher_dense shape {arr.shape} != (N, {DIM})")
        if len(ids) != arr.shape[0]:
            raise SystemExit(f"{path}: {len(ids)} ids vs {arr.shape[0]} vectors")
        if not np.isfinite(arr).all():
            raise SystemExit(f"{path}: non-finite teacher values")
        shards.append({"path": str(path.resolve()), "docs": len(ids)})

        for doc_id, vec in zip(ids, arr):
            old = seen.get(doc_id)
            if old is not None:
                if not np.allclose(old, vec, atol=1e-6, rtol=0.0):
                    raise SystemExit(f"duplicate doc id with different vector: {doc_id}")
                duplicates += 1
                continue
            seen[doc_id] = vec
            doc_ids.append(doc_id)
            vectors.append(vec)

    if not vectors:
        raise SystemExit("no vectors found")
    if args.expected and len(doc_ids) != args.expected:
        raise SystemExit(
            f"expected {args.expected} docs, got {len(doc_ids)} "
            f"(missing {args.expected - len(doc_ids)})"
        )

    dense = np.stack(vectors, axis=0).astype(np.float32)
    norms = np.linalg.norm(dense, axis=1)
    if not np.isfinite(norms).all() or float(norms.min()) <= 0.0:
        raise SystemExit("invalid teacher norms")
    norm_min = float(norms.min())
    norm_max = float(norms.max())
    if norm_min < 0.999 or norm_max > 1.001:
        print(
            f"warning: teacher norms outside [0.999, 1.001]: "
            f"{norm_min:.6f}..{norm_max:.6f}",
            flush=True,
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        doc_ids=np.array(doc_ids),
        teacher_dense=dense,
    )

    manifest_path = (
        Path(args.manifest)
        if args.manifest
        else out.parent / "teacher_dense_all_manifest.json"
    )
    meta = {
        "spec": "merged full-8192 BGE-M3 teacher dense vectors",
        "inputs": shards,
        "docs": len(doc_ids),
        "expected": args.expected,
        "duplicates_skipped": duplicates,
        "dim": DIM,
        "norm_min": norm_min,
        "norm_max": norm_max,
        "out": str(out.resolve()),
    }
    manifest_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
