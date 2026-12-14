#!/usr/bin/env python3
"""Combine chunk embeddings and GPU teacher dense vectors into one npz."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", required=True)
    ap.add_argument("--teacher-dir", required=True)
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sample_dir = Path(args.sample_dir)
    teacher_dir = Path(args.teacher_dir)
    chunk = np.load(args.chunks)
    doc_ids = [str(x) for x in chunk["doc_ids"]]
    chunk_emb = chunk["chunk_emb"].astype(np.float32)
    chunk_mask = chunk["chunk_mask"].astype(bool)
    valid_tokens = chunk["valid_tokens"]
    chunk_counts = chunk["chunk_counts"]

    teacher = []
    missing = []
    for doc_id in doc_ids:
        path = teacher_dir / doc_id / f"dense_{doc_id}.f16"
        if not path.is_file():
            missing.append(str(path))
            continue
        vec = np.fromfile(path, dtype=np.float16).astype(np.float32)
        if vec.shape != (1024,):
            raise SystemExit(f"{path}: shape {vec.shape} != (1024,)")
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            raise SystemExit(f"{path}: zero vector")
        teacher.append(vec / norm)
    if missing:
        raise SystemExit(f"missing {len(missing)} teacher files, first: {missing[:3]}")

    teacher = np.stack(teacher, axis=0).astype(np.float32)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        doc_ids=np.array(doc_ids),
        chunk_emb=chunk_emb.astype(np.float16),
        chunk_mask=chunk_mask,
        valid_tokens=valid_tokens,
        chunk_counts=chunk_counts,
        teacher_dense=teacher,
    )
    meta = {
        "spec": "doc-aggregator training arrays",
        "sample_dir": str(sample_dir.resolve()),
        "teacher_dir": str(teacher_dir.resolve()),
        "docs": len(doc_ids),
        "chunks_total": int(chunk_counts.sum()),
        "chunk_count_mean": round(float(chunk_counts.mean()), 3),
        "teacher_dim": int(teacher.shape[1]),
        "teacher_norm_min": float(np.linalg.norm(teacher, axis=1).min()),
        "teacher_norm_max": float(np.linalg.norm(teacher, axis=1).max()),
        "out": str(out),
    }
    (out.parent / "merged_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
