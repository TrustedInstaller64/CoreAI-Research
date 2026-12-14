#!/usr/bin/env python3
"""Merge chunk embeddings with a teacher subset by doc id intersection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    chunk = np.load(args.chunks)
    teacher = np.load(args.teacher)
    chunk_ids = [str(x) for x in chunk["doc_ids"]]
    teacher_ids = [str(x) for x in teacher["doc_ids"]]
    teacher_map = {
        did: vec.astype(np.float32)
        for did, vec in zip(teacher_ids, teacher["teacher_dense"])
    }
    keep = [i for i, did in enumerate(chunk_ids) if did in teacher_map]
    if not keep:
        raise SystemExit("no overlapping doc ids")
    selected = [chunk_ids[i] for i in keep]
    emb = chunk["chunk_emb"][keep].astype(np.float32)
    mask = chunk["chunk_mask"][keep].astype(bool)
    valid = chunk["valid_tokens"][keep]
    counts = chunk["chunk_counts"][keep]
    target = np.stack([teacher_map[did] for did in selected], axis=0)
    norms = np.linalg.norm(target, axis=1, keepdims=True)
    target = target / np.maximum(norms, 1e-12)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        doc_ids=np.array(selected),
        chunk_emb=emb.astype(np.float16),
        chunk_mask=mask,
        valid_tokens=valid,
        chunk_counts=counts,
        teacher_dense=target,
    )
    meta = {
        "chunks": str(Path(args.chunks).resolve()),
        "teacher": str(Path(args.teacher).resolve()),
        "docs": len(selected),
        "chunks_total": int(counts.sum()),
        "chunk_count_mean": round(float(counts.mean()), 3),
        "teacher_dim": int(target.shape[1]),
        "out": str(out),
    }
    (out.parent / "merged_subset_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
