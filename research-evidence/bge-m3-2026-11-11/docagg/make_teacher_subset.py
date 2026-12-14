#!/usr/bin/env python3
"""Select a deterministic subset of a sample for 8192 teacher generation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2)
    args = ap.parse_args()

    sample_dir = Path(args.sample_dir)
    ref = json.loads((sample_dir / "ref.json").read_text())
    docs = [
        json.loads(line)
        for line in (sample_dir / "docs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    if len(ref["samples"]) != len(docs):
        raise SystemExit("ref/docs length mismatch")
    order = list(range(len(docs)))
    random.Random(args.seed).shuffle(order)
    chosen = order[: args.n]
    chosen_set = set(chosen)
    out_ref = {
        "spec": ref.get("spec", ""),
        "source": ref.get("source", ""),
        "subset_of": str(sample_dir.resolve()),
        "seed": args.seed,
        "n": len(chosen),
        "samples": [ref["samples"][i] for i in chosen],
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ref.json").write_text(
        json.dumps(out_ref, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (out_dir / "docs.jsonl").open("w", encoding="utf-8") as handle:
        for i in chosen:
            handle.write(json.dumps(docs[i], ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "out": str(out_dir),
                "docs": len(chosen),
                "source_docs": len(docs),
                "mean_valid": round(
                    sum(ref["samples"][i]["valid_tokens"] for i in chosen)
                    / len(chosen),
                    1,
                ),
                "mean_chunks": round(
                    sum(docs[i]["chunks_512"] for i in chosen) / len(chosen), 2
                ),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
