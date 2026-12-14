#!/usr/bin/env python3
"""Build a small doc-aggregator sample: tokenize docs, write bundle ref JSON.

The ref JSON is compatible with parity/run_final_roles_sample.py so the full
8192 GPU teacher can be generated one sample at a time.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from transformers import AutoTokenizer

SEQ = 8192


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--docs",
        default="/Volumes/ExternalCoreLibrary/CoreAI/datasets/bge-m3-doc-agg/processed/documents_100k.jsonl",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--min-tokens", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--candidates", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tokenizer-dir", default="downloads/bge-m3/model")
    ap.add_argument(
        "--exclude-regex",
        default=(
            r"(小行星列表|列表$|年表|消歧义|节目表|"
            r"^\d+月\d+日$|^\d+年$)"
        ),
        help="skip low-coherence list/date pages",
    )
    args = ap.parse_args()

    random.seed(args.seed)
    reservoir = []
    seen = 0
    with open(args.docs, encoding="utf-8") as handle:
        for line in handle:
            doc = json.loads(line)
            seen += 1
            if len(reservoir) < args.candidates:
                reservoir.append(doc)
            else:
                j = random.randrange(seen)
                if j < args.candidates:
                    reservoir[j] = doc

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    samples = []
    meta = []
    skipped_titles = 0
    for doc in reservoir:
        if args.exclude_regex and re.search(args.exclude_regex, doc["title"]):
            skipped_titles += 1
            continue
        ids = tokenizer(
            doc["text"],
            add_special_tokens=True,
            truncation=True,
            max_length=args.max_tokens,
            return_tensors=None,
        )["input_ids"]
        valid = len(ids)
        if valid < args.min_tokens:
            continue
        sample_id = f"wiki_{doc['id']}"
        samples.append(
            {
                "id": sample_id,
                "input_ids": ids,
                "attention_mask": [1] * valid,
                "position_ids": list(range(2, 2 + valid)),
                "shape": [1, valid],
                "valid_tokens": valid,
                "pad_to": SEQ,
            }
        )
        meta.append(
            {
                "id": sample_id,
                "source_id": doc["id"],
                "title": doc["title"],
                "url": doc["url"],
                "chars": doc["chars"],
                "valid_tokens": valid,
                "chunks_512": max(1, (valid - 2 + 511) // 512),
                "license": doc["license"],
            }
        )
        if len(samples) >= args.n:
            break

    if len(samples) < args.n:
        raise SystemExit(
            f"only {len(samples)} docs met min_tokens={args.min_tokens} "
            f"from {len(reservoir)} candidates"
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ref = {
        "spec": "doc-aggregator teacher refs from Chinese Wikipedia",
        "source": str(Path(args.docs).resolve()),
        "seed": args.seed,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "n": len(samples),
        "samples": samples,
    }
    (out / "ref.json").write_text(
        json.dumps(ref, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (out / "docs.jsonl").open("w", encoding="utf-8") as handle:
        for row in meta:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "out": str(out),
                "docs": len(samples),
                "min_valid": min(m["valid_tokens"] for m in meta),
                "max_valid": max(m["valid_tokens"] for m in meta),
                "mean_valid": round(
                    sum(m["valid_tokens"] for m in meta) / len(meta), 1
                ),
                "mean_chunks": round(
                    sum(m["chunks_512"] for m in meta) / len(meta), 2
                ),
                "skipped_titles": skipped_titles,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
