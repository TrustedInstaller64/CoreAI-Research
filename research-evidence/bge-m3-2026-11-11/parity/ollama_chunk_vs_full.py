#!/usr/bin/env python3
"""Dense-only chunking vs full-context check through Ollama bge-m3 (F16, 8192).

This is a proxy experiment, not the Core AI ANE/GPU bundle:
  * Ollama serves bge-m3 F16 on Metal/GPU with its own runtime.
  * Only the dense 1024-d embedding is exposed; sparse and ColBERT are absent.
  * Full text is the exact 8192-token sample from ref_exact8192.json, decoded
    from its input_ids with the BGE tokenizer.
  * Each chunk is sliced from the decoded full text using tokenizer offsets,
    so chunk boundaries follow the original token sequence rather than an
    arbitrary character split.

Outputs cosine similarities between the full-context embedding and the
normalized mean of chunk embeddings for several chunk sizes, plus per-chunk
cosines and comparisons against the HF-fp16 reference dense vector.
"""

from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

DEFAULT_REF = (
    Path(__file__).resolve().parent
    / "results/exact8192_gate/ref_exact8192.json"
)
DEFAULT_OUT = (
    Path(__file__).resolve().parent
    / "results/ollama_chunk_vs_full/result.json"
)


def embed(api: str, model: str, text: str, num_ctx: int, timeout: int = 900):
    payload = json.dumps(
        {
            "model": model,
            "input": text,
            "truncate": False,
            "options": {"num_ctx": num_ctx},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        api, data=payload, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.load(response)
    emb = np.asarray(data["embeddings"][0], dtype=np.float64)
    return emb, int(data.get("prompt_eval_count", -1))


def unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError("zero embedding")
    return vec / norm


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(unit(a), unit(b)))


def decode_ref_dense(sample: dict) -> np.ndarray:
    dense = sample["dense"]
    dtype = np.float16 if dense.get("dtype") == "float16" else np.float32
    raw = base64.b64decode(dense["data_b64"])
    vec = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    return vec.reshape(dense["shape"])


def chunk_texts(tokenizer, text: str, content_ids: list[int], size: int):
    """Slice text by token offsets of the original token sequence."""
    enc = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=True,
    )
    offsets = enc["offset_mapping"]
    if len(offsets) != len(content_ids) + 2:
        raise SystemExit(
            f"offset count {len(offsets)} != content {len(content_ids)} + 2"
        )
    chunks = []
    for start in range(0, len(content_ids), size):
        end = min(start + size, len(content_ids))
        char_start = offsets[1 + start][0]
        char_end = offsets[end][1]
        chunks.append(
            {
                "token_start": start,
                "token_end": end,
                "tokens": end - start,
                "chars": char_end - char_start,
                "text": text[char_start:char_end],
            }
        )
    return chunks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:11434/api/embed")
    ap.add_argument("--model", default="bge-m3")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--ref", default=str(DEFAULT_REF))
    ap.add_argument(
        "--tokenizer-dir",
        default="downloads/bge-m3/model",
    )
    ap.add_argument("--levels", default="4096,2048,1024,512")
    ap.add_argument(
        "--full-tokens",
        type=int,
        default=0,
        help="truncate the full context to this many content tokens (0 = all)",
    )
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    ref = json.loads(Path(args.ref).read_text())
    sample = ref["samples"][0]
    ids = sample["input_ids"]
    if ids[0] != 0 or ids[-1] != 2:
        raise SystemExit(f"unexpected boundary ids {ids[0]} .. {ids[-1]}")
    content_ids = ids[1:-1]

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    full_text = tokenizer.decode(
        content_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    if args.full_tokens:
        if args.full_tokens > len(content_ids):
            raise SystemExit(
                f"--full-tokens {args.full_tokens} > {len(content_ids)}"
            )
        offsets = tokenizer(
            full_text,
            add_special_tokens=True,
            truncation=False,
            return_offsets_mapping=True,
        )["offset_mapping"]
        content_ids = content_ids[: args.full_tokens]
        full_text = full_text[: offsets[args.full_tokens][1]]
    expected_tokens = len(content_ids) + 2
    reencoded = tokenizer(full_text, add_special_tokens=True, truncation=False)
    if len(reencoded["input_ids"]) != expected_tokens:
        raise SystemExit(
            f"full-text roundtrip {len(reencoded['input_ids'])} "
            f"!= {expected_tokens}"
        )

    use_hf = not args.full_tokens
    hf_dense = decode_ref_dense(sample) if use_hf else None
    t0 = time.time()
    full_emb, full_count = embed(
        args.api, args.model, full_text, args.num_ctx
    )
    full_norm = unit(full_emb)
    print(
        f"full: prompt_eval_count={full_count} dim={full_emb.size} "
        f"norm={np.linalg.norm(full_emb):.6f} elapsed={time.time()-t0:.1f}s",
        flush=True,
    )
    if full_count != expected_tokens:
        print(
            f"WARNING: Ollama counted {full_count} tokens, expected "
            f"{expected_tokens}; full-context comparison may be truncated",
            flush=True,
        )

    result = {
        "spec": "Ollama bge-m3 F16 dense-only: full 8192 context vs chunk-mean",
        "proxy_caveat": (
            "Ollama runtime (Metal/GPU) is not the Core AI ANE bundle; only dense "
            "embeddings are exposed, so sparse/ColBERT are not measured."
        ),
        "model": args.model,
        "num_ctx": args.num_ctx,
        "reference": str(Path(args.ref).resolve()),
        "full": {
            "context_content_tokens": len(content_ids),
            "prompt_eval_count": full_count,
            "expected_tokens": expected_tokens,
            "dim": int(full_emb.size),
            "l2_norm": float(np.linalg.norm(full_emb)),
            "cosine_vs_hf_fp16_dense": (
                cosine(full_emb, hf_dense) if use_hf else None
            ),
            "elapsed_seconds": round(time.time() - t0, 3),
        },
        "levels": [],
        "elapsed_seconds": 0.0,
    }

    for level in [int(x) for x in args.levels.split(",") if x]:
        chunks = chunk_texts(tokenizer, full_text, content_ids, level)
        chunk_embs = []
        counts = []
        for index, chunk in enumerate(chunks):
            emb, count = embed(
                args.api, args.model, chunk["text"], args.num_ctx
            )
            chunk_embs.append(emb)
            counts.append(count)
            if index == 0 or index == len(chunks) - 1:
                print(
                    f"  chunk_size={level} [{index+1}/{len(chunks)}] "
                    f"count={count} dim={emb.size}",
                    flush=True,
                )
        mat = np.stack([unit(v) for v in chunk_embs], axis=0)
        mean = unit(mat.mean(axis=0))
        per_chunk = mat @ full_norm
        result["levels"].append(
            {
                "chunk_size": level,
                "chunk_count": len(chunks),
                "chunk_token_counts": counts,
                "chunk_chars": [c["chars"] for c in chunks],
                "cosine_full_vs_chunk_mean": float(np.dot(full_norm, mean)),
                "cosine_full_vs_each_chunk": {
                    "min": float(per_chunk.min()),
                    "max": float(per_chunk.max()),
                    "mean": float(per_chunk.mean()),
                    "std": float(per_chunk.std()),
                },
                "cosine_chunk_mean_vs_hf_fp16_dense": (
                    cosine(mean, hf_dense) if use_hf else None
                ),
                "cosine_full_vs_hf_fp16_dense": (
                    cosine(full_emb, hf_dense) if use_hf else None
                ),
            }
        )
        print(
            f"chunk_size={level}: n={len(chunks)} "
            f"full_vs_mean={result['levels'][-1]['cosine_full_vs_chunk_mean']:.9f} "
            f"per_chunk=[{per_chunk.min():.6f},{per_chunk.max():.6f}]",
            flush=True,
        )

    result["elapsed_seconds"] = round(time.time() - t0, 3)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"wrote {out} ({out.stat().st_size} B)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
