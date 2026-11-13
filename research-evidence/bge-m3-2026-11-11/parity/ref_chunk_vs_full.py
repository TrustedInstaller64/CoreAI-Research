#!/usr/bin/env python3
"""Isolate chunking error: HF-fp16 full 8192 vs 16x512 chunk mean.

Uses the same BgeM3RefModel / blocked_layer implementation that produced
ref_exact8192.json (CPU, fp16, HF-identical). The full dense vector is read
from that reference; only the 16 chunk forwards are computed here. This keeps
the comparison free of ANE/GPU runtime differences.

The chunk embedding is the L2-normalized mean of per-chunk normalized dense
vectors. Per-chunk cosines against the full vector are also reported.

Usage:
  deployment/qwen-0.6b/venv/bin/python parity/ref_chunk_vs_full.py \
    --model-dir downloads/bge-m3/model \
    --out parity/results/chunk_vs_full/ref16x512_vs_full8192.json
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
REF_IMPL = EVIDENCE / "ref-impl"
HF_CONFIG = EVIDENCE / "hf-config"
sys.path.insert(0, str(REF_IMPL))
sys.path.insert(0, str(HERE))

from bge_m3_ref import (  # noqa: E402
    BgeM3RefModel,
    RefConfig,
    build_additive_attention_mask,
    create_position_ids_from_input_ids,
    dense_vector,
    functional_embeddings,
)
from ref_padded_blocked import blocked_layer, maxrss_mb  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

DEFAULT_REF = (
    HERE / "results/exact8192_gate/ref_exact8192.json"
)


def unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        raise ValueError("zero vector")
    return vec / norm


def decode_dense(sample: dict) -> np.ndarray:
    dense = sample["dense"]
    dtype = np.float16 if dense.get("dtype") == "float16" else np.float32
    vec = np.frombuffer(
        base64.b64decode(dense["data_b64"]), dtype=dtype
    ).astype(np.float64)
    return vec.reshape(dense["shape"])


def run_chunk(model, cfg, ids_list, positions, dtype, block):
    ids = torch.tensor([ids_list], dtype=torch.long)
    mask = torch.ones_like(ids)
    pos = torch.tensor([positions], dtype=torch.long)
    with torch.inference_mode():
        hidden, _ = functional_embeddings(model.embeddings, ids, None, pos)
        additive = build_additive_attention_mask(mask, hidden.dtype)
        for layer in model.encoder.layer:
            hidden = blocked_layer(
                layer, hidden, cfg.num_attention_heads, additive, block
            )
        dense = dense_vector(hidden, normalize=True)
    return dense[0].float().numpy().astype(np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="downloads/bge-m3/model")
    ap.add_argument("--ref", default=str(DEFAULT_REF))
    ap.add_argument("--chunk-tokens", type=int, default=512)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--acknowledge-heavy", action="store_true")
    args = ap.parse_args()
    if not args.acknowledge_heavy:
        print("refusing without --acknowledge-heavy (~5-10 min CPU)", file=sys.stderr)
        return 2

    ref = json.loads(Path(args.ref).read_text())
    sample = ref["samples"][0]
    ids_list = sample["input_ids"]
    if ids_list[0] != 0 or ids_list[-1] != 2:
        raise SystemExit("unexpected boundary ids")
    content = ids_list[1:-1]
    full_dense = unit(decode_dense(sample))

    tokenizer = AutoTokenizer.from_pretrained(str(HF_CONFIG), use_fast=True)
    text = tokenizer.decode(
        content, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    enc = tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=True,
    )
    if len(enc["input_ids"]) != len(ids_list):
        raise SystemExit("tokenizer roundtrip mismatch")
    offsets = enc["offset_mapping"]

    chunks = []
    for start in range(0, len(content), args.chunk_tokens):
        end = min(start + args.chunk_tokens, len(content))
        chunk_ids = [0] + content[start:end] + [2]
        positions = create_position_ids_from_input_ids(
            torch.tensor([chunk_ids], dtype=torch.long)
        )[0].tolist()
        char_start = offsets[1 + start][0]
        char_end = offsets[end][1]
        chunks.append(
            {
                "index": len(chunks),
                "token_start": start,
                "token_end": end,
                "tokens": end - start,
                "chars": char_end - char_start,
                "ids": chunk_ids,
                "positions": positions,
                "text": text[char_start:char_end],
            }
        )

    model_dir = Path(args.model_dir).expanduser().resolve()
    cfg = RefConfig.from_json(model_dir / "config.json")
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model = BgeM3RefModel(cfg).to(dtype)
    state = torch.load(
        model_dir / "pytorch_model.bin",
        map_location="cpu",
        mmap=True,
        weights_only=True,
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: {missing[:5]} / {unexpected[:5]}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    t0 = time.time()
    chunk_vecs = []
    for chunk in chunks:
        vec = run_chunk(
            model,
            cfg,
            chunk["ids"],
            chunk["positions"],
            dtype,
            args.block,
        )
        chunk_vecs.append(unit(vec))
        print(
            f"chunk {chunk['index']+1}/{len(chunks)} tokens={chunk['tokens']} "
            f"elapsed={time.time()-t0:.1f}s maxrss={maxrss_mb():.0f}MB",
            flush=True,
        )
    mat = np.stack(chunk_vecs, axis=0)
    mean = unit(mat.mean(axis=0))
    per_chunk = mat @ full_dense

    result = {
        "spec": (
            "HF-fp16 CPU reference: full 8192 dense vs "
            f"{len(chunks)}x{args.chunk_tokens} chunk mean"
        ),
        "generated_by": "ref_chunk_vs_full.py",
        "reference": str(Path(args.ref).resolve()),
        "model_dir": str(model_dir),
        "dtype": args.dtype,
        "tokens": {
            "full": len(ids_list),
            "content": len(content),
            "chunk_tokens": args.chunk_tokens,
            "chunk_count": len(chunks),
            "chunk_token_counts": [c["tokens"] for c in chunks],
        },
        "cosine_full_vs_chunk_mean": float(np.dot(full_dense, mean)),
        "cosine_full_vs_each_chunk": {
            "min": float(per_chunk.min()),
            "max": float(per_chunk.max()),
            "mean": float(per_chunk.mean()),
            "std": float(per_chunk.std()),
        },
        "chunk_mean_norm_before_normalize": float(
            np.linalg.norm(mat.mean(axis=0))
        ),
        "elapsed_seconds": round(time.time() - t0, 2),
        "maxrss_mb": maxrss_mb(),
        "caveat": (
            "Chunk mean is one aggregation choice; KB retrieval normally keeps "
            "chunk vectors separately and does not require a full-doc vector."
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
