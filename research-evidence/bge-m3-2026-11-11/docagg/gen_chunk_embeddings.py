#!/usr/bin/env python3
"""Generate BGE-M3 CLS chunk embeddings for doc-aggregator training.

Each doc is split into up to 16 independent 512-token chunks (BOS/EOS added
per chunk). Per-document .npy checkpoints are written first, so a long run can
resume after interruption without recomputing finished documents. The final
output is [N, 16, 1024] with a boolean mask.

Uses PyTorch fp32 on MPS by default; fp32 CPU/MPS CLS were verified identical
and match the HF reference much better than Ollama's embedding endpoint.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

MAX_CHUNKS = 16
CHUNK = 512


def make_chunks(ids: list[int]) -> list[list[int]]:
    content = ids[1:-1]
    chunks = []
    for start in range(0, len(content), CHUNK):
        if len(chunks) >= MAX_CHUNKS:
            break
        chunks.append([0] + content[start : start + CHUNK] + [2])
    return chunks[:MAX_CHUNKS]


def encode_chunks(model, chunks, device, batch_size) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            maxlen = max(len(c) for c in batch)
            input_ids = torch.tensor(
                [c + [1] * (maxlen - len(c)) for c in batch],
                dtype=torch.long,
                device=device,
            )
            mask = torch.tensor(
                [[1] * len(c) + [0] * (maxlen - len(c)) for c in batch],
                dtype=torch.long,
                device=device,
            )
            hidden = model(
                input_ids=input_ids, attention_mask=mask
            ).last_hidden_state[:, 0, :]
            out.extend(list(hidden.float().cpu().numpy()))
    emb = np.stack(out, axis=0)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    return emb / np.maximum(norms, 1e-12)


def load_checkpoint(path: Path, expected: int):
    if not path.is_file():
        return None
    try:
        arr = np.load(path)
    except Exception:
        return None
    if arr.shape != (expected, 1024):
        return None
    return arr.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer-dir", default="downloads/bge-m3/model")
    ap.add_argument("--model-dir", default="downloads/bge-m3/model")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument(
        "--checkpoint-dir",
        default="",
        help="per-doc .npy directory (default: <out parent>/chunk_vectors)",
    )
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    sample_dir = Path(args.sample_dir)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = (
        Path(args.checkpoint_dir)
        if args.checkpoint_dir
        else out.parent / "chunk_vectors"
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ref = json.loads((sample_dir / "ref.json").read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[args.dtype]
    device = args.device
    if device == "mps" and not torch.backends.mps.is_available():
        device = "cpu"
    from transformers import AutoModel

    model = AutoModel.from_pretrained(args.model_dir, dtype=dtype).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    doc_ids = []
    valid_tokens = []
    chunk_counts = []
    paths = []
    resumed = 0
    t0 = time.time()
    for si, sample in enumerate(ref["samples"]):
        sid = sample["id"]
        ids = sample["input_ids"]
        chunks = make_chunks(ids)
        path = ckpt_dir / f"{sid}.npy"
        emb = load_checkpoint(path, len(chunks))
        if emb is not None:
            resumed += 1
        else:
            emb = encode_chunks(model, chunks, device, args.batch_size)
            np.save(path, emb.astype(np.float16))
        doc_ids.append(sid)
        valid_tokens.append(sample["valid_tokens"])
        chunk_counts.append(len(chunks))
        paths.append(path)
        print(
            f"[{si+1}/{len(ref['samples'])}] {sid} "
            f"tokens={sample['valid_tokens']} chunks={len(chunks)} "
            f"resumed={resumed} elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    emb = np.zeros((len(doc_ids), MAX_CHUNKS, 1024), dtype=np.float32)
    mask = np.zeros((len(doc_ids), MAX_CHUNKS), dtype=bool)
    for i, (path, count) in enumerate(zip(paths, chunk_counts)):
        current = load_checkpoint(path, count)
        if current is None:
            raise SystemExit(f"checkpoint missing/corrupt: {path}")
        emb[i, :count] = current
        mask[i, :count] = True
        norms = np.linalg.norm(emb[i, :count], axis=1, keepdims=True)
        emb[i, :count] /= np.maximum(norms, 1e-12)

    np.savez_compressed(
        out,
        doc_ids=np.array(doc_ids),
        chunk_emb=emb.astype(np.float16),
        chunk_mask=mask,
        valid_tokens=np.array(valid_tokens, dtype=np.int32),
        chunk_counts=np.array(chunk_counts, dtype=np.int32),
    )
    meta = {
        "spec": "BGE-M3 chunk CLS embeddings for doc aggregator",
        "sample_dir": str(sample_dir.resolve()),
        "model_dir": str(Path(args.model_dir).resolve()),
        "device": device,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "max_chunks": MAX_CHUNKS,
        "chunk_tokens": CHUNK,
        "docs": len(doc_ids),
        "chunks_total": int(sum(chunk_counts)),
        "chunk_count_mean": round(sum(chunk_counts) / len(chunk_counts), 3),
        "resumed_docs": resumed,
        "checkpoint_dir": str(ckpt_dir.resolve()),
        "elapsed_seconds": round(time.time() - t0, 2),
        "out": str(out),
    }
    (out.parent / "chunk_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
