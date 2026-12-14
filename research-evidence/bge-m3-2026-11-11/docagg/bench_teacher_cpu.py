#!/usr/bin/env python3
"""Benchmark one BGE-M3 encoder forward on CPU (teacher-generation cost)."""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModel


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    dtype = torch.float32 if args.dtype == "fp32" else torch.float16
    t0 = time.time()
    model = AutoModel.from_pretrained(args.model_dir, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    t_load = time.time() - t0
    ids = torch.randint(0, 250000, (1, args.seq), dtype=torch.long)
    mask = torch.ones_like(ids)
    t1 = time.time()
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
    elapsed = time.time() - t1
    print(
        {
            "seq": args.seq,
            "threads": args.threads,
            "dtype": args.dtype,
            "load_seconds": round(t_load, 2),
            "forward_seconds": round(elapsed, 2),
            "cls_shape": list(out.shape),
        },
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
