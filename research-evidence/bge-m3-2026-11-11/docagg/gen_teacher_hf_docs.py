#!/usr/bin/env python3
"""Full-8192 BGE-M3 FP32 teacher vectors from a JSONL document stream.

Unlike gen_teacher_hf.py (which reads a pre-tokenized ref.json), this reads
documents_*.jsonl directly, tokenizes each document on the fly, pads to 8192,
and writes one normalized dense CLS vector per document. Per-document .npy
checkpoints make a multi-day run resumable.

Optional night pause: --night-start 23 --night-end 8 stops doing forwards
during those local-clock hours (the process sleeps; CPU drops to idle).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

SEQ = 8192


def night_pause(start_hour: int, end_hour: int) -> None:
    if start_hour == end_hour:
        return
    while True:
        hour = dt.datetime.now().hour
        sleeping = hour >= start_hour or hour < end_hour
        if not sleeping:
            return
        time.sleep(300)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--night-start", type=int, default=23)
    ap.add_argument("--night-end", type=int, default=8)
    ap.add_argument(
        "--final-tag",
        default="",
        help="suffix for teacher_dense/manifest files (worker A/B use distinct tags)",
    )
    ap.add_argument(
        "--pid-file",
        default="",
        help="optional path; write this process id so a launcher can verify/stop it",
    )
    args = ap.parse_args()

    if args.pid_file:
        pid_path = Path(args.pid_file)
        pid_path.parent.mkdir(parents=True, exist_ok=True)
        pid_path.write_text(str(os.getpid()), encoding="ascii")

    torch.set_num_threads(args.threads)
    dtype = torch.float32 if args.dtype == "fp32" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, use_fast=True)
    model = AutoModel.from_pretrained(args.model_dir, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    out = Path(args.out)
    vec_dir = out / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    seen = 0
    done = 0
    with open(args.docs, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle):
            if line_no < args.start:
                continue
            if args.limit and seen >= args.limit:
                break
            seen += 1
            doc = json.loads(line)
            sid = str(doc["id"])
            path = vec_dir / f"{sid}.npy"
            if path.is_file():
                try:
                    old = np.load(path)
                    if old.shape == (1024,) and np.isfinite(old).all():
                        continue
                except Exception:
                    pass
                path.unlink(missing_ok=True)
            night_pause(args.night_start, args.night_end)
            ids = tokenizer(
                doc["text"],
                add_special_tokens=True,
                truncation=True,
                max_length=SEQ,
                return_tensors=None,
            )["input_ids"]
            valid = len(ids)
            pad = SEQ - valid
            input_ids = torch.tensor([ids + [1] * pad], dtype=torch.long)
            mask = torch.tensor([[1] * valid + [0] * pad], dtype=torch.long)
            t1 = time.time()
            with torch.inference_mode():
                hidden = model(
                    input_ids=input_ids, attention_mask=mask
                ).last_hidden_state[:, 0, :]
                vec = hidden[0].float().cpu().numpy()
            vec /= max(float(np.linalg.norm(vec)), 1e-12)
            np.save(path, vec)
            done += 1
            if done == 1 or done % 100 == 0:
                print(
                    f"[{seen}/{args.limit or 'all'}] id={sid} valid={valid} "
                    f"forward={time.time()-t1:.2f}s total={time.time()-t0:.1f}s",
                    flush=True,
                )

    ids = []
    end_line = args.start + args.limit if args.limit else None
    for line_no, line in enumerate(open(args.docs, encoding="utf-8")):
        if line_no < args.start:
            continue
        if end_line is not None and line_no >= end_line:
            break
        doc = json.loads(line)
        if (vec_dir / f"{str(doc['id'])}.npy").is_file():
            ids.append(str(doc["id"]))
    if not ids:
        raise SystemExit("no vectors found for this shard")
    dense = np.stack(
        [np.load(vec_dir / f"{sid}.npy").astype(np.float32) for sid in ids],
        axis=0,
    )
    np.savez_compressed(
        out / f"teacher_dense{args.final_tag}.npz",
        doc_ids=np.array(ids),
        teacher_dense=dense,
    )
    meta = {
        "spec": "HF full-8192 BGE-M3 teacher dense vectors from docs JSONL",
        "docs": str(Path(args.docs).resolve()),
        "model_dir": str(Path(args.model_dir).resolve()),
        "dtype": args.dtype,
        "seq": SEQ,
        "threads": args.threads,
        "vectors": len(ids),
        "new_vectors": done,
        "elapsed_seconds": round(time.time() - t0, 2),
        "night_pause": [args.night_start, args.night_end],
        "out": str(out),
    }
    (out / f"manifest{args.final_tag}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
