#!/usr/bin/env python3
"""Full-8192 BGE-M3 teacher vectors on CPU/GPU using HuggingFace.

This is the FP32 Windows-server teacher path. It loads the full BGE-M3 encoder
once, pads each sample to 8192, and saves the normalized dense CLS vector per
document. Per-document .npy checkpoints make long runs resumable.

Example:
  python gen_teacher_hf.py --sample-dir Z:\\...\\teacher500 \
    --model-dir Z:\\...\\models\\bge-m3 --out Z:\\...\\teacher500_fp32 \
    --threads 32 --dtype fp32
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

SEQ = 8192


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    dtype = torch.float32 if args.dtype == "fp32" else torch.float16
    ref = json.loads((Path(args.sample_dir) / "ref.json").read_text())
    samples = ref["samples"]
    if args.limit:
        samples = samples[args.start : args.start + args.limit]
    out = Path(args.out)
    vec_dir = out / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = AutoModel.from_pretrained(args.model_dir, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(
        f"model loaded {time.time()-t0:.2f}s dtype={args.dtype} "
        f"threads={args.threads} docs={len(samples)}",
        flush=True,
    )

    done = 0
    for index, sample in enumerate(samples):
        sid = sample["id"]
        path = vec_dir / f"{sid}.npy"
        if path.is_file():
            continue
        ids = list(sample["input_ids"])
        valid = len(ids)
        if valid > SEQ:
            raise SystemExit(f"{sid}: valid {valid} > {SEQ}")
        pad = SEQ - valid
        input_ids = torch.tensor(
            [ids + [1] * pad], dtype=torch.long
        )
        mask = torch.tensor(
            [[1] * valid + [0] * pad], dtype=torch.long
        )
        t1 = time.time()
        with torch.inference_mode():
            hidden = model(
                input_ids=input_ids, attention_mask=mask
            ).last_hidden_state[:, 0, :]
            vec = hidden[0].float().cpu().numpy()
        vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
        np.save(path, vec)
        done += 1
        print(
            f"[{index+1}/{len(samples)}] {sid} valid={valid} "
            f"forward={time.time()-t1:.2f}s total={time.time()-t0:.1f}s",
            flush=True,
        )

    ids = [s["id"] for s in samples if (vec_dir / f"{s['id']}.npy").is_file()]
    dense = np.stack(
        [np.load(vec_dir / f"{sid}.npy").astype(np.float32) for sid in ids],
        axis=0,
    )
    np.savez_compressed(
        out / "teacher_dense.npz",
        doc_ids=np.array(ids),
        teacher_dense=dense,
    )
    meta = {
        "spec": "HF full-8192 BGE-M3 teacher dense vectors",
        "sample_dir": str(Path(args.sample_dir).resolve()),
        "model_dir": str(Path(args.model_dir).resolve()),
        "dtype": args.dtype,
        "seq": SEQ,
        "threads": args.threads,
        "docs": len(ids),
        "new_docs": done,
        "elapsed_seconds": round(time.time() - t0, 2),
        "out": str(out),
    }
    (out / "manifest.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
