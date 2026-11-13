#!/usr/bin/env python3
"""OPTIONAL HEAVY: generate an HF reference at S=8192 for same-padding parity.

The shipped `bge_m3_reference_fp16.json` samples are padded to 2..512 tokens.
The compiled Core AI graph always runs at S=8192, so comparing it to those
samples is a cross-padding comparison. This script produces a reference whose
attention padding matches the graph, enabling `judge.py --mode same-pad`
(cosine >= 0.9999, max_abs <= 0.01).

Cost warning (16 GiB Mac): HF eager attention materializes
(1,16,8192,8192) fp16 = 2.15 GB per layer on CPU, plus 1.14 GB weights and
activations; expected peak 4-8 GB and tens of minutes per sample. Run only in a
bare Terminal, alone, with swap headroom, and only with explicit user approval.
Refuses to run without --acknowledge-heavy.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/generate_ref_8192.py \
    --model-dir downloads/bge-m3/model \
    --ids en_short --acknowledge-heavy \
    --out research-evidence/bge-m3-2026-11-11/parity/results/bge_m3_reference_fp16_pad8192.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parent
REF_IMPL = EVIDENCE / "ref-impl"
HF_CONFIG = EVIDENCE / "hf-config"
sys.path.insert(0, str(REF_IMPL))

from bge_m3_ref import (  # noqa: E402
    colbert_vectors,
    create_position_ids_from_input_ids,
    dense_vector,
    sparse_token_weights,
)
from parity_harness import (  # noqa: E402
    b64_tensor,
    load_heads,
    load_model,
    sha256_file,
    weight_parity_points,
)
from transformers import AutoTokenizer  # noqa: E402

PAD_TO = 8192


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--source-ref",
                    default=str(EVIDENCE / "ref-impl/results/bge_m3_reference_fp16.json"))
    ap.add_argument("--ids", default="en_short",
                    help="comma-separated sample ids from the source reference")
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--acknowledge-heavy", action="store_true")
    args = ap.parse_args()

    if not args.acknowledge_heavy:
        print(
            "refusing to run without --acknowledge-heavy.\n"
            "This loads a 1.14 GB fp16 model and materializes eager attention at S=8192\n"
            "(~2.15 GB scores per layer); expected peak 4-8 GB, tens of minutes per sample.\n"
            "Run in a bare Terminal, alone, with user approval.",
            file=sys.stderr,
        )
        return 2

    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    source = json.loads(Path(args.source_ref).read_text())
    wanted = [x.strip() for x in args.ids.split(",") if x.strip()]
    src_by_id = {s["id"]: s for s in source["samples"]}
    missing = [x for x in wanted if x not in src_by_id]
    if missing:
        raise SystemExit(f"unknown sample ids: {missing}")

    tokenizer = AutoTokenizer.from_pretrained(str(HF_CONFIG), use_fast=True)
    model_dir = Path(args.model_dir).expanduser().resolve()
    model, meta = load_model(model_dir, dtype)
    colbert_linear, sparse_linear = load_heads(dtype)

    samples = []
    for sid in wanted:
        src = src_by_id[sid]
        text = src["text"]
        valid = int(src["valid_tokens"])
        enc = tokenizer(text, return_tensors=None, add_special_tokens=True)
        raw = list(enc["input_ids"])
        if len(raw) > valid:
            enc = tokenizer(
                text, return_tensors=None, add_special_tokens=True,
                truncation=True, max_length=valid, padding="max_length",
            )
            ids_list = list(enc["input_ids"])
        else:
            ids_list = raw
        mask_list = [1] * len(ids_list) + [0] * (PAD_TO - len(ids_list))
        ids_list = ids_list + [1] * (PAD_TO - len(ids_list))
        if len(ids_list) != PAD_TO or len(mask_list) != PAD_TO:
            raise SystemExit(f"{sid}: padding to {PAD_TO} failed")
        ids = torch.tensor([ids_list])
        mask = torch.tensor([mask_list])
        t0 = time.time()
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask)
            hidden = out.last_hidden_state
            dense = dense_vector(hidden, normalize=True)
            colbert = colbert_vectors(hidden, mask, colbert_linear, normalize=True)
            sparse = sparse_token_weights(hidden, sparse_linear, ids)
        elapsed = time.time() - t0
        rows = valid - 1
        samples.append({
            "id": sid,
            "text": text,
            "input_ids": ids_list,
            "attention_mask": mask_list,
            "position_ids": create_position_ids_from_input_ids(ids)[0].tolist(),
            "shape": [1, PAD_TO],
            "valid_tokens": valid,
            "dense": b64_tensor(dense[0]),
            "sparse": sparse[0],
            "colbert": b64_tensor(colbert[0, :rows]),
            "n_colbert_tokens": rows,
            "pad_to": PAD_TO,
        })
        print(f"{sid}: S={PAD_TO} valid={valid} forward={elapsed:.1f}s")

    ref = {
        "spec": "BGE-M3 reference at S=8192 for same-padding Core AI parity",
        "generated_by": "generate_ref_8192.py",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": "cpu",
        "dtype": args.dtype,
        "normalize": True,
        "padding": f"padded to S={PAD_TO} with id=1 / mask=0 / position=1",
        "heavy_run": True,
        "model": meta,
        "weight_parity_points": weight_parity_points(model),
        "heads": {
            "colbert_linear_sha256": sha256_file(HF_CONFIG / "colbert_linear.pt"),
            "sparse_linear_sha256": sha256_file(HF_CONFIG / "sparse_linear.pt"),
        },
        "source_reference": args.source_ref,
        "samples": samples,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
