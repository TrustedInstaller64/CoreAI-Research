#!/usr/bin/env python3
"""HF-identical reference for an EXACTLY 8192-valid-token input.

Unlike ref_padded_blocked.py (512 valid + 8192 pad), this constructs a text that
tokenizes to exactly 8192 ids (BOS + content + EOS), so no padding is involved
at all. Uses the same query-blocked, HF-identical forward (bge_m3_ref layers;
verified bit-identical to HF 5.12.1 at 512).

Cost: ~1 hour CPU, ~2.3 GB RSS (same attention footprint as the padded run).

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/ref_exact8192.py \
    --model-dir downloads/bge-m3/model --acknowledge-heavy \
    --out research-evidence/bge-m3-2026-11-11/parity/results/exact8192_gate/ref_exact8192.json \
    --hidden-dir research-evidence/bge-m3-2026-11-11/parity/results/exact8192_gate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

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
    colbert_vectors,
    create_position_ids_from_input_ids,
    dense_vector,
    functional_embeddings,
    sparse_token_weights,
)
from parity_harness import b64_tensor, load_heads, sha256_file  # noqa: E402
from ref_padded_blocked import blocked_layer, maxrss_mb  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

SAMPLE_ID = "zh_exact8192"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--source-ref", default=str(REF_IMPL / "results/bge_m3_reference_fp16.json"))
    ap.add_argument("--seq", type=int, default=8192)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden-dir")
    ap.add_argument("--acknowledge-heavy", action="store_true")
    args = ap.parse_args()
    if not args.acknowledge_heavy:
        print("refusing without --acknowledge-heavy (~1 h, ~2.3 GB RSS)", file=sys.stderr)
        return 2

    source = json.loads(Path(args.source_ref).read_text())
    base = next(s for s in source["samples"] if s["id"] == "zh_long")
    tokenizer = AutoTokenizer.from_pretrained(str(HF_CONFIG), use_fast=True)
    text = (base["text"] + "\n") * 20
    enc = tokenizer(text, add_special_tokens=True, truncation=True,
                    max_length=args.seq, return_tensors=None)
    ids_list = list(enc["input_ids"])
    if len(ids_list) != args.seq:
        raise SystemExit(f"tokenizer returned {len(ids_list)} ids, expected {args.seq}")
    if ids_list[0] != 0 or ids_list[-1] != 2:
        raise SystemExit(f"unexpected boundary ids: {ids_list[0]} .. {ids_list[-1]}")
    valid = args.seq
    mask_list = [1] * valid
    ids = torch.tensor([ids_list], dtype=torch.long)
    mask = torch.tensor([mask_list], dtype=torch.long)
    position_ids = create_position_ids_from_input_ids(ids)
    if int(position_ids[0, -1]) != valid + 1:
        raise SystemExit(f"unexpected last position id {int(position_ids[0, -1])}")

    model_dir = Path(args.model_dir).expanduser().resolve()
    cfg = RefConfig.from_json(model_dir / "config.json")
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    model = BgeM3RefModel(cfg).to(dtype)
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu",
                       mmap=True, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: {missing[:5]} / {unexpected[:5]}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    colbert_linear, sparse_linear = load_heads(dtype)

    t0 = time.time()
    with torch.inference_mode():
        hidden, _ = functional_embeddings(model.embeddings, ids, None, position_ids)
        additive = build_additive_attention_mask(mask, hidden.dtype)
        print(f"embeddings done {time.time()-t0:.1f}s maxrss={maxrss_mb():.0f}MB", flush=True)
        for index, layer in enumerate(model.encoder.layer):
            hidden = blocked_layer(layer, hidden, cfg.num_attention_heads, additive, args.block)
            if index in (0, 11, 23):
                print(f"layer_{index:02d} done {time.time()-t0:.1f}s "
                      f"maxrss={maxrss_mb():.0f}MB", flush=True)
        dense = dense_vector(hidden, normalize=True)
        colbert = colbert_vectors(hidden, mask, colbert_linear, normalize=True)
        sparse = sparse_token_weights(hidden, sparse_linear, ids)
    elapsed = time.time() - t0

    rows = valid - 1
    record = {
        "id": SAMPLE_ID,
        "text": text[:200] + f"... [repeated; truncated to {args.seq} tokens]",
        "input_ids": ids_list,
        "attention_mask": mask_list,
        "position_ids": position_ids[0].tolist(),
        "shape": [1, args.seq],
        "valid_tokens": valid,
        "dense": b64_tensor(dense[0]),
        "sparse": sparse[0],
        "colbert": b64_tensor(colbert[0, :rows]),
        "n_colbert_tokens": rows,
        "pad_to": args.seq,
    }
    ref = {
        "spec": "BGE-M3 reference, exactly 8192 valid tokens, query-blocked HF-identical forward",
        "generated_by": "ref_exact8192.py",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": "cpu",
        "dtype": args.dtype,
        "normalize": True,
        "padding": "none (valid_tokens == seq == 8192)",
        "attention": f"query-blocked (block={args.block}); per-row softmax over all {args.seq} keys",
        "numerical_note": "bge_m3_ref layers are bit-identical to HF 5.12.1 eager on the 7-sample set; query blocking changes GEMM shape only.",
        "elapsed_seconds": round(elapsed, 2),
        "model": {
            "model_dir": str(model_dir),
            "weights_file": "pytorch_model.bin",
            "weights_sha256": sha256_file(model_dir / "pytorch_model.bin"),
        },
        "heads": {
            "colbert_linear_sha256": sha256_file(HF_CONFIG / "colbert_linear.pt"),
            "sparse_linear_sha256": sha256_file(HF_CONFIG / "sparse_linear.pt"),
        },
        "samples": [record],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, ensure_ascii=False))
    if args.hidden_dir:
        hd = Path(args.hidden_dir)
        hd.mkdir(parents=True, exist_ok=True)
        hp = hd / f"hidden4l_{SAMPLE_ID}.f16"
        hidden[0, :valid].contiguous().to(torch.float16).numpy().tofile(hp)
        print(f"hidden: {hp} ({hp.stat().st_size} B)", flush=True)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB) in {elapsed:.1f}s; "
          f"peak maxrss={maxrss_mb():.0f}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
