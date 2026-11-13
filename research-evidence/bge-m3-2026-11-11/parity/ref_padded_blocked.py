#!/usr/bin/env python3
"""HF-identical reference at an arbitrary padded length, with blocked attention.

Why this exists
---------------
`generate_ref_8192.py` runs HF eager attention at S=8192. On a 16 GiB Mac that
materializes (1,16,8192,8192) fp16 scores (~2.15 GB) plus softmax output, so its
own header warns about a 4-8 GB peak. This script computes the *same math* with
query-blocked attention: the per-row softmax still covers all S keys, only the
queries are processed in blocks. Peak attention memory is
(16, block, 8192) instead of (16, 8192, 8192).

Numerical position
------------------
The module-level layers are `bge_m3_ref`'s reference implementation, which
`ref-impl/results/verify_ref_result.json` shows is bit-identical to HF 5.12.1
XLMRobertaModel eager on the 7 sample set (dense/colbert max_abs = 0.0).
Query blocking changes GEMM shapes, not the reduction length or the per-row
softmax, so the padded reference is mathematically HF-eager; it is not claimed
to be bit-identical to HF eager at S=8192 (which has not been run).

Usage (heavy run at 8192 requires --acknowledge-heavy):
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/ref_padded_blocked.py \
    --model-dir downloads/bge-m3/model --ids zh_long --pad-to 8192 \
    --block 512 --acknowledge-heavy \
    --out research-evidence/bge-m3-2026-11-11/parity/results/padded_ref_8192/ref_zh_long.json \
    --hidden-dir research-evidence/bge-m3-2026-11-11/parity/results/padded_ref_8192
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
sys.path.insert(0, str(REF_IMPL))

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

PAD_ID = 1


def maxrss_mb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def blocked_attention(self_attention, hidden_states, num_heads, additive_mask, block):
    """functional_attention with query blocking; per-row math is unchanged."""
    b, l, c = hidden_states.shape
    d = c // num_heads
    q = self_attention.query(hidden_states).view(b, l, num_heads, d).transpose(1, 2)
    k = self_attention.key(hidden_states).view(b, l, num_heads, d).transpose(1, 2)
    v = self_attention.value(hidden_states).view(b, l, num_heads, d).transpose(1, 2)
    kt = k.transpose(2, 3)
    context = torch.empty(b, num_heads, l, d, dtype=hidden_states.dtype)
    scale = d ** -0.5
    for start in range(0, l, block):
        end = min(start + block, l)
        scores = torch.matmul(q[:, :, start:end], kt) * scale
        if additive_mask is not None:
            scores = scores + additive_mask
        probs = F.softmax(scores, dim=-1)
        context[:, :, start:end] = torch.matmul(probs, v)
        del scores, probs
    return context.transpose(1, 2).contiguous().view(b, l, c)


def blocked_layer(layer, hidden_states, num_heads, additive_mask, block):
    attn = blocked_attention(layer.attention.self, hidden_states, num_heads, additive_mask, block)
    attn = layer.attention.output.dense(attn)
    x = layer.attention.output.LayerNorm(attn + hidden_states)
    inter = layer.intermediate.dense(x)
    inter = F.gelu(inter)
    ffn = layer.output.dense(inter)
    return layer.output.LayerNorm(ffn + x)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--source-ref", default=str(EVIDENCE / "ref-impl/results/bge_m3_reference_fp16.json"))
    ap.add_argument("--ids", default="zh_long")
    ap.add_argument("--pad-to", type=int, default=8192)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden-dir")
    ap.add_argument("--dump-layers-dir")
    ap.add_argument("--acknowledge-heavy", action="store_true")
    args = ap.parse_args()

    if args.pad_to > 1024 and not args.acknowledge_heavy:
        print("refusing pad-to > 1024 without --acknowledge-heavy", file=sys.stderr)
        return 2

    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    source = json.loads(Path(args.source_ref).read_text())
    src = next(s for s in source["samples"] if s["id"] == args.ids)
    valid = int(src["valid_tokens"])
    base_ids = list(src["input_ids"])
    if len(base_ids) != valid:
        raise SystemExit(f"{args.ids}: base ids {len(base_ids)} != valid_tokens {valid}")
    if args.pad_to < valid:
        raise SystemExit(f"pad-to {args.pad_to} < valid {valid}")

    ids_list = base_ids + [PAD_ID] * (args.pad_to - valid)
    mask_list = [1] * valid + [0] * (args.pad_to - valid)
    ids = torch.tensor([ids_list], dtype=torch.long)
    mask = torch.tensor([mask_list], dtype=torch.long)
    # Same formula the graph consumes: pad rows take position id 1.
    position_ids = create_position_ids_from_input_ids(ids)
    assert int(position_ids[0, :valid].max()) == valid + 1

    model_dir = Path(args.model_dir).expanduser().resolve()
    ref_cfg = RefConfig.from_json(model_dir / "config.json")
    model = BgeM3RefModel(ref_cfg).to(dtype)
    weights = model_dir / "pytorch_model.bin"
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    del state
    if missing or unexpected:
        raise SystemExit(f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    colbert_linear, sparse_linear = load_heads(dtype)

    t_load = time.time()
    print(f"model loaded {time.time()-t_load:.1f}s; pad_to={args.pad_to} valid={valid} "
          f"block={args.block} dtype={args.dtype}", flush=True)

    dump_dir = Path(args.dump_layers_dir) if args.dump_layers_dir else None
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)

    def dump(tag: str, tensor: torch.Tensor) -> None:
        if dump_dir is None:
            return
        path = dump_dir / f"{tag}_{args.ids}.f16"
        tensor[0, :valid].contiguous().to(torch.float16).numpy().tofile(path)

    t0 = time.time()
    with torch.inference_mode():
        hidden, _ = functional_embeddings(model.embeddings, ids, None, position_ids)
        dump("emb", hidden)
        additive = build_additive_attention_mask(mask, hidden.dtype)
        print(f"embeddings done {time.time()-t0:.1f}s maxrss={maxrss_mb():.0f}MB", flush=True)
        for index, layer in enumerate(model.encoder.layer):
            hidden = blocked_layer(layer, hidden, ref_cfg.num_attention_heads, additive, args.block)
            dump(f"layer_{index:02d}", hidden)
            if index in (0, 11, 23):
                print(f"layer_{index:02d} done {time.time()-t0:.1f}s "
                      f"maxrss={maxrss_mb():.0f}MB", flush=True)
        dense = dense_vector(hidden, normalize=True)
        colbert = colbert_vectors(hidden, mask, colbert_linear, normalize=True)
        sparse = sparse_token_weights(hidden, sparse_linear, ids)
    elapsed = time.time() - t0

    rows = valid - 1
    record = {
        "id": args.ids,
        "text": src["text"],
        "input_ids": ids_list,
        "attention_mask": mask_list,
        "position_ids": position_ids[0].tolist(),
        "shape": [1, args.pad_to],
        "valid_tokens": valid,
        "dense": b64_tensor(dense[0]),
        "sparse": sparse[0],
        "colbert": b64_tensor(colbert[0, :rows]),
        "n_colbert_tokens": rows,
        "pad_to": args.pad_to,
    }
    ref = {
        "spec": "BGE-M3 reference at padded S for same-padding Core AI parity "
                "(query-blocked HF-identical layers)",
        "generated_by": "ref_padded_blocked.py",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": "cpu",
        "dtype": args.dtype,
        "normalize": True,
        "padding": f"padded to S={args.pad_to} with id=1 / mask=0 / position=1",
        "attention": f"query-blocked (block={args.block}); per-row softmax over all {args.pad_to} keys",
        "numerical_note": (
            "bge_m3_ref layers are bit-identical to HF 5.12.1 eager on the 7-sample set "
            "(verify_ref_result.json); query blocking changes GEMM shape only."
        ),
        "elapsed_seconds": round(elapsed, 2),
        "model": {
            "model_dir": str(model_dir),
            "weights_file": weights.name,
            "weights_sha256": sha256_file(weights),
        },
        "heads": {
            "colbert_linear_sha256": sha256_file(EVIDENCE / "hf-config/colbert_linear.pt"),
            "sparse_linear_sha256": sha256_file(EVIDENCE / "hf-config/sparse_linear.pt"),
        },
        "samples": [record],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ref, ensure_ascii=False))

    if args.hidden_dir:
        hidden_dir = Path(args.hidden_dir)
        hidden_dir.mkdir(parents=True, exist_ok=True)
        hidden_path = hidden_dir / f"hidden4l_{args.ids}.f16"
        hidden[0, :valid].contiguous().to(torch.float16).numpy().tofile(hidden_path)
        print(f"hidden: {hidden_path} ({hidden_path.stat().st_size} B)", flush=True)

    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB) in {elapsed:.1f}s; "
          f"peak maxrss={maxrss_mb():.0f}MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
