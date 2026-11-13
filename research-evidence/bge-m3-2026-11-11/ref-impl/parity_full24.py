#!/usr/bin/env python3
"""Task #11 gate: full-size 24-layer reference encoder vs HF on FP16, short/medium/long,
Chinese/English/mixed samples.

The main checkpoint is NOT downloaded (budget decision pending), so this run uses the
REAL architecture with seeded random weights. To avoid holding two 2.27 GB FP32 copies,
the reference stack executes our functional forward while sharing the HF model's own
parameter storage (no copy). This validates shapes, position ids, mask, post-LN, exact
GELU, CLS pooling, and L2 normalization at deployment dimensions.

Real-weight reference vectors live in parity_harness.py (#12) and need the checkpoint.

Usage (repo root, deployment venv):
  python research-evidence/.../ref-impl/parity_full24.py [--dtype fp16|fp32] [--seq-lens 32,256,512]
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bge_m3_ref import (  # noqa: E402
    build_additive_attention_mask,
    create_position_ids_from_input_ids,
    dense_vector,
    functional_embeddings,
    functional_encoder,
)

from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel  # noqa: E402

EVIDENCE_DIR = HERE.parent
HF_CONFIG_DIR = EVIDENCE_DIR / "hf-config"
RESULTS = HERE / "results"

SAMPLES = {
    "zh_short": "今天天气很好，我们去公园散步。",
    "en_short": "The quick brown fox jumps over the lazy dog.",
    "mixed": "BGE-M3 支持 dense、sparse 和 ColBERT 三种检索方式，最大上下文 8192 tokens。",
    "zh_long": (
        "检索增强生成系统需要在海量文档中找到与问题最相关的片段。BGE-M3 同时输出稠密向量、"
        "稀疏词权重和多向量表示，可以用同一个模型完成三种检索。稠密向量适合语义匹配，稀疏权重"
        "保留关键词命中，ColBERT 多向量提供更细粒度的交互信号。实际部署时还要考虑批大小、"
        "序列长度、内存占用和延迟。在 Apple Silicon 上，把编码器放到神经网络引擎执行可以降低"
        "CPU 与 GPU 占用，但需要固定的形状、FP16 权重和显式的位置编号。The quick brown fox "
        "jumps over the lazy dog while the retrieval pipeline streams documents into the encoder. "
    ),
}
# "long" must actually reach the tested length. Repeat the paragraph to exceed 512 tokens.
SAMPLES["zh_long"] = SAMPLES["zh_long"] * 4


def human_bytes(n: int) -> str:
    return f"{n / 1e9:.3f} GB"


def diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    a = a.detach().float()
    b = b.detach().float()
    d = (a - b).abs()
    return {
        "max_abs": float(d.max().item()),
        "mean_abs": float(d.mean().item()),
        "cosine": float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()),
    }


def build_model(dtype: torch.dtype) -> XLMRobertaModel:
    raw = json.loads((HF_CONFIG_DIR / "config.json").read_text())
    keep = {
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "max_position_embeddings",
        "type_vocab_size",
        "layer_norm_eps",
        "hidden_act",
        "pad_token_id",
        "hidden_dropout_prob",
        "attention_probs_dropout_prob",
    }
    cfg = XLMRobertaConfig(**{k: v for k, v in raw.items() if k in keep})
    torch.manual_seed(20261111)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        model = XLMRobertaModel._from_config(cfg, attn_implementation="eager")
    finally:
        torch.set_default_dtype(prev_dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def run_sample(model, tokenizer, text: str, seq_len: int) -> dict:
    content_tokens = len(tokenizer(text, add_special_tokens=True)["input_ids"])
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=seq_len,
        padding="max_length",
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    with torch.no_grad():
        t0 = time.time()
        hf_out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        t_hf = time.time() - t0

        t0 = time.time()
        emb_ref, pos_ids = functional_embeddings(model.embeddings, input_ids)
        additive = build_additive_attention_mask(attention_mask, emb_ref.dtype)
        final_ref, layer_ref = functional_encoder(
            model.encoder, emb_ref, model.config.num_attention_heads, additive, collect_hidden=True
        )
        t_ref = time.time() - t0

    hf_hidden = hf_out.hidden_states  # len 25, [0]=embeddings
    layer_diffs = [diff(a, b) for a, b in zip(layer_ref, hf_hidden[1:])]
    emb_diff = diff(emb_ref, hf_hidden[0])
    last_diff = diff(final_ref, hf_out.last_hidden_state)

    cls_hf = dense_vector(hf_out.last_hidden_state, normalize=True)
    cls_ref = dense_vector(final_ref, normalize=True)
    hidden_norm_hf = hf_out.last_hidden_state[:, 0].float().norm(dim=-1)
    dense_norm_hf = cls_hf.float().norm(dim=-1)
    dense_norm_ref = cls_ref.float().norm(dim=-1)

    # Padded positions are discarded downstream; report their diff separately so a
    # pad-row discrepancy cannot hide behind the CLS metric.
    pad = attention_mask[0] == 0
    pad_diff_valid = None
    pad_diff_pad = None
    if pad.any():
        v = attention_mask[0] == 1
        pad_diff_valid = diff(final_ref[0, v], hf_out.last_hidden_state[0, v])
        pad_diff_pad = diff(final_ref[0, pad], hf_out.last_hidden_state[0, pad])

    return {
        "seq_len": int(input_ids.shape[1]),
        "valid_tokens": int(attention_mask.sum().item()),
        "content_tokens_before_padding": content_tokens,
        "truncated": bool(content_tokens > seq_len),
        "first_ids": input_ids[0, :8].tolist(),
        "position_ids_first6": pos_ids[0, :6].tolist(),
        "position_ids_max": int(pos_ids.max().item()),
        "cls_position_is_2": bool(pos_ids[0, 0] == 2),
        "pad_positions_all_1": bool(torch.all(pos_ids[attention_mask == 0] == 1)) if pad.any() else None,
        "embedding": emb_diff,
        "per_layer_max_abs": [d["max_abs"] for d in layer_diffs],
        "per_layer_cosine_min": min(d["cosine"] for d in layer_diffs),
        "last_hidden_state": last_diff,
        "valid_positions": pad_diff_valid,
        "pad_positions": pad_diff_pad,
        "dense_cls_normalized": diff(cls_ref, cls_hf),
        "cls_hidden_norm_hf": float(hidden_norm_hf.mean().item()),
        "dense_norm_hf": float(dense_norm_hf.mean().item()),
        "dense_norm_ref": float(dense_norm_ref.mean().item()),
        "seconds_hf": round(t_hf, 2),
        "seconds_ref": round(t_ref, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--seq-lens", default="32,256,512")
    ap.add_argument("--samples", default=",".join(SAMPLES))
    args = ap.parse_args()
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    seq_lens = [int(x) for x in args.seq_lens.split(",")]
    sample_keys = args.samples.split(",")

    tokenizer = AutoTokenizer.from_pretrained(str(HF_CONFIG_DIR), use_fast=True)
    t0 = time.time()
    model = build_model(dtype)
    build_s = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters())
    peak_after_build = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    report = {
        "description": "Task #11 full-size 24-layer reference parity, seeded random weights",
        "dtype": str(dtype),
        "params": n_params,
        "vocab_size": model.config.vocab_size,
        "max_position_embeddings": model.config.max_position_embeddings,
        "build_seconds": round(build_s, 2),
        "peak_rss_after_build": human_bytes(peak_after_build),
        "runs": {},
    }

    for key in sample_keys:
        text = SAMPLES[key]
        for seq_len in seq_lens:
            name = f"{key}@{seq_len}"
            print("running", name, flush=True)
            report["runs"][name] = run_sample(model, tokenizer, text, seq_len)

    all_runs = report["runs"].values()
    checks = {
        "positions_ok": all(r["cls_position_is_2"] and (r["pad_positions_all_1"] in (True, None)) for r in all_runs),
        "embedding_lt_0.02": max(r["embedding"]["max_abs"] for r in all_runs) < 0.02,
        "per_layer_max_abs_lt_0.1": max(max(r["per_layer_max_abs"]) for r in all_runs) < 0.1,
        "per_layer_cosine_gt_0.999": min(r["per_layer_cosine_min"] for r in all_runs) > 0.999,
        "last_hidden_lt_0.1": max(r["last_hidden_state"]["max_abs"] for r in all_runs) < 0.1,
        "dense_cls_cosine_gt_0.9999": min(r["dense_cls_normalized"]["cosine"] for r in all_runs) > 0.9999,
        "dense_cls_max_abs_lt_0.01": max(r["dense_cls_normalized"]["max_abs"] for r in all_runs) < 0.01,
        "dense_norms_unit": all(
            abs(r["dense_norm_hf"] - 1.0) < 1e-3 and abs(r["dense_norm_ref"] - 1.0) < 1e-3 for r in all_runs
        ),
    }
    report["checks"] = checks
    report["all_pass"] = all(checks.values())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_total"] = human_bytes(peak)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / f"parity_full24_{args.dtype}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(checks, indent=1))
    print("peak rss", report["peak_rss_total"], "evidence:", out)
    if not report["all_pass"]:
        for name, r in report["runs"].items():
            print(name, "last", r["last_hidden_state"], "cls", r["dense_cls_normalized"],
                  "layermax", max(r["per_layer_max_abs"]))
        sys.exit(1)


if __name__ == "__main__":
    main()
