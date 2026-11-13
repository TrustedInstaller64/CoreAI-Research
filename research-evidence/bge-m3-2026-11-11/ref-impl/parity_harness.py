#!/usr/bin/env python3
"""Task #12: HF parity harness with a fixed sample set and reference vectors.

Produces the authoritative reference JSON for downstream ANE/Core AI parity:
  - dense:      CLS (last_hidden_state[:, 0]) + L2 normalize   [1024] fp16
  - sparse:     relu(sparse_linear(hidden)) per token, max over duplicate ids,
                specials {0,1,2,3} dropped, only w > 0       dict{str(id): float}
  - colbert:    colbert_linear(hidden[:, 1:]) * mask[:, 1:], per-token L2
                [(valid_tokens - 1), 1024] fp16 (includes EOS, excludes CLS/pad)

The official reference dtype is FP16 (FlagEmbedding M3Embedder `use_fp16=True`).
FP32 vectors are produced too for diagnosis. Every tensor is stored as base64 raw
bytes with explicit dtype/shape so parity is bit-clear, not rounded decimal.

REAL CHECKPOINT REQUIRED. The BGE-M3 checkpoint (pytorch_model.bin, 2.27 GB) is not
in the local evidence tree; the download budget decision is pending. This script
fails with a clear message when --model-dir is missing the weights.

Usage:
  generate:    python parity_harness.py generate --model-dir <dir> --out ref.json
  verify-ref:  python parity_harness.py verify-ref --model-dir <dir> --ref ref.json
  compare:     python parity_harness.py compare --ref ref.json --candidate cand.json

The same scripts record the real token_type_embeddings row statistics and the position
embedding padding row, because those are "unknown until the checkpoint is read" parity
points (see docs/research/bge-m3-architecture.md §4/§5).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bge_m3_ref import (  # noqa: E402
    BgeM3RefModel,
    RefConfig,
    colbert_vectors,
    create_position_ids_from_input_ids,
    dense_vector,
    sparse_full_vector,
    sparse_token_weights,
)

from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel  # noqa: E402

EVIDENCE_DIR = HERE.parent
HF_CONFIG_DIR = EVIDENCE_DIR / "hf-config"
RESULTS = HERE / "results"

# Fixed sample set. Keep ids stable: downstream parity tests key off these names.
SAMPLES = [
    {"id": "empty", "text": "", "pad_to": None},
    {"id": "en_short", "text": "Hello world", "pad_to": None},
    {"id": "zh_short", "text": "你好，世界", "pad_to": 32},
    {"id": "control_chars", "text": "a\nb\tc", "pad_to": None},
    {"id": "rare_han", "text": "𠀀", "pad_to": None},
    {"id": "mixed", "text": "BGE-M3 支持 dense、sparse 和 ColBERT 三种检索方式，最大上下文 8192 tokens。", "pad_to": 64},
    {
        "id": "zh_long",
        "text": (
            "检索增强生成系统需要在海量文档中找到与问题最相关的片段。BGE-M3 同时输出稠密向量、"
            "稀疏词权重和多向量表示，可以用同一个模型完成三种检索。稠密向量适合语义匹配，稀疏权重"
            "保留关键词命中，ColBERT 多向量提供更细粒度的交互信号。实际部署时还要考虑批大小、"
            "序列长度、内存占用和延迟。在 Apple Silicon 上，把编码器放到神经网络引擎执行可以降低"
            "CPU 与 GPU 占用，但需要固定的形状、FP16 权重和显式的位置编号。The quick brown fox "
            "jumps over the lazy dog while the retrieval pipeline streams documents into the encoder. "
        )
        * 4,
        # Task direction: short sentences + 512 tokens. Content (~726 tokens) is truncated
        # to 512 with the tokenizer's right truncation, which keeps the trailing </s>.
        "pad_to": 512,
    },
]

OFFICIAL_NORMALIZE = True


def sha256_file(path: Path, chunk=1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def b64_tensor(t: torch.Tensor) -> dict:
    t = t.detach().cpu().contiguous()
    return {
        "dtype": str(t.dtype).replace("torch.", ""),
        "shape": list(t.shape),
        "data_b64": base64.b64encode(t.numpy().tobytes()).decode("ascii"),
    }


def b64_to_tensor(obj: dict) -> torch.Tensor:
    dtype = getattr(torch, obj["dtype"])
    arr = np.frombuffer(base64.b64decode(obj["data_b64"]), dtype=np_dtype(dtype))
    return torch.from_numpy(arr.copy()).view(*obj["shape"]).to(dtype)


def np_dtype(dtype: torch.dtype):
    return {torch.float16: np.float16, torch.float32: np.float32, torch.float64: np.float64}[dtype]


def load_tokenizer():
    return AutoTokenizer.from_pretrained(str(HF_CONFIG_DIR), use_fast=True)


def encode_samples(tokenizer) -> list[dict]:
    out = []
    for s in SAMPLES:
        enc = tokenizer(s["text"], return_tensors="pt", add_special_tokens=True)
        input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
        if s["pad_to"]:
            length = s["pad_to"]
            pad = length - input_ids.shape[1]
            if pad < 0:
                enc = tokenizer(
                    s["text"], return_tensors="pt", truncation=True, max_length=length, padding="max_length"
                )
                input_ids, attention_mask = enc["input_ids"], enc["attention_mask"]
            elif pad > 0:
                pad_ids = torch.full((1, pad), tokenizer.pad_token_id, dtype=input_ids.dtype)
                input_ids = torch.cat([input_ids, pad_ids], dim=1)
                attention_mask = torch.cat([attention_mask, torch.zeros_like(pad_ids)], dim=1)
        out.append(
            {
                "id": s["id"],
                "text": s["text"],
                "input_ids": input_ids[0].tolist(),
                "attention_mask": attention_mask[0].tolist(),
                "position_ids": create_position_ids_from_input_ids(input_ids)[0].tolist(),
                "shape": [int(input_ids.shape[0]), int(input_ids.shape[1])],
            }
        )
    return out


def load_heads(dtype: torch.dtype) -> tuple[torch.nn.Linear, torch.nn.Linear]:
    colbert = torch.nn.Linear(1024, 1024, bias=True).to(dtype)
    sparse = torch.nn.Linear(1024, 1, bias=True).to(dtype)
    cw = torch.load(HF_CONFIG_DIR / "colbert_linear.pt", map_location="cpu", weights_only=True)
    sw = torch.load(HF_CONFIG_DIR / "sparse_linear.pt", map_location="cpu", weights_only=True)
    with torch.no_grad():
        colbert.weight.copy_(cw["weight"].to(dtype))
        colbert.bias.copy_(cw["bias"].to(dtype))
        sparse.weight.copy_(sw["weight"].to(dtype))
        sparse.bias.copy_(sw["bias"].to(dtype))
    colbert.eval()
    sparse.eval()
    return colbert, sparse


def forward_reference(model, tokenizer, dtype: torch.dtype, include_full_sparse: bool = False):
    colbert_linear, sparse_linear = load_heads(dtype)
    samples_out = []
    for s in encode_samples(tokenizer):
        ids = torch.tensor([s["input_ids"]])
        mask = torch.tensor([s["attention_mask"]])
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask)
            hidden = out.last_hidden_state
            dense = dense_vector(hidden, normalize=OFFICIAL_NORMALIZE)
            colbert = colbert_vectors(hidden, mask, colbert_linear, normalize=OFFICIAL_NORMALIZE)
            sparse = sparse_token_weights(hidden, sparse_linear, ids)
            entry = {
                "id": s["id"],
                "text": s["text"],
                "input_ids": s["input_ids"],
                "attention_mask": s["attention_mask"],
                "position_ids": s["position_ids"],
                "shape": s["shape"],
                "dense": b64_tensor(dense[0]),
                "sparse": sparse[0],
                "colbert": b64_tensor(colbert[0]),
                "n_colbert_tokens": int(colbert.shape[1]),
                "valid_tokens": int(mask.sum().item()),
            }
            if include_full_sparse:
                entry["sparse_full_vec"] = b64_tensor(sparse_full_vector(hidden, sparse_linear, ids)[0])
        samples_out.append(entry)
    return samples_out


def load_model(model_dir: Path, dtype: torch.dtype) -> tuple[XLMRobertaModel, dict]:
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        raise SystemExit(f"missing {cfg_path}")
    bin_path = model_dir / "pytorch_model.bin"
    safet = model_dir / "model.safetensors"
    weights = bin_path if bin_path.exists() else safet
    if not weights.exists():
        raise SystemExit(
            f"missing model weights in {model_dir}: expected pytorch_model.bin (2.27 GB) or model.safetensors.\n"
            "The BGE-M3 checkpoint has not been downloaded; the cumulative download budget decision is pending."
        )
    meta = {
        "model_dir": str(model_dir),
        "weights_file": weights.name,
        "weights_bytes": weights.stat().st_size,
        "weights_sha256": sha256_file(weights),
        "config_sha256": sha256_file(cfg_path),
    }
    try:
        # transformers>=4.56 names the argument `dtype`; load directly in the target
        # dtype to avoid a transient FP32 (2.27 GB) + FP16 (1.13 GB) double allocation.
        model = XLMRobertaModel.from_pretrained(str(model_dir), attn_implementation="eager", dtype=dtype)
    except TypeError:
        model = XLMRobertaModel.from_pretrained(str(model_dir), attn_implementation="eager").to(dtype)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, meta


def weight_parity_points(model) -> dict:
    """Read the two 'unknown until checkpoint' rows."""
    tt = model.embeddings.token_type_embeddings.weight.detach().float()
    pos = model.embeddings.position_embeddings.weight.detach().float()
    word = model.embeddings.word_embeddings.weight
    return {
        "token_type_embeddings": {
            "shape": list(tt.shape),
            "all_zero": bool(torch.all(tt == 0)),
            "abs_max": float(tt.abs().max().item()),
            "mean": float(tt.mean().item()),
            "std": float(tt.std().item()),
        },
        "position_padding_row_1": {
            "all_zero": bool(torch.all(pos[1] == 0)),
            "abs_max": float(pos[1].abs().max().item()),
        },
        "word_padding_row_1": {
            "all_zero": bool(torch.all(word[1].detach().float() == 0)),
            "abs_max": float(word[1].detach().float().abs().max().item()),
        },
        "position_rows_used_by_valid_tokens": "2..8193 (row 0 and padding row 1 unused by valid tokens)",
    }


def cmd_generate(args):
    model_dir = Path(args.model_dir).expanduser().resolve()
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tokenizer = load_tokenizer()
    model, meta = load_model(model_dir, dtype)
    t0 = time.time()
    samples = forward_reference(model, tokenizer, dtype, include_full_sparse=args.full_sparse)
    elapsed = time.time() - t0
    ref = {
        "spec": "BGE-M3 reference vectors, official FP16 inference convention",
        "generated_by": "parity_harness.py generate",
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": "cpu",
        "dtype": args.dtype,
        "normalize": OFFICIAL_NORMALIZE,
        "pooling": "cls(last_hidden_state[:,0])",
        "colbert_rule": "hidden[:,1:] * mask[:,1:], per-token L2, includes EOS, excludes CLS/pad",
        "sparse_rule": "relu(Linear(hidden)) per token, max over duplicate id, specials {0,1,2,3} dropped",
        "elapsed_seconds": round(elapsed, 2),
        "model": meta,
        "weight_parity_points": weight_parity_points(model),
        "heads": {
            "colbert_linear_sha256": sha256_file(HF_CONFIG_DIR / "colbert_linear.pt"),
            "sparse_linear_sha256": sha256_file(HF_CONFIG_DIR / "sparse_linear.pt"),
        },
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "files": {
                name: sha256_file(HF_CONFIG_DIR / name)
                for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
                if (HF_CONFIG_DIR / name).exists()
            },
            "max_length": 8192,
        },
        "samples": samples,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = Path(args.out) if args.out else RESULTS / f"bge_m3_reference_{args.dtype}.json"
    out.write_text(json.dumps(ref, ensure_ascii=False))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB), samples={len(samples)}, {elapsed:.1f}s")
    print(json.dumps(ref["weight_parity_points"], indent=1))


def cmd_verify_ref(args):
    """Load our RefModel with the real checkpoint (mmap, no HF model) and compare to the saved reference."""
    ref = json.loads(Path(args.ref).read_text())
    model_dir = Path(args.model_dir).expanduser().resolve()
    dtype = {"fp16": torch.float16, "fp32": torch.float32}[ref["dtype"]]
    weights = model_dir / "pytorch_model.bin"
    if not weights.exists():
        raise SystemExit(f"missing {weights}")

    ref_cfg = RefConfig.from_json(model_dir / "config.json")
    ref_model = BgeM3RefModel(ref_cfg).to(dtype)
    # mmap keeps the 2.27 GB source file-backed (page cache) instead of anonymous memory.
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    missing, unexpected = ref_model.load_state_dict(state, strict=False)
    del state
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    colbert_linear, sparse_linear = load_heads(dtype)

    report = {"missing_keys": list(missing), "unexpected_keys": list(unexpected), "samples": []}
    for s in ref["samples"]:
        ids = torch.tensor([s["input_ids"]])
        mask = torch.tensor([s["attention_mask"]])
        with torch.no_grad():
            out = ref_model(ids, attention_mask=mask)
            hidden = out["last_hidden_state"]
            dense = dense_vector(hidden, normalize=True)
            colbert = colbert_vectors(hidden, mask, colbert_linear, normalize=True)
            sparse = sparse_token_weights(hidden, sparse_linear, ids)
        dense_ref = b64_to_tensor(s["dense"])
        colbert_ref = b64_to_tensor(s["colbert"])
        d = (dense[0].float() - dense_ref.float()).abs()
        cos = F.cosine_similarity(dense[0].float(), dense_ref.float(), dim=0).item()
        # ColBERT rows beyond valid_tokens-1 are zero padding; cosine of zero vectors is
        # NaN, so compare only real token rows (padding rows are checked separately).
        # `colbert` here is 3-D (1, L-1, 1024); the stored reference is 2-D (L-1, 1024).
        c_rows = int(colbert.shape[1])
        n_rows = min(int(s["valid_tokens"]) - 1, c_rows, int(colbert_ref.shape[0]))
        cv = F.cosine_similarity(colbert[0, :n_rows].float(), colbert_ref[:n_rows].float(), dim=-1)
        pad_zmatch = None
        if c_rows > n_rows:
            pad_zmatch = bool(
                torch.all(colbert[0, n_rows:] == 0) and torch.all(colbert_ref[n_rows:] == 0)
            )
        sparse_ref = {k: float(v) for k, v in s["sparse"].items()}
        keys = set(sparse[0]) | set(sparse_ref)
        dot = sum(sparse[0].get(k, 0.0) * sparse_ref.get(k, 0.0) for k in keys)
        report["samples"].append(
            {
                "id": s["id"],
                "dense_cosine": float(cos),
                "dense_max_abs": float(d.max().item()),
                "colbert_token_cosine_min": float(cv.min().item()) if cv.numel() else None,
                "colbert_max_abs": float((colbert[0, :n_rows].float() - colbert_ref[:n_rows].float()).abs().max().item()),
                "colbert_rows": [c_rows, int(colbert_ref.shape[0])],
                "colbert_pad_rows_zero_both": pad_zmatch,
                "sparse_shared_keys": len(keys),
                "sparse_dot": float(dot),
                "sparse_key_match": set(sparse[0]) == set(sparse_ref),
            }
        )
    ok = (
        not missing
        and not unexpected
        and all(r["dense_cosine"] > 0.9999 for r in report["samples"])
        and all(r["colbert_rows"][0] == r["colbert_rows"][1] for r in report["samples"])
        and all(r["colbert_pad_rows_zero_both"] in (True, None) for r in report["samples"])
    )
    report["all_pass"] = bool(ok)
    out = RESULTS / "verify_ref_result.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1))
    print("evidence:", out)
    if not ok:
        sys.exit(1)


def cmd_compare(args):
    """Compare a candidate output file against the reference (for ANE parity teammate)."""
    ref = json.loads(Path(args.ref).read_text())
    cand = json.loads(Path(args.candidate).read_text())
    cand_by_id = {c["id"]: c for c in cand["samples"]}
    out = {"reference_dtype": ref["dtype"], "samples": []}
    for s in ref["samples"]:
        c = cand_by_id.get(s["id"])
        if c is None:
            out["samples"].append({"id": s["id"], "missing": True})
            continue
        dense_ref = b64_to_tensor(s["dense"]).float()
        dense_c = b64_to_tensor(c["dense"]).float()
        colbert_ref = b64_to_tensor(s["colbert"]).float()
        colbert_c = b64_to_tensor(c["colbert"]).float()
        # Compare only real token rows; padded rows are zero in both and cosine is NaN.
        n_rows = int(s["valid_tokens"]) - 1
        n_rows = min(n_rows, colbert_c.shape[0], colbert_ref.shape[0])
        cosv = F.cosine_similarity(colbert_c[:n_rows], colbert_ref[:n_rows], dim=-1)
        sparse_ref = {k: float(v) for k, v in s["sparse"].items()}
        sparse_c = {k: float(v) for k, v in c["sparse"].items()}
        keys = set(sparse_ref) | set(sparse_c)
        out["samples"].append(
            {
                "id": s["id"],
                "dense_cosine": float(F.cosine_similarity(dense_ref, dense_c, dim=0).item()),
                "dense_max_abs": float((dense_ref - dense_c).abs().max().item()),
                "colbert_shape": [list(colbert_c.shape), list(colbert_ref.shape)],
                "colbert_token_cosine_min": float(cosv.min().item()) if cosv.numel() else None,
                "colbert_max_abs": float((colbert_c[:n_rows] - colbert_ref[:n_rows]).abs().max().item()) if n_rows else None,
                "sparse_shared_keys": len(keys),
                "sparse_dot": float(sum(sparse_ref.get(k, 0.0) * sparse_c.get(k, 0.0) for k in keys)),
                "sparse_key_match": set(sparse_ref) == set(sparse_c),
            }
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "compare_result.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1))
    print("evidence:", path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--model-dir", required=True)
    g.add_argument("--dtype", choices=["fp16", "fp32"], default="fp16")
    g.add_argument("--out")
    g.add_argument("--full-sparse", action="store_true")
    g.set_defaults(func=cmd_generate)

    v = sub.add_parser("verify-ref")
    v.add_argument("--model-dir", required=True)
    v.add_argument("--ref", required=True)
    v.set_defaults(func=cmd_verify_ref)

    c = sub.add_parser("compare")
    c.add_argument("--ref", required=True)
    c.add_argument("--candidate", required=True)
    c.set_defaults(func=cmd_compare)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
