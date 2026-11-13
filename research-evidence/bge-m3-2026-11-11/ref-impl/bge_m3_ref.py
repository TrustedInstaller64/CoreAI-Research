#!/usr/bin/env python3
"""BGE-M3 (XLM-R encoder) reference implementation for Core AI parity work.

This module is the executable spec for the FP16 ANE graph. It deliberately mirrors
transformers' XLM-R forward exactly (no fused/custom attention, post-LN, exact GELU).

Sources (all snapshotted in this evidence tree):
  source-snapshots/hf433-xlmr-modeling.py   # BGE-M3 model card: transformers 4.33.0
  source-snapshots/fe-m3*.py                # FlagEmbedding dense/sparse/colbert heads
  docs/research/bge-m3-architecture.md      # shapes, LN eps, mask value
  docs/research/bge-m3-tokenizer.md         # tokenization contract
  docs/research/bge-m3-heads.md             # head/aggregation contract

TWO PARITY TRAPS (verified against source and the installed transformers 5.12.1):

1) position_ids: NOT arange(0..L-1), and padding does NOT reuse the last valid
   position. HF `XLMRobertaEmbeddings.create_position_ids_from_input_ids`:

       mask = input_ids.ne(padding_idx).int()                 # padding_idx = 1
       incremental = torch.cumsum(mask, dim=1) * mask
       position_ids = incremental.long() + padding_idx

   Measured: [0, 100, 2] -> [2, 3, 4];  [0, 100, 2, 1, 1] -> [2, 3, 4, 1, 1];
   left padding [1, 1, 0, 100, 2] -> [1, 1, 2, 3, 4].
   First valid token gets 2; every pad token gets position id 1 (the padding row
   of the position table, initialized to zeros). A full 8192-token sequence uses
   positions 2..8193, exactly filling the 8194-row table. Row 0 is never used by
   any token. The exported graph must take position_ids from this formula (or
   compute it inside the graph); a constant arange is wrong.

2) token_type_embeddings: shape (1, hidden). Every token takes row 0, i.e. the
   same 1024-d vector is added to every token. The value is a trained parameter
   and is UNKNOWN locally -- it must not be assumed zero. This reference always
   indexes the real row. Asset export may fold it to a constant bias only after
   reading the actual checkpoint row and recording the decision in metadata.

Everything else (verified in docs/research/bge-m3-architecture.md):
  - 24 layers, hidden 1024, 16 heads, head_dim 64, scaling 64**-0.5 = 0.125
  - FFN 4096, GELU exact (F.gelu, erf; NOT tanh)
  - post-LN: LN(x + sublayer(x)), eps=1e-5, everywhere
  - bidirectional attention, additive mask = 0 / torch.finfo(dtype).min
    (transformers>=4.30 builds `(1 - mask) * finfo(dtype).min`; fp16 -> -65504)
  - dense pooling = last_hidden_state[:, 0] (CLS), then L2 normalize
  - sparse = relu(Linear(1024->1)(hidden)) per token, max over duplicate ids,
    special ids {0 <s>, 1 <pad>, 2 </s>, 3 <unk>} excluded
  - colbert = Linear(1024->1024)(hidden[:, 1:]) * mask[:, 1:], per-token L2

Usage (from repo root, with the deployment venv):
  python research-evidence/bge-m3-2026-11-11/ref-impl/bge_m3_ref.py --selftest
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_TOKEN_ID = 1
SPECIAL_IDS_EXCLUDED_FROM_SPARSE = (0, 1, 2, 3)  # <s>, <pad>, </s>, <unk>


# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------
@dataclasses.dataclass
class RefConfig:
    vocab_size: int = 250002
    hidden_size: int = 1024
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    max_position_embeddings: int = 8194
    type_vocab_size: int = 1
    layer_norm_eps: float = 1e-5
    hidden_act: str = "gelu"
    pad_token_id: int = PAD_TOKEN_ID
    attention_probs_dropout_prob: float = 0.1  # eval() disables it; kept for fidelity
    hidden_dropout_prob: float = 0.1

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def attention_scaling(self) -> float:
        return self.head_dim**-0.5

    @classmethod
    def from_json(cls, path: str | Path) -> "RefConfig":
        raw = json.loads(Path(path).read_text())
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in raw.items() if k in names})


# --------------------------------------------------------------------------------------
# Position ids and mask (the two high-risk spots)
# --------------------------------------------------------------------------------------
def create_position_ids_from_input_ids(input_ids: torch.Tensor, padding_idx: int = PAD_TOKEN_ID) -> torch.Tensor:
    """Exact copy of HF XLMRobertaEmbeddings.create_position_ids_from_input_ids.

    position_ids = cumsum(input_ids != padding_idx) * (input_ids != padding_idx) + padding_idx

    NOTE: "position numbers begin at padding_idx+1" per the upstream docstring. They do
    NOT begin at 0 or 1, and pad tokens use padding_idx itself (row 1), not the last
    valid position. See module docstring trap #1.
    """
    mask = input_ids.ne(padding_idx).int()
    incremental_indices = torch.cumsum(mask, dim=1).type_as(mask) * mask
    return incremental_indices.long() + padding_idx


def build_additive_attention_mask(attention_mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """(B, L) 1/0 mask -> (B, 1, 1, L) additive mask, 0 / finfo(dtype).min.

    Matches transformers>=4.30 `(1 - mask) * finfo(dtype).min` (eager path) and the
    5.12.1 masking_utils `where(mask, 0, finfo(dtype).min)`. fp16 -> -65504.
    """
    keep = attention_mask[:, None, None, :].to(dtype=dtype)
    return (1.0 - keep) * torch.finfo(dtype).min


# --------------------------------------------------------------------------------------
# Functional core (used by both the nn.Module reference and the parity scripts).
# Functions take any object that carries the same attribute tree as the HF module, so
# the full-24-layer parity test can reuse the HF weights without duplicating 2.27 GB.
# --------------------------------------------------------------------------------------
def functional_embeddings(
    embeddings,
    input_ids: torch.Tensor,
    token_type_ids: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    padding_idx = getattr(embeddings, "padding_idx", PAD_TOKEN_ID)
    if position_ids is None:
        position_ids = create_position_ids_from_input_ids(input_ids, padding_idx)
    if token_type_ids is None:
        token_type_ids = torch.zeros_like(input_ids)
    # Order matches HF: (word + token_type) + position, then one LayerNorm.
    x = embeddings.word_embeddings(input_ids)
    x = x + embeddings.token_type_embeddings(token_type_ids)
    x = x + embeddings.position_embeddings(position_ids)
    x = embeddings.LayerNorm(x)
    return x, position_ids


def functional_attention(
    self_attention,
    hidden_states: torch.Tensor,
    num_heads: int,
    additive_mask: torch.Tensor | None = None,
    return_probs: bool = False,
):
    b, l, c = hidden_states.shape
    head_dim = c // num_heads
    q = self_attention.query(hidden_states).view(b, l, num_heads, head_dim).transpose(1, 2)
    k = self_attention.key(hidden_states).view(b, l, num_heads, head_dim).transpose(1, 2)
    v = self_attention.value(hidden_states).view(b, l, num_heads, head_dim).transpose(1, 2)

    # HF eager: matmul * (head_dim ** -0.5) then + additive mask.
    scores = torch.matmul(q, k.transpose(2, 3)) * (head_dim**-0.5)
    if additive_mask is not None:
        scores = scores + additive_mask
    probs = F.softmax(scores, dim=-1)
    context = torch.matmul(probs, v)
    context = context.transpose(1, 2).contiguous().view(b, l, c)
    if return_probs:
        return context, probs
    return context


def functional_layer(layer, hidden_states: torch.Tensor, num_heads: int, additive_mask=None):
    """One XLMRobertaLayer: post-LN attention + post-LN exact-GELU FFN.

    Equivalent to HF layer.forward in eval mode with dropout=0.
    """
    attn = functional_attention(layer.attention.self, hidden_states, num_heads, additive_mask)
    attn = layer.attention.output.dense(attn)
    x = layer.attention.output.LayerNorm(attn + hidden_states)

    inter = layer.intermediate.dense(x)
    inter = F.gelu(inter)  # exact erf GELU; do NOT use tanh approximation
    ffn = layer.output.dense(inter)
    x = layer.output.LayerNorm(ffn + x)
    return x


def functional_encoder(encoder, hidden_states: torch.Tensor, num_heads: int, additive_mask=None, collect_hidden=False):
    outputs = []
    x = hidden_states
    for layer in encoder.layer:
        x = functional_layer(layer, x, num_heads, additive_mask)
        if collect_hidden:
            outputs.append(x)
    return x, outputs


# --------------------------------------------------------------------------------------
# nn.Module reference with HF-identical state-dict key names.
# Load the BGE-M3 checkpoint with: ref.load_state_dict(torch.load(...), strict=False)
# (extra keys `pooler.*` are absorbed below; heads live in separate .pt files).
# --------------------------------------------------------------------------------------
class RefEmbeddings(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.word_embeddings = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_token_id)
        # HF re-creates position_embeddings with padding_idx (position row 1 is the pad row).
        self.position_embeddings = nn.Embedding(
            cfg.max_position_embeddings, cfg.hidden_size, padding_idx=cfg.pad_token_id
        )
        self.token_type_embeddings = nn.Embedding(cfg.type_vocab_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.padding_idx = cfg.pad_token_id

    def forward(self, input_ids, token_type_ids=None, position_ids=None):
        return functional_embeddings(self, input_ids, token_type_ids, position_ids)


class RefSelfAttention(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.num_attention_heads = cfg.num_attention_heads
        self.query = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.key = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.value = nn.Linear(cfg.hidden_size, cfg.hidden_size)


class RefSelfOutput(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)


class RefAttention(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.self = RefSelfAttention(cfg)
        self.output = RefSelfOutput(cfg)


class RefIntermediate(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.intermediate_size)


class RefOutput(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.intermediate_size, cfg.hidden_size)
        self.LayerNorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)


class RefLayer(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.attention = RefAttention(cfg)
        self.intermediate = RefIntermediate(cfg)
        self.output = RefOutput(cfg)

    def forward(self, hidden_states, additive_mask=None):
        return functional_layer(self, hidden_states, self.attention.self.num_attention_heads, additive_mask)


class RefEncoder(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.layer = nn.ModuleList([RefLayer(cfg) for _ in range(cfg.num_hidden_layers)])

    def forward(self, hidden_states, additive_mask=None):
        return functional_encoder(self, hidden_states, self.layer[0].attention.self.num_attention_heads, additive_mask)[0]


class RefPooler(nn.Module):
    """Present in the checkpoint but unused by CLS pooling (kept so strict loading works)."""

    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.dense = nn.Linear(cfg.hidden_size, cfg.hidden_size)


class BgeM3RefModel(nn.Module):
    def __init__(self, cfg: RefConfig):
        super().__init__()
        self.cfg = cfg
        self.embeddings = RefEmbeddings(cfg)
        self.encoder = RefEncoder(cfg)
        self.pooler = RefPooler(cfg)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        x, position_ids = self.embeddings(input_ids, token_type_ids, position_ids)
        mask = build_additive_attention_mask(attention_mask, x.dtype)
        hidden, all_hidden = functional_encoder(
            self.encoder, x, self.cfg.num_attention_heads, mask, collect_hidden=True
        )
        return {
            "last_hidden_state": hidden,
            "hidden_states": [x] + all_hidden,
            "position_ids": position_ids,
            "attention_mask_additive": mask,
        }


# --------------------------------------------------------------------------------------
# Pooling and heads (docs/research/bge-m3-heads.md)
# --------------------------------------------------------------------------------------
def dense_vector(last_hidden_state: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """M3Embedder: CLS at position 0, then L2 normalize (eps=1e-12, F.normalize).

    The model class default is normalize=False; the public M3Embedder default is True.
    Callers must state which convention produced a vector.
    """
    cls = last_hidden_state[:, 0]
    return F.normalize(cls, p=2, dim=-1, eps=1e-12) if normalize else cls


def sparse_token_weights(
    last_hidden_state: torch.Tensor,
    sparse_linear: nn.Linear,
    input_ids: torch.Tensor,
    exclude_ids=SPECIAL_IDS_EXCLUDED_FROM_SPARSE,
) -> list[dict[str, float]]:
    """FlagEmbedding _process_token_weights semantics.

    relu(Linear(hidden)) per token; same token id repeated -> take max (not sum);
    special ids {<s>, <pad>, </s>, <unk>} dropped; only w > 0 kept.
    Padding positions have id 1 so they are dropped without consulting the mask.
    """
    weights = F.relu(F.linear(last_hidden_state, sparse_linear.weight, sparse_linear.bias)).squeeze(-1)
    results: list[dict[str, float]] = []
    for b in range(weights.shape[0]):
        d: dict[str, float] = {}
        for t in range(weights.shape[1]):
            tid = int(input_ids[b, t])
            if tid in exclude_ids:
                continue
            w = float(weights[b, t])
            if w <= 0.0:
                continue
            key = str(tid)
            if w > d.get(key, -math.inf):
                d[key] = w
        results.append(d)
    return results


def sparse_full_vector(
    last_hidden_state: torch.Tensor,
    sparse_linear: nn.Linear,
    input_ids: torch.Tensor,
    vocab_size: int = 250002,
    exclude_ids=SPECIAL_IDS_EXCLUDED_FROM_SPARSE,
) -> torch.Tensor:
    """return_sparse_embedding=True form, copied from FlagEmbedding model.sparse_embedding().

    scatter_reduce(amax) over token ids, then special ids [0,2,1,3] zeroed.
    """
    weights = F.relu(F.linear(last_hidden_state, sparse_linear.weight, sparse_linear.bias)).squeeze(-1)
    out = torch.zeros(weights.shape[0], vocab_size, dtype=weights.dtype, device=weights.device)
    out.scatter_reduce_(1, input_ids, weights, reduce="amax", include_self=True)
    for sid in exclude_ids:
        out[:, sid] = 0
    return out


def colbert_vectors(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
    colbert_linear: nn.Linear,
    normalize: bool = True,
) -> torch.Tensor:
    """FlagEmbedding colbert: skip CLS (position 0), keep EOS, mask pads, then optional L2.

    Module method does not normalize; the encoder path normalizes when
    normalize_embeddings=True (M3Embedder default True). Shape: (B, L-1, 1024).
    Empty text [<s>, </s>] yields exactly one vector (EOS).

    Padding rows: FlagEmbedding zeroes them *before* F.normalize; in FP16 the
    eps=1e-12 clamp underflows to 0, so 0/0 = NaN on pad rows. FlagEmbedding then
    slices colbert_vecs to tokens_num-1, so the NaNs are discarded. Here we keep the
    valid-token values bit-identical to the official path but replace pad rows with
    zeros AFTER normalization, so the stored artifact has no NaN. Downstream parity
    must still compare only the first (valid_tokens - 1) rows.
    """
    vectors = F.linear(last_hidden_state[:, 1:], colbert_linear.weight, colbert_linear.bias)
    if normalize:
        vectors = F.normalize(vectors, p=2, dim=-1, eps=1e-12)
    keep = attention_mask[:, 1:].unsqueeze(-1).to(torch.bool)
    return torch.where(keep, vectors, torch.zeros_like(vectors))


# --------------------------------------------------------------------------------------
# Self-test: verify the documented position-id cases without needing any model weights.
# --------------------------------------------------------------------------------------
def _selftest():
    cases = {
        "no_pad": ([0, 100, 2], [2, 3, 4]),
        "right_pad": ([0, 100, 2, 1, 1], [2, 3, 4, 1, 1]),
        "left_pad": ([1, 1, 0, 100, 2], [1, 1, 2, 3, 4]),
        "single": ([0, 2], [2, 3]),
        "pad_middle": ([0, 5, 1, 6, 2, 1], [2, 3, 1, 4, 5, 1]),
    }
    ok = True
    for name, (ids, expected) in cases.items():
        got = create_position_ids_from_input_ids(torch.tensor([ids])).tolist()[0]
        status = got == expected
        ok &= status
        print(f"{name}: ids={ids} pos={got} expected={expected} {'OK' if status else 'FAIL'}")
    if not ok:
        sys.exit(1)
    print("max position for 8192 valid tokens:", int(create_position_ids_from_input_ids(torch.arange(8192).unsqueeze(0) + 4).max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
    else:
        ap.print_help()
