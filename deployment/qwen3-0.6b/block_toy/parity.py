#!/usr/bin/env python3
"""E1: two-block Qwen3-0.6B hidden-state + KV parity on CPU PyTorch.

This does NOT load Core AI or ANE. It proves the layer split, state layout and
block chaining against the Hugging Face reference before writing an exporter.
"""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config

from coreai_models._hf import resolve_rope_theta
from coreai_models.models.ios.qwen3 import Qwen3Model
from coreai_models.primitives.ios.cache import KVCacheHandler, causal_mask
from coreai_models.primitives.ios.rope import RoPECache

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "downloads/qwen3-0.6b/model"
CTX = int(os.environ.get("CTX", "256"))
QLEN = int(os.environ.get("QLEN", "8"))
SPLIT = int(os.environ.get("SPLIT", "14"))
DTYPE = torch.float32 if os.environ.get("FP32") else torch.float16

CONV_PROJS = {
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
}


class Qwen3Block(torch.nn.Module):
    def __init__(self, config: Qwen3Config, *, apply_norm: bool) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        if not apply_norm:
            self.model.norm = torch.nn.Identity()
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        kv_dim = config.num_key_value_heads * head_dim
        self.kv_cache = KVCacheHandler(config.num_hidden_layers, kv_dim)
        self.rope = RoPECache(head_dim, config.max_position_embeddings, resolve_rope_theta(config))

    def forward(
        self,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        in_step: torch.Tensor,
        mask: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> torch.Tensor:
        self.kv_cache.register_kv_cache(key_cache, value_cache)
        cos, sin = self.rope.gather_cos_sin(position_ids)
        return self.model(hidden, cos, sin, in_step, mask, self.kv_cache)


def _hf_layer_state(layer: torch.nn.Module) -> dict[str, torch.Tensor]:
    state = layer.state_dict()
    for name in CONV_PROJS:
        if name in state:
            state[name] = state[name].unsqueeze(-1).unsqueeze(-1)
    return state


def _copy_layers(
    hf_model: torch.nn.Module,
    block: Qwen3Block,
    start: int,
    end: int,
    *,
    copy_norm: bool,
) -> None:
    for local_i, global_i in enumerate(range(start, end)):
        state = _hf_layer_state(hf_model.model.layers[global_i])
        block.model.layers[local_i].load_state_dict(state, strict=True)
    if copy_norm:
        block.model.norm.load_state_dict(hf_model.model.norm.state_dict(), strict=True)


def _cache_slice(cache: torch.Tensor, layer: int) -> torch.Tensor:
    return cache[layer].detach().to(torch.float32).cpu()


def _compare(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    a = actual.detach().to(torch.float32).cpu()
    e = expected.detach().to(torch.float32).cpu()
    if a.shape != e.shape:
        print(f"[FAIL] {name}: shape {tuple(a.shape)} != {tuple(e.shape)}")
        return
    diff = (a - e).abs()
    print(
        f"[{name}] max_abs={diff.max().item():.6g} mean_abs={diff.mean().item():.6g} "
        f"shape={tuple(a.shape)}"
    )


def main() -> None:
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    print(f"model_dir={MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    enc = tokenizer("The quick brown fox jumps over the lazy dog.", return_tensors="pt")
    input_ids = enc["input_ids"][:, :QLEN]
    print(f"input_ids={input_ids.tolist()}")

    t0 = time.time()
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=DTYPE, local_files_only=True
    ).eval()
    print(f"hf loaded in {time.time() - t0:.1f}s")

    with torch.inference_mode():
        hf_out = hf(input_ids, use_cache=True, output_hidden_states=True, return_dict=True)
    hs = hf_out.hidden_states
    print(f"hf hidden_states={len(hs)} shapes={[tuple(x.shape) for x in hs[:3]]}...")

    base_cfg = Qwen3Config.from_pretrained(MODEL_DIR)
    block_cfg = copy.deepcopy(base_cfg)
    block_cfg.num_hidden_layers = SPLIT
    block_cfg.max_position_embeddings = CTX

    t0 = time.time()
    block0 = Qwen3Block(block_cfg, apply_norm=False)
    block1 = Qwen3Block(block_cfg, apply_norm=True)
    _copy_layers(hf, block0, 0, SPLIT, copy_norm=False)
    block1_end = min(SPLIT * 2, base_cfg.num_hidden_layers)
    _copy_layers(hf, block1, SPLIT, block1_end, copy_norm=True)
    block0.to(DTYPE).eval()
    block1.to(DTYPE).eval()
    print(f"blocks prepared in {time.time() - t0:.1f}s")

    head_dim = getattr(base_cfg, "head_dim", None) or (
        base_cfg.hidden_size // base_cfg.num_attention_heads
    )
    kv_dim = base_cfg.num_key_value_heads * head_dim
    cache_shape = (SPLIT, 1, kv_dim, 1, CTX)
    k0 = torch.zeros(cache_shape, dtype=DTYPE)
    v0 = torch.zeros(cache_shape, dtype=DTYPE)
    k1 = torch.zeros(cache_shape, dtype=DTYPE)
    v1 = torch.zeros(cache_shape, dtype=DTYPE)

    with torch.inference_mode():
        hidden = hf.model.embed_tokens(input_ids).unsqueeze(2).to(DTYPE)
        position_ids = torch.arange(QLEN, dtype=torch.int64).unsqueeze(0)
        in_step = torch.zeros(1, dtype=torch.int32)
        mask = causal_mask(CTX, QLEN, 0, dtype=DTYPE)
        t0 = time.time()
        out0 = block0(hidden, position_ids, in_step, mask, k0, v0)
        out1 = block1(out0, position_ids, in_step, mask, k1, v1)
        print(f"blocks ran in {time.time() - t0:.1f}s")

    # Compare candidate HF hidden-state indices; the first element is the
    # embedding output, then one entry per layer, then the final norm.
    for idx in (SPLIT, -2, -1):
        if 0 <= idx < len(hs) or -len(hs) <= idx < 0:
            _compare(f"block0 vs hidden_states[{idx}]", out0.squeeze(2), hs[idx])
    for idx in (-1, -2):
        _compare(f"block1 vs hidden_states[{idx}]", out1.squeeze(2), hs[idx])

    print("--- KV shapes ---")
    pkv = hf_out.past_key_values
    print(f"past_key_values type={type(pkv).__name__}")
    try:
        legacy = pkv.to_legacy_cache()
        print(f"legacy layers={len(legacy)} layer0 keys={tuple(legacy[0][0].shape)}")
    except Exception as exc:  # pragma: no cover - diagnostic only
        print(f"legacy cache unavailable: {exc!r}")
    print(f"block0 key_cache={tuple(k0.shape)}")
    print(f"block1 key_cache={tuple(k1.shape)}")


if __name__ == "__main__":
    main()
