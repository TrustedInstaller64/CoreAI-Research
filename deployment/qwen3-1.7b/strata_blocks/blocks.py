#!/usr/bin/env python3
"""Qwen3-1.7B block primitives and direct safetensors weight loading.

Each block owns a contiguous range of decoder layers and its own KV cache.
Weights are read one shard at a time so a full HF model never has to be
resident while exporting a block.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen3Config

from coreai_models._hf import resolve_rope_theta
from coreai_models.models.ios.qwen3 import Qwen3Model
from coreai_models.primitives.ios.cache import KVCacheHandler, causal_mask
from coreai_models.primitives.ios.rope import RoPECache

MODEL_DIR = Path(
    "/Users/TrustedInstaller/Documents/CoreAI/downloads/qwen3-large/qwen3-1.7b/model"
)
CTX = int(os.environ.get("CTX", "256"))
QLEN = int(os.environ.get("QLEN", "8"))
BLOCK_LAYERS = int(os.environ.get("BLOCK_LAYERS", "7"))
NUM_BLOCKS = 4
DTYPE = torch.float16

INPUT_NAMES = ["transformer_input", "position_ids", "in_step", "causal_mask"]
STATE_NAMES = ["key_cache", "value_cache"]
OUTPUT_NAMES = ["hidden_states"]


def load_config() -> Qwen3Config:
    return Qwen3Config.from_pretrained(MODEL_DIR, local_files_only=True)


def kv_dim(config: Qwen3Config) -> int:
    head_dim = getattr(config, "head_dim", None) or (
        config.hidden_size // config.num_attention_heads
    )
    return config.num_key_value_heads * head_dim


class Qwen3Block(torch.nn.Module):
    def __init__(self, config: Qwen3Config, *, apply_norm: bool) -> None:
        super().__init__()
        block_cfg = copy.deepcopy(config)
        block_cfg.num_hidden_layers = BLOCK_LAYERS
        block_cfg.max_position_embeddings = CTX
        self.model = Qwen3Model(block_cfg)
        if not apply_norm:
            self.model.norm = torch.nn.Identity()
        head_dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        self.kv_cache = KVCacheHandler(BLOCK_LAYERS, kv_dim(config))
        self.rope = RoPECache(
            head_dim, CTX, resolve_rope_theta(config)
        )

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


def weight_shards() -> dict[str, str]:
    index = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text())
    return index["weight_map"]


def load_block_weights(
    block: Qwen3Block,
    start: int,
    end: int,
    *,
    copy_norm: bool,
    weight_map: dict[str, str] | None = None,
) -> None:
    weight_map = weight_map or weight_shards()
    with ExitStack() as stack:
        handles: dict[str, object] = {}

        def get(key: str) -> torch.Tensor:
            shard = weight_map[key]
            if shard not in handles:
                handles[shard] = stack.enter_context(
                    safe_open(MODEL_DIR / shard, framework="pt", device="cpu")
                )
            return handles[shard].get_tensor(key)  # type: ignore[union-attr]

        for local_i, global_i in enumerate(range(start, end)):
            layer = block.model.layers[local_i]
            mapped: dict[str, torch.Tensor] = {}
            for local_key, target in layer.state_dict().items():
                tensor = get(f"model.layers.{global_i}.{local_key}")
                if tuple(tensor.shape) != tuple(target.shape):
                    tensor = tensor.reshape(target.shape)
                mapped[local_key] = tensor
            layer.load_state_dict(mapped, strict=True)

        if copy_norm:
            block.model.norm.load_state_dict(
                {"weight": get("model.norm.weight")}, strict=True
            )


def make_inputs(config: Qwen3Config, qlen: int = QLEN) -> dict[str, torch.Tensor]:
    return {
        "hidden": torch.zeros(
            (1, qlen, 1, config.hidden_size), dtype=DTYPE
        ),
        "position_ids": torch.arange(qlen, dtype=torch.int32).unsqueeze(0),
        "in_step": torch.zeros(1, dtype=torch.int32),
        "mask": causal_mask(CTX, qlen, 0, dtype=DTYPE),
    }


def state_shapes(config: Qwen3Config) -> dict[str, tuple[int, ...]]:
    shape = (BLOCK_LAYERS, 1, kv_dim(config), 1, CTX)
    return {"key_cache": shape, "value_cache": shape}


def make_sample(config: Qwen3Config) -> dict[str, torch.Tensor]:
    sample = make_inputs(config)
    for name, shape in state_shapes(config).items():
        sample[name] = torch.zeros(shape, dtype=DTYPE)
    return sample


def rss_mb() -> float:
    out = subprocess.check_output(
        ["ps", "-p", str(os.getpid()), "-o", "rss="], text=True
    )
    return int(out.strip()) / 1024


def footprint_mb() -> float | None:
    try:
        out = subprocess.run(
            ["footprint", "-p", str(os.getpid())],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
    except Exception:
        return None
    match = re.search(r"Footprint:\s+([\d.]+)\s+(KB|MB|GB)", out)
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    return value / 1024 if unit == "KB" else value * 1024 if unit == "GB" else value


def summarize(tag: str) -> None:
    foot = footprint_mb()
    foot_text = f"{foot:.1f} MiB" if foot is not None else "unknown"
    print(f"[{tag}] rss={rss_mb():.1f} MiB footprint={foot_text}", flush=True)


def release_memory() -> None:
    import ctypes
    import gc

    gc.collect()
    try:
        libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        libc.malloc_zone_pressure_relief(None, 0)
    except Exception:
        pass
