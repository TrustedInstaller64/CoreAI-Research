#!/usr/bin/env python3
"""Create a tiny HF-named BGE-M3-shaped checkpoint for exporter self-tests.

This mirrors the real ``BAAI/bge-M3`` key names and tensor shapes at a tiny
geometry (hidden 64, 2 layers) so ``export.py --weights-file`` can be exercised
end to end without materializing the 2.27 GB checkpoint. The produced asset is
a self-test artifact, not a usable model.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CONFIG = {
    "architectures": ["XLMRobertaModel"],
    "hidden_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "intermediate_size": 128,
    "max_position_embeddings": 40,
    "layer_norm_eps": 1e-5,
    "vocab_size": 100,
    "type_vocab_size": 1,
    "pad_token_id": 1,
    "hidden_act": "gelu",
    "model_type": "xlm-roberta",
}


def linear(rng, out_features: int, in_features: int, scale: float = 0.05):
    return {
        "weight": torch.randn(out_features, in_features, generator=rng) * scale,
        "bias": torch.randn(out_features, generator=rng) * scale,
    }


def main() -> None:
    torch.manual_seed(20261111)
    rng = torch.Generator().manual_seed(20261111)
    hidden = CONFIG["hidden_size"]
    ffn = CONFIG["intermediate_size"]
    vocab = CONFIG["vocab_size"]
    max_pos = CONFIG["max_position_embeddings"]

    state = {
        "embeddings.word_embeddings.weight": torch.randn(vocab, hidden, generator=rng)
        * 0.02,
        "embeddings.position_embeddings.weight": torch.randn(
            max_pos, hidden, generator=rng
        )
        * 0.02,
        # Non-zero token-type row, as measured in the real BGE-M3 checkpoint.
        "embeddings.token_type_embeddings.weight": torch.randn(
            1, hidden, generator=rng
        )
        * 0.02,
        "embeddings.LayerNorm.weight": torch.ones(hidden) + 0.01,
        "embeddings.LayerNorm.bias": torch.zeros(hidden),
    }
    # HF initializes the position padding row (id 1) to zeros.
    state["embeddings.position_embeddings.weight"][1].zero_()

    for index in range(CONFIG["num_hidden_layers"]):
        prefix = f"encoder.layer.{index}."
        for name in ("query", "key", "value"):
            for key, value in linear(rng, hidden, hidden).items():
                state[prefix + f"attention.self.{name}.{key}"] = value
        for key, value in linear(rng, hidden, hidden).items():
            state[prefix + f"attention.output.dense.{key}"] = value
        state[prefix + "attention.output.LayerNorm.weight"] = torch.ones(hidden)
        state[prefix + "attention.output.LayerNorm.bias"] = torch.zeros(hidden)
        for key, value in linear(rng, ffn, hidden).items():
            state[prefix + f"intermediate.dense.{key}"] = value
        for key, value in linear(rng, hidden, ffn).items():
            state[prefix + f"output.dense.{key}"] = value
        state[prefix + "output.LayerNorm.weight"] = torch.ones(hidden)
        state[prefix + "output.LayerNorm.bias"] = torch.zeros(hidden)

    for key, value in linear(rng, hidden, hidden).items():
        state[f"pooler.dense.{key}"] = value

    (HERE / "config.json").write_text(json.dumps(CONFIG, indent=2))
    torch.save(state, HERE / "pytorch_model.bin")
    print("wrote", HERE / "config.json", HERE / "pytorch_model.bin")
    print("tensors", len(state))


if __name__ == "__main__":
    main()
