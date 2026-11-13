#!/usr/bin/env python3
"""#34 real-weight parity for Q-B (Bidi tiled) layers vs HF layers.

Uses the local HF checkpoint with mmap; only the encoder-layer tensors are
copied (no 250k embedding table is materialized). S=1024 exercises four
256-row tiles plus right padding. S=8192 HF parity is not attempted here
(eager HF attention would need ~2 GiB fp16 scores); it stays UNVERIFIED.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from transformers import XLMRobertaConfig, XLMRobertaModel

from coreai_models.models.ios.xlmr_encoder import XLMRobertaEncoderLayerForiOS

CHECKPOINT = Path("downloads/bge-m3/model/pytorch_model.bin")


def checkpoint_prefix(state_dict) -> str:
    for prefix in ("", "roberta."):
        if f"{prefix}encoder.layer.0.attention.self.query.weight" in state_dict:
            return prefix
    raise KeyError("checkpoint prefix not found")


def psnr_cos(reference: torch.Tensor, candidate: torch.Tensor) -> dict:
    diff = reference.float() - candidate.float()
    mse = (diff * diff).mean().item()
    ref_flat = reference.float().reshape(-1, reference.shape[-1])
    cand_flat = candidate.float().reshape(-1, candidate.shape[-1])
    cosine = torch.nn.functional.cosine_similarity(ref_flat, cand_flat, dim=-1).mean()
    return {
        "psnr_db": float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse),
        "max_abs": diff.abs().max().item(),
        "mean_abs": diff.abs().mean().item(),
        "cosine": cosine.item(),
    }


def build_hf_layers(state_dict, prefix: str, layers: int, dtype: torch.dtype):
    config = XLMRobertaConfig(
        vocab_size=100,
        hidden_size=1024,
        num_hidden_layers=layers,
        num_attention_heads=16,
        intermediate_size=4096,
        max_position_embeddings=8194,
        type_vocab_size=1,
        pad_token_id=1,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )
    model = XLMRobertaModel(config, add_pooling_layer=False)
    subset = {}
    layer0 = model.encoder.layer[0]
    names = [name for name, _ in layer0.named_parameters()]
    for index in range(layers):
        for name in names:
            key = f"{prefix}encoder.layer.{index}.{name}"
            subset[f"encoder.layer.{index}.{name}"] = state_dict[key]
    missing, unexpected = model.load_state_dict(subset, strict=False)
    assert not unexpected, unexpected
    allowed_missing = {key for key in missing if "embeddings" in key or "pooler" in key}
    assert set(missing) == allowed_missing, [key for key in missing if key not in allowed_missing][:5]
    return model.to(dtype).eval()


def build_ours(state_dict, prefix: str, layers: int, dtype: torch.dtype, mask_mode: str):
    modules = []
    for index in range(layers):
        layer = XLMRobertaEncoderLayerForiOS(
            1024,
            16,
            4096,
            layer_norm_eps=1e-5,
            gelu_variant="reauthored",
            mask_mode=mask_mode,
            attention_mode="bidi_tiled",
            query_tile_size=256,
        ).to(dtype)
        layer.load_hf_state_dict(state_dict, f"{prefix}encoder.layer.{index}.")
        modules.append(layer.eval())
    return modules


def extended_mask(batch: int, seq: int, valid: int, dtype: torch.dtype) -> torch.Tensor:
    mask = torch.zeros(batch, 1, seq, seq, dtype=dtype)
    mask[:, :, :, valid:] = torch.finfo(dtype).min
    return mask


def run_case(state_dict, prefix: str, layers: int, dtype: torch.dtype, mask_mode: str, seq=1024, valid=896):
    torch.manual_seed(0)
    hf_model = build_hf_layers(state_dict, prefix, layers, dtype)
    ours = build_ours(state_dict, prefix, layers, dtype, mask_mode)
    hidden = torch.randn(1, seq, 1024, dtype=dtype)
    int_mask = torch.ones(1, seq, dtype=torch.int32)
    int_mask[:, valid:] = 0
    ext = extended_mask(1, seq, valid, dtype)
    if mask_mode == "additive_f16":
        from coreai_models.models.ios.xlmr_encoder import XLMRobertaMaskForiOS

        layer_mask = XLMRobertaMaskForiOS().to(dtype)(int_mask)
    else:
        layer_mask = int_mask
    with torch.no_grad():
        x_hf = hidden
        for index in range(layers):
            x_hf = hf_model.encoder.layer[index](x_hf, attention_mask=ext)
        x_ours = hidden.permute(0, 2, 1).unsqueeze(2)
        for layer in ours:
            x_ours = layer(x_ours, layer_mask)
        x_ours = x_ours.squeeze(2).permute(0, 2, 1)
    metrics_all = psnr_cos(x_hf, x_ours)
    metrics_valid = psnr_cos(x_hf[:, :valid], x_ours[:, :valid])
    return {"all": metrics_all, "valid": metrics_valid}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--valid", type=int, default=896)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "qb_parity_report.json")
    args = parser.parse_args()

    state_dict = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    prefix = checkpoint_prefix(state_dict)
    report = {"checkpoint": str(args.checkpoint), "prefix": prefix, "seq": args.seq, "valid": args.valid, "cases": {}}
    for layers in (1, 4):
        for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
            for mask_mode in ("int32", "additive_f16"):
                key = f"layers{layers}_{dtype_name}_{mask_mode}"
                print(f"[case] {key}", flush=True)
                report["cases"][key] = run_case(
                    state_dict, prefix, layers, dtype, mask_mode, args.seq, args.valid
                )
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
