#!/usr/bin/env python3
"""Attribute the per-layer asset-vs-HF difference to the GELU variant.

For each probe layer, the asset's own layer input is fed to the HF layer twice:
once with exact erf GELU (HF reference math) and once with the sigmoid/tanh
GELU used by coreai_models.primitives.ios.gelu (`gelu_variant="reauthored"`).
Both outputs are compared to the asset's layer output. A jump in agreement for
the tanh variant bounds the GELU contribution.

The remaining agreement (~57-60 dB) is the fp16 implementation difference of
LN / softmax / residual arithmetic, which cannot be isolated without exporting
sub-layer probes.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/attribute_layer_impl.py \
    --model-dir downloads/bge-m3/model \
    --layer-dumps research-evidence/bge-m3-2026-11-11/parity/results/layer_dumps \
    --out research-evidence/bge-m3-2026-11-11/parity/results/layer_dumps/layer_impl_variants.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ref-impl"))

from bge_m3_ref import (  # noqa: E402
    BgeM3RefModel,
    RefConfig,
    build_additive_attention_mask,
    functional_attention,
)

PROBE_LAYERS = [0, 1, 5, 10, 11, 12, 13, 18, 23]


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    coeff = torch.tensor(2.0 * math.sqrt(2.0 / math.pi), dtype=x.dtype)
    cubic = torch.tensor(0.044715, dtype=x.dtype)
    return x * torch.sigmoid(coeff * (x + cubic * x * x * x))


def functional_layer(layer, x, heads, mask, gelu_fn):
    attn = functional_attention(layer.attention.self, x, heads, mask)
    attn = layer.attention.output.dense(attn)
    y = layer.attention.output.LayerNorm(attn + x)
    inter = layer.output.dense(gelu_fn(layer.intermediate.dense(y)))
    return layer.output.LayerNorm(inter + y)


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    d = a - b
    mse = float(np.mean(d * d))
    psnr = float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    cos = np.divide(num, den, out=np.ones_like(num), where=den > 0)
    return {"psnr_db": psnr, "cos_mean": float(cos.mean()),
            "cos_min": float(cos.min()), "max_abs": float(np.abs(d).max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layer-dumps", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dtype = torch.float16
    model_dir = Path(args.model_dir).expanduser().resolve()
    cfg = RefConfig.from_json(model_dir / "config.json")
    model = BgeM3RefModel(cfg).to(dtype)
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu",
                       mmap=True, weights_only=True)
    model.load_state_dict(state, strict=False)
    del state
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    base = Path(args.layer_dumps)
    mask = torch.ones(1, 512, dtype=torch.long)

    def load(path: Path) -> np.ndarray:
        return np.fromfile(path, dtype=np.float16).reshape(1, 512, 1024).astype(np.float32)

    rows = []
    with torch.inference_mode():
        for idx in PROBE_LAYERS:
            prev = "emb" if idx == 0 else f"layer_{idx - 1:02d}"
            x = torch.from_numpy(load(base / "asset" / f"{prev}_zh_long.f16")).to(dtype)
            asset_out = load(base / "asset" / f"layer_{idx:02d}_zh_long.f16")
            additive = build_additive_attention_mask(mask, x.dtype)
            layer = model.encoder.layer[idx]
            exact = functional_layer(layer, x, cfg.num_attention_heads, additive, F.gelu)
            tanh = functional_layer(layer, x, cfg.num_attention_heads, additive, gelu_tanh)
            exact, tanh = exact.float().numpy(), tanh.float().numpy()
            row = {
                "layer": idx,
                "exact_vs_asset": metrics(exact, asset_out),
                "tanh_vs_asset": metrics(tanh, asset_out),
                "exact_vs_tanh": metrics(exact, tanh),
            }
            rows.append(row)
            print(f"L{idx:02d} exact={row['exact_vs_asset']['psnr_db']:.2f}dB "
                  f"tanh={row['tanh_vs_asset']['psnr_db']:.2f}dB "
                  f"exact_vs_tanh={row['exact_vs_tanh']['psnr_db']:.2f}dB", flush=True)

    report = {
        "spec": "Per-layer attribution of asset-vs-HF difference using the asset's own layer input",
        "sample": "zh_long",
        "note": ("GELU variant jump bounds the GELU contribution; the remaining "
                 "~57-60 dB is LN/softmax/residual fp16 implementation difference."),
        "rows": rows,
    }
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=1))
    print("evidence:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
