#!/usr/bin/env python3
"""Evidence capture for the LayerNorm eps=1e-5 fp16 probe (Task #8 follow-up).

Reuses the already-specialized tiny fp16 LN+GELU asset
(assets/norms_s256_const_eps1e-05.aimodel); no model download, no large graph.

Inputs vary across the channel axis (the LayerNorm normalization axis) by a
tiny amplitude around 1.0, giving channel variances 1.0 / 1e-2 / 1e-4 / 1e-6.
Each runtime output is compared with fp32 references computed with eps=1e-5 and
eps=0.0. This distinguishes "eps effective" from "eps flushed to zero", which a
constant input cannot.

Set USE_OS_COREAI=1. Writes ln_eps_sweep.log (stdout), ln_eps_sweep.json
(summary), ln_eps_sweep.npz (raw outputs/references).
"""

from __future__ import annotations

import asyncio
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROBE = Path(__file__).resolve().parent
ASSET = PROBE / "assets" / "norms_s256_const_eps1e-05.aimodel"
sys.path.insert(0, "/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src")

from coreai_models.primitives.ios.gelu import gelu_ane  # noqa: E402
from coreai_models.primitives.ios.layer_norm import LayerNormReauthored  # noqa: E402
from coreai.runtime import (  # noqa: E402
    AIModel,
    ComputeUnitKind,
    NDArray,
    SpecializationOptions,
)

SEQ = 256
DIM = 1024
TARGET_VARS = [1.0, 1e-2, 1e-4, 1e-6]
EPS = 1e-5


class NormsWrap(torch.nn.Module):
    """Same graph as task #8 stage_norms: LayerNormReauthored -> gelu_ane."""

    def __init__(self, eps: float) -> None:
        super().__init__()
        self.ln = LayerNormReauthored(DIM, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gelu_ane(self.ln(x))


def make_input(amplitude: float) -> torch.Tensor:
    x = torch.ones(1, DIM, 1, SEQ, dtype=torch.float16)
    x[:, 1::2, :, :] = 1.0 + amplitude
    x[:, 0::2, :, :] = 1.0 - amplitude
    return x


def channel_var(x: torch.Tensor) -> float:
    rows = x.float().transpose(1, 3).reshape(-1, DIM)
    return float(rows.var(unbiased=False, dim=1).mean())


def errs(y: np.ndarray, ref: torch.Tensor) -> dict:
    d = np.abs(y.astype(np.float32) - ref.numpy().astype(np.float32))
    return {
        "max_abs_err": float(d.max()),
        "rmse": float(np.sqrt(np.mean(d * d))),
    }


async def main() -> None:
    eps16 = torch.tensor(EPS, dtype=torch.float16)
    eps_bits = int(eps16.view(torch.int16).item()) & 0xFFFF
    preferred = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    model = await AIModel.load(ASSET, preferred)
    fn = model.load_function("main")

    summary: dict = {
        "asset": str(ASSET),
        "device": "Apple M1 / macOS 27.0.1",
        "runtime": "OS Core AI runtime (USE_OS_COREAI=1), preferred Neural Engine",
        "eps": EPS,
        "eps_fp16_bits_hex": f"0x{eps_bits:04x}",
        "eps_fp16_bits_int": eps_bits,
        "eps_fp16_float": float(eps16.float().item()),
        "eps_fp16_subnormal": bool(0 < abs(float(eps16.float().item())) < 2**-14),
        "eps_fp32_float": float(np.float32(EPS)),
        "params_dtype": {k: str(v.dtype) for k, v in NormsWrap(EPS).to(torch.float16).state_dict().items()},
        "cases": [],
    }
    raw: dict[str, np.ndarray] = {}

    for target in TARGET_VARS:
        amp = float(target) ** 0.5
        x = make_input(amp)
        with torch.no_grad():
            ref1 = copy.deepcopy(NormsWrap(EPS)).float()(x.float())
            ref0 = copy.deepcopy(NormsWrap(0.0)).float()(x.float())
        out = await fn({"x": NDArray(x.numpy())})
        y = out["out"].numpy()

        case = {
            "target_var": target,
            "amplitude": amp,
            "actual_channel_var_fp32": channel_var(x),
            "runtime_abs_mean": float(np.abs(y).mean()),
            "runtime_abs_max": float(np.abs(y).max()),
            "ref_eps1e-5_abs_mean": float(ref1.abs().mean()),
            "ref_eps0_abs_mean": float(ref0.abs().mean()),
            "vs_fp32_eps1e-5": errs(y, ref1),
            "vs_fp32_eps0": errs(y, ref0),
            "runtime_has_nan_or_inf": bool(~np.isfinite(y).all()),
            "ref_eps1e-5_has_nan_or_inf": bool(~torch.isfinite(ref1).all()),
            "ref_eps0_has_nan_or_inf": bool(~torch.isfinite(ref0).all()),
        }
        summary["cases"].append(case)
        tag = f"var_{target:g}".replace(".", "p").replace("-", "m")
        raw[f"{tag}_runtime"] = y
        raw[f"{tag}_ref_eps1e-5"] = ref1.numpy()
        raw[f"{tag}_ref_eps0"] = ref0.numpy()

    (PROBE / "ln_eps_sweep.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    np.savez_compressed(PROBE / "ln_eps_sweep.npz", **raw)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nSaved: ln_eps_sweep.json, ln_eps_sweep.npz")


if __name__ == "__main__":
    asyncio.run(main())
