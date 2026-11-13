#!/usr/bin/env python3
"""Does an FP32 layer graph stay fully ANE?

Exports the same Bidi q256 layer twice (fp16 and fp32), cold-loads each with
preferred ANE, and parses the MPSGraph manifest for
fullyPlacedOnANE / noGPUActivity / ANE regions.

Placement only: the layer is not executed (an fp32 SDPA scores tensor at
S=8192 would be 4.3 GB on CPU). Numeric quality of fp32 is a separate run.

Output: ane-compiler/probe/fp32_layer_probe.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROBE = Path(__file__).resolve().parent
sys.path.insert(0, str(PROBE))

import probe_ane as pa  # noqa: E402
from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA  # noqa: E402
from coreai_models.primitives.ios.gelu import gelu_ane  # noqa: E402
from coreai_models.primitives.ios.layer_norm import LayerNormReauthored  # noqa: E402
from ane_full_probe import cold_load, manifest_for  # noqa: E402

pa.ASSETS = PROBE / "fp32_assets"
pa.ASSETS.mkdir(parents=True, exist_ok=True)


class BidiLayer(nn.Module):
    def __init__(self, tile: int = 256) -> None:
        super().__init__()
        self.tile = tile
        self.ln1 = LayerNormReauthored(1024, 1e-5)
        self.ln2 = LayerNormReauthored(1024, 1e-5)
        self.qkv = nn.Conv2d(1024, 3072, 1)
        self.o = nn.Conv2d(1024, 1024, 1)
        self.up = nn.Conv2d(1024, 4096, 1)
        self.down = nn.Conv2d(4096, 1024, 1)
        self.sdpa = BidirectionalSDPA(16, 64, 576)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s = x.shape[3]
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = qkv[:, :1024], qkv[:, 1024:2048], qkv[:, 2048:]
        outs = []
        for start in range(0, s, self.tile):
            outs.append(self.sdpa(q[:, :, :, start:start + self.tile], k, v, mask))
        a = torch.cat(outs, dim=3)
        x = x + self.o(a)
        h = self.ln2(x)
        return x + self.down(gelu_ane(self.up(h)))


def main() -> int:
    torch.manual_seed(0)
    seq = 8192
    report = {"seq": seq, "tile": 256, "runs": []}
    for name, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        model = BidiLayer().eval().to(dtype)
        x = torch.randn(1, 1024, 1, seq, dtype=dtype)
        mask = torch.zeros(1, 1, 1, seq, dtype=dtype)
        mask[..., seq // 2:] = -40000.0
        try:
            path, stats = pa._export_and_convert(
                model, (x, mask), ["hidden_states", "attention_mask"],
                f"bidi_layer_{name}_s{seq}_t256.aimodel")
        except Exception as exc:  # export failure is itself the result
            report["runs"].append({"dtype": name, "export_error": f"{type(exc).__name__}: {exc}"})
            print(f"{name}: export FAILED {type(exc).__name__}: {exc}", flush=True)
            continue
        loaded = None
        load_error = None
        try:
            import asyncio
            loaded = asyncio.run(cold_load(path, "main"))
        except Exception as exc:
            load_error = f"{type(exc).__name__}: {exc}"
        man = manifest_for(path)
        row = {
            "dtype": name,
            "asset": str(path),
            "graph": stats,
            "cold_load": loaded,
            "load_error": load_error,
            "manifest": man,
        }
        report["runs"].append(row)
        print(f"{name}: asset={path.name} nodes={stats.get('nodes')} "
              f"load_s={loaded.get('load_s') if loaded else None} "
              f"fully={man.get('fully')} nogpu={man.get('nogpu')} "
              f"aner_nonempty={man.get('aner_nonempty')} error={load_error}", flush=True)

    out = PROBE / "fp32_layer_probe.json"
    out.write_text(json.dumps(report, indent=1))
    print("evidence:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
