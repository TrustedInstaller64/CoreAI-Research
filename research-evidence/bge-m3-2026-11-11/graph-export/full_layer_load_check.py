#!/usr/bin/env python3
"""#18: single full-size layer, preferred-ANE specialization only (no inference).

Compares the frozen int32 mask boundary with the additive_f16 elimination path.
Run once per mask mode; the F32 I/O warning count is read from the captured log.
"""

import asyncio
import json
import resource
import sys
import tempfile
import time
from pathlib import Path

import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions
from coreai_torch import TorchConverter, get_decomp_table

from coreai_models.models.ios.xlmr_encoder import (
    XLMRobertaEncoderLayerForiOS,
    XLMRobertaMaskForiOS,
)


def rss() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


async def main(mask_mode: str) -> None:
    if mask_mode not in ("int32", "additive_f16"):
        raise SystemExit("usage: full_layer_load_check.py [int32|additive_f16]")
    layer = XLMRobertaEncoderLayerForiOS(
        1024, 16, 4096, block_size=1024, gelu_variant="reauthored", mask_mode=mask_mode
    ).half().eval()
    hidden = torch.zeros(1, 1024, 1, 8192, dtype=torch.float16)
    int_mask = torch.ones(1, 8192, dtype=torch.int32)
    if mask_mode == "additive_f16":
        mask_module = XLMRobertaMaskForiOS().half().eval()
        with torch.no_grad():
            layer_mask = mask_module(int_mask)
    else:
        layer_mask = int_mask

    with torch.no_grad():
        ep = torch.export.export(layer, args=(hidden, layer_mask)).run_decompositions(
            get_decomp_table()
        )
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE).add_exported_program(
        ep,
        input_names=["hidden_states", "attention_mask"],
        entrypoint_name="main",
        output_names=["hidden_states"],
    )
    prog = conv.to_coreai()
    result = {
        "mask_mode": mask_mode,
        "rss_before_load_mb": rss(),
        "specialization_supported": SpecializationOptions.is_supported(),
    }
    with tempfile.TemporaryDirectory(suffix=".aimodel") as td:
        path = Path(td)
        prog.save_asset(path)
        opts = SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine()
        )
        t0 = time.monotonic()
        try:
            async with AIModelAsset.load(path).executable(opts) as model:
                fn = model.load_function("main")
                result.update(
                    {
                        "load_ok": True,
                        "load_s": round(time.monotonic() - t0, 3),
                        "inputs": list(fn.desc.input_names),
                        "outputs": list(fn.desc.output_names),
                        "preferred": str(opts.preferred_compute_unit_kind),
                        "allowed": [str(k) for k in opts.allowed_compute_unit_kinds],
                    }
                )
                # Deliberately DO NOT call fn: no 8192 inference.
        except Exception as error:
            result.update(
                {
                    "load_ok": False,
                    "error": f"{type(error).__name__}: {error}",
                    "load_s": round(time.monotonic() - t0, 3),
                }
            )
    result["rss_after_mb"] = rss()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "int32"))
