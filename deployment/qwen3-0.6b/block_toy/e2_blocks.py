#!/usr/bin/env python3
"""E2: export two Qwen3 blocks to Core AI and run them with the Python runtime.

CPU-only specialization for the first proof. No ANE, no model download, no
llm-server. The asset contains two entrypoints, block0 and block1, sharing the
same key_cache/value_cache state names but using separate state buffers.
"""

from __future__ import annotations

import asyncio
import copy
import gc
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, Qwen3Config

from coreai.runtime import AIModel, NDArray, SpecializationOptions
from coreai_torch import TorchConverter

from coreai_models.export.mlir_ops import (
    register_custom_torch_lowering,
    remove_functionalization,
)

from parity import (
    CTX,
    DTYPE,
    MODEL_DIR,
    QLEN,
    SPLIT,
    Qwen3Block,
    _copy_layers,
)

INPUT_NAMES = ["transformer_input", "position_ids", "in_step", "causal_mask"]
STATE_NAMES = ["key_cache", "value_cache"]
OUTPUT_NAMES = ["hidden_states"]
ASSET = Path(__file__).resolve().parent / os.environ.get("ASSET_NAME", "qwen3_blocks.aimodel")


def _build_blocks() -> tuple[Qwen3Block, Qwen3Block, torch.nn.Module]:
    base_cfg = Qwen3Config.from_pretrained(MODEL_DIR)
    block_cfg = copy.deepcopy(base_cfg)
    block_cfg.num_hidden_layers = SPLIT
    block_cfg.max_position_embeddings = CTX
    block0 = Qwen3Block(block_cfg, apply_norm=False)
    block1 = Qwen3Block(block_cfg, apply_norm=True)
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=DTYPE, local_files_only=True
    ).eval()
    _copy_layers(hf, block0, 0, SPLIT, copy_norm=False)
    _copy_layers(hf, block1, SPLIT, SPLIT * 2, copy_norm=True)
    block0.to(DTYPE).eval()
    block1.to(DTYPE).eval()
    return block0, block1, hf


def _reference_inputs(
    block0: Qwen3Block, hf: torch.nn.Module
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    del block0
    input_ids = torch.tensor(
        [[785, 3974, 13876, 38835, 34208, 916, 279, 15678]],
        dtype=torch.long,
    )
    with torch.inference_mode():
        hidden = hf.model.embed_tokens(input_ids).unsqueeze(2).to(DTYPE)
    position_ids = torch.arange(QLEN, dtype=torch.int32).unsqueeze(0)
    in_step = torch.zeros(1, dtype=torch.int32)
    from coreai_models.primitives.ios.cache import causal_mask

    mask = causal_mask(CTX, QLEN, 0, dtype=DTYPE)
    return (
        {
            "transformer_input": hidden,
            "position_ids": position_ids,
            "in_step": in_step,
            "causal_mask": mask,
        },
        {"key_cache": torch.zeros((SPLIT, 1, 1024, 1, CTX), dtype=DTYPE),
         "value_cache": torch.zeros((SPLIT, 1, 1024, 1, CTX), dtype=DTYPE)},
        {"key_cache": torch.zeros((SPLIT, 1, 1024, 1, CTX), dtype=DTYPE),
         "value_cache": torch.zeros((SPLIT, 1, 1024, 1, CTX), dtype=DTYPE)},
    )


def _export_sample(refs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "hidden": refs["transformer_input"],
        "position_ids": refs["position_ids"],
        "in_step": refs["in_step"],
        "mask": refs["causal_mask"],
        "key_cache": torch.zeros((SPLIT, 1, 1024, 1, CTX), dtype=DTYPE),
        "value_cache": torch.zeros((SPLIT, 1, 1024, 1, CTX), dtype=DTYPE),
    }


def _export(block0: Qwen3Block, block1: Qwen3Block, refs: dict[str, torch.Tensor]) -> None:
    decomp_table = torch.export.default_decompositions()
    for op in (torch.ops.aten.silu.default, torch.ops.aten.silu.out):
        try:
            decomp_table.pop(op)
        except KeyError:
            pass

    def trace(module: torch.nn.Module, sample: dict[str, torch.Tensor]) -> torch.export.ExportedProgram:
        program = torch.export.export(module, args=(), kwargs=sample)
        program = program.run_decompositions(decomp_table)
        remove_functionalization(program)
        return program

    sample = _export_sample(refs)
    with torch.no_grad():
        ep0 = trace(block0, sample)
        ep1 = trace(block1, sample)

    converter = TorchConverter()
    register_custom_torch_lowering(converter)
    for name, ep in (("block0", ep0), ("block1", ep1)):
        converter.add_exported_program(
            ep,
            input_names=INPUT_NAMES,
            state_names=STATE_NAMES,
            output_names=OUTPUT_NAMES,
            entrypoint_name=name,
        )
    program = converter.to_coreai()
    if ASSET.exists():
        raise SystemExit(f"refusing to overwrite existing asset: {ASSET}")
    program.save_asset(ASSET)
    print(f"saved {ASSET}")


def _np(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(DTYPE).cpu().numpy())


def _state_from_desc(fn, name: str) -> NDArray:
    desc = fn.desc.state_descriptor(name)
    shape = tuple(int(x) for x in desc.shape)
    dtype = np.dtype(str(desc.dtype))
    print(f"state {name}: shape={shape} dtype={dtype}")
    return NDArray(np.zeros(shape, dtype=dtype))


async def _run(asset: Path, refs: dict[str, torch.Tensor], ref_out0: torch.Tensor, ref_out1: torch.Tensor) -> None:
    options = SpecializationOptions.cpu_only()
    t0 = time.time()
    model = await AIModel.load(asset, specialization_options=options)
    print(f"runtime loaded in {time.time() - t0:.1f}s")
    print(f"functions: {model.function_names}")
    f0 = model.load_function("block0")
    f1 = model.load_function("block1")
    s0 = {name: _state_from_desc(f0, name) for name in f0.desc.state_names}
    s1 = {name: _state_from_desc(f1, name) for name in f1.desc.state_names}

    inputs0 = {
        "transformer_input": NDArray(_np(refs["transformer_input"])),
        "position_ids": NDArray(refs["position_ids"].numpy()),
        "in_step": NDArray(refs["in_step"].numpy()),
        "causal_mask": NDArray(_np(refs["causal_mask"])),
    }
    out0 = await f0(inputs0, state=s0)
    h0 = out0["hidden_states"].numpy().copy()
    inputs1 = dict(inputs0)
    inputs1["transformer_input"] = NDArray(np.ascontiguousarray(h0))
    out1 = await f1(inputs1, state=s1)
    h1 = out1["hidden_states"].numpy().copy()

    for name, actual, expected in (("block0", h0, ref_out0), ("block1", h1, ref_out1)):
        a = actual.astype(np.float32)
        e = expected.detach().to(torch.float32).cpu().numpy().squeeze(2)
        diff = np.abs(a.squeeze(2) - e)
        print(f"[{name}] runtime max_abs={diff.max():.6g} mean_abs={diff.mean():.6g}")
    del f0, f1, model
    gc.collect()


def main() -> None:
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    block0, block1, hf = _build_blocks()
    refs, state0, state1 = _reference_inputs(block0, hf)
    del hf

    with torch.inference_mode():
        h = refs["transformer_input"]
        pos = refs["position_ids"]
        step = refs["in_step"]
        mask = refs["causal_mask"]
        ref_out0 = block0(h, pos, step, mask, state0["key_cache"], state0["value_cache"])
        ref_out1 = block1(ref_out0, pos, step, mask, state1["key_cache"], state1["value_cache"])
    print(f"torch ref shapes: {tuple(ref_out0.shape)} -> {tuple(ref_out1.shape)}")

    _export(block0, block1, refs)
    asyncio.run(_run(ASSET, refs, ref_out0, ref_out1))


if __name__ == "__main__":
    main()
