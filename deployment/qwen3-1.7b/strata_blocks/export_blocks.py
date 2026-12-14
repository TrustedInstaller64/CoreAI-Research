#!/usr/bin/env python3
"""Export Qwen3-1.7B decoder blocks as separate Core AI assets.

One asset per block is intentional: the host can load only the blocks it
needs instead of mapping the whole 3.4 GB model at once.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from coreai_torch import TorchConverter

from coreai_models.export.mlir_ops import (
    register_custom_torch_lowering,
    remove_functionalization,
)

import blocks

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


def export_one(block_index: int, config, weight_map) -> Path:
    start = block_index * blocks.BLOCK_LAYERS
    end = start + blocks.BLOCK_LAYERS
    if end > config.num_hidden_layers:
        raise SystemExit(f"block {block_index} exceeds {config.num_hidden_layers} layers")
    apply_norm = end == config.num_hidden_layers
    asset = MODELS / (
        f"qwen3_1.7b_block{block_index}_fp16_ctx{blocks.CTX}_q{blocks.QLEN}.aimodel"
    )
    if asset.exists():
        print(f"skip block{block_index}: {asset} exists", flush=True)
        return asset

    blocks.summarize(f"block{block_index}:start")
    t0 = time.time()
    block = blocks.Qwen3Block(config, apply_norm=apply_norm).to(blocks.DTYPE).eval()
    blocks.load_block_weights(
        block, start, end, copy_norm=apply_norm, weight_map=weight_map
    )
    params = sum(p.numel() for p in block.parameters())
    print(
        f"block{block_index}: layers {start}..{end - 1}, "
        f"params={params:,}, norm={apply_norm}, load={time.time()-t0:.1f}s",
        flush=True,
    )
    blocks.summarize(f"block{block_index}:weights")

    decomp_table = torch.export.default_decompositions()
    for op in (torch.ops.aten.silu.default, torch.ops.aten.silu.out):
        try:
            decomp_table.pop(op)
        except KeyError:
            pass

    sample = blocks.make_sample(config)
    t0 = time.time()
    with torch.no_grad():
        program = torch.export.export(block, args=(), kwargs=sample)
        program = program.run_decompositions(decomp_table)
        remove_functionalization(program)
    print(f"block{block_index}: torch.export {time.time()-t0:.1f}s", flush=True)
    blocks.summarize(f"block{block_index}:export")

    t0 = time.time()
    converter = TorchConverter()
    register_custom_torch_lowering(converter)
    converter.add_exported_program(
        program,
        input_names=blocks.INPUT_NAMES,
        state_names=blocks.STATE_NAMES,
        output_names=blocks.OUTPUT_NAMES,
        entrypoint_name=f"block{block_index}",
    )
    coreai_program = converter.to_coreai()
    print(f"block{block_index}: convert {time.time()-t0:.1f}s", flush=True)
    blocks.summarize(f"block{block_index}:convert")

    t0 = time.time()
    coreai_program.save_asset(asset)
    saved_bytes = sum(
        path.stat().st_size for path in asset.rglob("*") if path.is_file()
    )
    print(
        f"block{block_index}: saved {asset} "
        f"({saved_bytes:,} bytes, {time.time()-t0:.1f}s)",
        flush=True,
    )

    del coreai_program, converter, program, sample, block
    blocks.release_memory()
    blocks.summarize(f"block{block_index}:released")
    return asset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--block",
        type=int,
        default=None,
        help="Export one block index (0..3); default exports all missing blocks",
    )
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    MODELS.mkdir(parents=True, exist_ok=True)
    config = blocks.load_config()
    weight_map = blocks.weight_shards()
    indices = [args.block] if args.block is not None else range(blocks.NUM_BLOCKS)
    if args.block is not None and not 0 <= args.block < blocks.NUM_BLOCKS:
        raise SystemExit("block index out of range")
    total = time.time()
    for index in indices:
        export_one(index, config, weight_map)
    print(f"done in {time.time()-total:.1f}s", flush=True)


if __name__ == "__main__":
    main()
