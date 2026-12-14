#!/usr/bin/env python3
"""Run Qwen3-1.7B blocks with different host-side residency policies.

Modes:
  resident - load all four block assets and keep them mapped
  stream   - load one block, run it, drop references, move to the next
             (with optional double-buffer prefetch of the next asset)

This is CPU-only Core AI runtime work. It does not use ANE and does not
claim that dropping an AIModel reference unmaps its weights.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from coreai.runtime import AIModel, NDArray, SpecializationOptions
from safetensors import safe_open
from transformers import AutoTokenizer

import blocks

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


def asset_paths() -> list[Path]:
    paths = [
        MODELS / (
            f"qwen3_1.7b_block{i}_fp16_ctx{blocks.CTX}_q{blocks.QLEN}.aimodel"
        )
        for i in range(blocks.NUM_BLOCKS)
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"missing assets: {missing}")
    return paths


def make_hidden(qlen: int) -> np.ndarray:
    """Compute the embedding output from the official safetensors shard."""
    weight_map = blocks.weight_shards()
    shard = weight_map["model.embed_tokens.weight"]
    with safe_open(
        blocks.MODEL_DIR / shard, framework="pt", device="cpu"
    ) as handle:
        weight = handle.get_tensor("model.embed_tokens.weight").to(blocks.DTYPE)
    tokenizer = AutoTokenizer.from_pretrained(
        blocks.MODEL_DIR, local_files_only=True
    )
    ids = tokenizer(
        "The quick brown fox jumps over the lazy dog.", return_tensors="pt"
    )["input_ids"]
    if ids.shape[1] < qlen:
        repeats = (qlen + ids.shape[1] - 1) // ids.shape[1]
        ids = ids.repeat(1, repeats)
    ids = ids[:, :qlen]
    with torch.no_grad():
        hidden = torch.nn.functional.embedding(ids, weight).unsqueeze(2)
    result = np.ascontiguousarray(hidden.to(torch.float16).numpy())
    print(f"input ids: {ids.tolist()}", flush=True)
    del weight, hidden
    blocks.release_memory()
    return result


def make_inputs(hidden: np.ndarray) -> dict[str, NDArray]:
    qlen = hidden.shape[1]
    from coreai_models.primitives.ios.cache import causal_mask

    mask = causal_mask(blocks.CTX, qlen, 0, dtype=blocks.DTYPE)
    return {
        "transformer_input": NDArray(hidden),
        "position_ids": NDArray(
            np.arange(qlen, dtype=np.int32)[None, :]
        ),
        "in_step": NDArray(np.zeros((1,), dtype=np.int32)),
        "causal_mask": NDArray(
            np.ascontiguousarray(mask.numpy())
        ),
    }


def make_state(function) -> dict[str, NDArray]:
    state = {}
    for name in function.desc.state_names:
        descriptor = function.desc.state_descriptor(name)
        shape = tuple(int(x) for x in descriptor.shape)
        state[name] = NDArray(
            np.zeros(shape, dtype=np.dtype(str(descriptor.dtype)))
        )
    return state


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


async def run_resident(
    paths: list[Path], hidden: np.ndarray, *, repeat: int = 1
) -> None:
    options = SpecializationOptions.cpu_only()
    models = []
    functions = []
    for index, path in enumerate(paths):
        blocks.summarize(f"resident:before-load-{index}")
        started = time.time()
        model = await AIModel.load(path, specialization_options=options)
        functions.append(model.load_function(f"block{index}"))
        models.append(model)
        print(
            f"resident: block{index} load={time.time()-started:.2f}s "
            f"functions={model.function_names}",
            flush=True,
        )
        blocks.summarize(f"resident:after-load-{index}")

    for pass_index in range(repeat):
        current = hidden
        pass_started = time.time()
        for index, function in enumerate(functions):
            state = make_state(function)
            inputs = make_inputs(current)
            started = time.time()
            output = await function(inputs, state=state)
            current = output["hidden_states"].numpy().copy()
            print(
                f"resident: pass{pass_index} block{index} "
                f"run={time.time()-started:.3f}s out={tuple(current.shape)}",
                flush=True,
            )
            blocks.summarize(f"resident:pass{pass_index}:after-run-{index}")
            del output, inputs, state
        print(
            f"resident: pass{pass_index} wall={time.time()-pass_started:.2f}s "
            f"digest={digest(current)}",
            flush=True,
        )

    del current, functions, models
    blocks.release_memory()
    blocks.summarize("resident:released")


async def prewarm(path: Path, index: int, template: np.ndarray, options):
    """Load and execute a block once so the next real call is warm."""
    model = await AIModel.load(path, specialization_options=options)
    function = model.load_function(f"block{index}")
    state = make_state(function)
    dummy = make_inputs(np.zeros_like(template))
    output = await function(dummy, state=state)
    del output, dummy, state
    return model, function


async def run_stream(
    paths: list[Path], hidden: np.ndarray, *, prefetch: bool, warmup: bool
) -> None:
    options = SpecializationOptions.cpu_only()
    current = hidden
    pending = None
    next_model = None
    next_function = None
    started_run = time.time()

    for index, path in enumerate(paths):
        if next_model is not None:
            model = next_model
            function = next_function
            next_model = None
            next_function = None
            load_time = 0.0
            prefetched = True
        else:
            blocks.summarize(f"stream:before-load-{index}")
            started = time.time()
            model = await AIModel.load(path, specialization_options=options)
            load_time = time.time() - started
            function = model.load_function(f"block{index}")
            prefetched = False

        print(
            f"stream: block{index} load={load_time:.2f}s "
            f"prefetched={prefetched}",
            flush=True,
        )
        blocks.summarize(f"stream:after-load-{index}")

        if prefetch and index + 1 < len(paths):
            if warmup:
                pending = asyncio.create_task(
                    prewarm(paths[index + 1], index + 1, hidden, options)
                )
            else:
                pending = asyncio.create_task(
                    AIModel.load(paths[index + 1], specialization_options=options)
                )

        state = make_state(function)
        inputs = make_inputs(current)
        started = time.time()
        output = await function(inputs, state=state)
        current = output["hidden_states"].numpy().copy()
        print(
            f"stream: block{index} run={time.time()-started:.3f}s "
            f"out={tuple(current.shape)}",
            flush=True,
        )
        del output, inputs, state, function, model
        blocks.release_memory()
        blocks.summarize(f"stream:after-drop-{index}")

        if pending is not None:
            started = time.time()
            if warmup:
                next_model, next_function = await pending
            else:
                next_model = await pending
            pending = None
            print(
                f"stream: prefetch block{index + 1} "
                f"wait={time.time()-started:.2f}s warmup={warmup}",
                flush=True,
            )

    print(f"stream: final digest={digest(current)}", flush=True)
    del current, next_model
    blocks.release_memory()
    blocks.summarize("stream:released")
    print(f"stream: total wall={time.time()-started_run:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["resident", "stream"], required=True)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--warmup", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--qlen", type=int, default=blocks.QLEN)
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    hidden = make_hidden(args.qlen)
    print(f"hidden {hidden.shape} {hidden.dtype}", flush=True)
    blocks.summarize("inputs-ready")
    paths = asset_paths()
    if args.mode == "resident":
        asyncio.run(run_resident(paths, hidden, repeat=max(1, args.repeat)))
    else:
        asyncio.run(
            run_stream(
                paths,
                hidden,
                prefetch=args.prefetch,
                warmup=args.warmup and args.prefetch,
            )
        )


if __name__ == "__main__":
    main()
