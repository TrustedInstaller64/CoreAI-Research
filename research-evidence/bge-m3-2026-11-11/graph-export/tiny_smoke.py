#!/usr/bin/env python3
"""#17 tiny XLM-R export smoke test (no full BGE-M3 weights).

Stages, all sequential:

1. tiny fp32 torch.export + ``cast_to_16_bit_precision`` node accounting;
2. fp16 asset save + summary descriptor (inputs/outputs/storage_types/op dist);
3. OS Core AI runtime round trip (``run_compare_coreai``-style), compared to
   the torch fp16 model with PSNR / max-abs / NaN checks;
4. LayerNorm eps=1e-5 near-subnormal, non-constant variance sweep on device,
   compared to fp32 references with eps=1e-5 and eps=0.

Usage:
    USE_OS_COREAI=1 PYTHONPATH=python/src ../deployment/qwen3-0.6b/venv/bin/python \
        research-evidence/bge-m3-2026-11-11/graph-export/tiny_smoke.py \
        --output-dir research-evidence/bge-m3-2026-11-11/graph-export

This script never downloads weights and never builds the 24x8192 graph.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import resource
import tempfile
import time
from collections import Counter
from pathlib import Path

import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, NDArray, SpecializationOptions
from coreai_opt.casting import cast_to_16_bit_precision
from coreai_torch import TorchConverter
from transformers import XLMRobertaConfig, XLMRobertaModel

from coreai_models.export.mlir_ops import (
    register_custom_torch_lowering,
    remove_functionalization,
)
from coreai_models.models.ios.xlmr_encoder import (
    LayerNormReauthored,
    XLMRobertaEncoderForiOS,
    position_ids_from_input_ids,
)

FORBIDDEN = ("matmul", "reshape", "unflatten", "tensor_split", "einsum")


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _tiny_config() -> XLMRobertaConfig:
    return XLMRobertaConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )


def _tiny_inputs():
    real = [0, 7, 21, 9, 33, 4, 12, 18, 25, 3, 31, 5, 8, 14, 19, 22, 27, 30, 36, 41, 44, 47, 2]
    input_ids = torch.tensor([real + [1] * (32 - len(real))], dtype=torch.int32)
    attention_mask = input_ids.ne(1).to(torch.int32)
    position_ids = position_ids_from_input_ids(input_ids)
    return input_ids, position_ids, attention_mask


def _unfused_liveness_peak_mb(exported_program) -> float:
    """#8's unfused liveness upper bound: every node output stays live until last use."""
    nodes = list(exported_program.graph.nodes)
    sizes: dict = {}
    for node in nodes:
        value = node.meta.get("val")
        values = value if isinstance(value, (list, tuple)) else [value]
        total = 0
        for tensor in values:
            shape = getattr(tensor, "shape", None)
            if shape is not None:
                numel = 1
                for dim in shape:
                    numel *= int(dim)
                total += numel * getattr(tensor, "element_size", lambda: 2)()
        sizes[node] = total
    last_use: dict = {}
    for index, node in enumerate(nodes):
        for input_node in node.all_input_nodes:
            last_use[input_node] = index
    live = 0
    peak = 0
    for index, node in enumerate(nodes):
        live += sizes.get(node, 0)
        peak = max(peak, live)
        live -= sum(size for other, size in sizes.items() if last_use.get(other) == index)
    return round(peak / 1e6, 1)


def _graph_stats(exported_program) -> dict:
    ops: Counter[str] = Counter()
    dtypes: Counter[str] = Counter()
    max_rank = 0
    forbidden: Counter[str] = Counter()
    for node in exported_program.graph.nodes:
        if node.op == "call_function":
            target = str(node.target)
            ops[target] += 1
            if any(name in target for name in FORBIDDEN):
                forbidden[target] += 1
        value = node.meta.get("val")
        values = value if isinstance(value, (list, tuple)) else [value]
        for tensor in values:
            shape = getattr(tensor, "shape", None)
            if shape is not None:
                max_rank = max(max_rank, len(shape))
            if getattr(tensor, "dtype", None) is not None:
                dtypes[str(tensor.dtype)] += 1
    return {
        "nodes": len(list(exported_program.graph.nodes)),
        "max_rank": max_rank,
        "dtypes": dict(dtypes),
        "forbidden": dict(forbidden),
        "call_function_total": sum(ops.values()),
        "unfused_liveness_peak_mb": _unfused_liveness_peak_mb(exported_program),
    }


def _export_program(model: torch.nn.Module, inputs):
    with torch.no_grad():
        exported = torch.export.export(model, args=inputs)
        raw_nodes = len(list(exported.graph.nodes))
        exported = exported.run_decompositions()
    return exported, raw_nodes


def _to_coreai(exported_program, input_names: list[str]):
    remove_functionalization(exported_program)
    importer = TorchConverter().add_exported_program(
        exported_program,
        input_names=input_names,
    )
    register_custom_torch_lowering(importer)
    return importer.to_coreai()


def _save_and_describe(coreai_program, directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    asset = coreai_program.save_asset(directory)
    summary = AIModelAsset.load(directory).summary(include_statistics=True)
    functions = {}
    for name in summary.function_names:
        functions[name] = {
            "inputs": [list(x) for x in summary.function_inputs(name)],
            "outputs": [list(x) for x in summary.function_outputs(name)],
            "states": [list(x) for x in summary.function_states(name)],
        }
    return {
        "asset": str(asset),
        "functions": functions,
        "storage_types": [list(x) for x in summary.storage_types],
        "operation_distribution": [list(x) for x in summary.operation_distribution],
    }


def _specialization_options(compute: str):
    if not SpecializationOptions.is_supported():
        return None
    if compute == "cpu":
        return SpecializationOptions.cpu_only()
    return SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )


async def _execute_once(
    directory: Path, tensors: list[torch.Tensor], compute: str
) -> dict:
    load_start = time.monotonic()
    async with AIModelAsset.load(directory).executable(
        _specialization_options(compute)
    ) as aimodel:
        load_s = time.monotonic() - load_start
        function = aimodel.load_function("main")
        descriptor = {
            "input_names": list(function.desc.input_names),
            "output_names": list(function.desc.output_names),
            "dir": [name for name in dir(function.desc) if not name.startswith("__")],
        }
        coreai_inputs = {
            name: NDArray(data=tensor.contiguous())
            for name, tensor in zip(function.desc.input_names, tensors, strict=True)
        }
        run_start = time.monotonic()
        outputs = await function(coreai_inputs)
        run_s = time.monotonic() - run_start
        return {
            "load_s": load_s,
            "run_s": run_s,
            "compute": compute,
            "descriptor": descriptor,
            "outputs": {
                name: outputs[name].numpy() for name in function.desc.output_names
            },
        }


async def _run_asset(
    directory: Path,
    tensors: list[torch.Tensor],
    allow_cpu_fallback: bool = False,
) -> dict:
    """Load and execute one asset, retrying transient ANE out-of-memory errors.

    With ``allow_cpu_fallback`` a persistent ANE OOM falls back to an explicit
    CPU specialization; the result is labelled ``cpu_fallback`` so it is never
    reported as ANE execution.
    """
    last_error: Exception | None = None
    for attempt, delay_s in enumerate((0, 10, 30), start=1):
        if delay_s:
            await asyncio.sleep(delay_s)
        try:
            result = await _execute_once(directory, tensors, "neural_engine")
            result["attempt"] = attempt
            return result
        except RuntimeError as error:
            if "no memory" not in str(error):
                raise
            last_error = error
            print(f"[warn] ANE out of memory (attempt {attempt}); retrying", flush=True)
    if allow_cpu_fallback:
        print("[warn] ANE still out of memory; falling back to CPU specialization", flush=True)
        result = await _execute_once(directory, tensors, "cpu")
        result["attempt"] = 4
        result["cpu_fallback_after_ane_oom"] = True
        return result
    assert last_error is not None
    raise last_error


def _metrics(reference: torch.Tensor, actual) -> dict:
    abs_diff = (reference.float() - torch.from_numpy(actual).float()).abs()
    mse = (abs_diff * abs_diff).mean().item()
    return {
        "psnr_db": float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse),
        "max_abs": abs_diff.max().item(),
        "mean_abs": abs_diff.mean().item(),
        "nan": bool(torch.isnan(torch.from_numpy(actual)).any()),
        "inf": bool(torch.isinf(torch.from_numpy(actual)).any()),
    }


async def _stage_runtime(model, inputs) -> dict:
    input_ids, position_ids, attention_mask = inputs
    exported, raw_nodes = _export_program(model, inputs)
    decomp = _graph_stats(exported)
    program = _to_coreai(exported, ["input_ids", "position_ids", "attention_mask"])
    with tempfile.TemporaryDirectory(suffix=".aimodel") as tmpdir:
        directory = Path(tmpdir)
        description = _save_and_describe(program, directory)
        with torch.no_grad():
            reference = model(*inputs)
        runtime = await _run_asset(
            directory, [input_ids, position_ids, attention_mask]
        )
    output_names = list(runtime["outputs"])
    return {
        "raw_nodes": raw_nodes,
        "decomp": decomp,
        "description": description,
        "runtime": {
            "output_names": output_names,
            "compute": runtime["compute"],
            "attempt": runtime["attempt"],
            "oom_retries": runtime["attempt"] - 1,
            "cpu_fallback_after_ane_oom": runtime.get("cpu_fallback_after_ane_oom", False),
            "descriptor": runtime["descriptor"],
            "load_s": runtime["load_s"],
            "run_s": runtime["run_s"],
        },
        "compare": _metrics(reference, runtime["outputs"][output_names[0]]),
        "max_rss_mb": _rss_mb(),
    }


def _ln_case(hidden: int, seq: int, target_var: float):
    """Non-constant channel input with an exact target variance across hidden.

    ``LayerNormReauthored`` normalizes dim=1 of (1, hidden, 1, seq), i.e. the
    channel axis of every token. Each token therefore gets a standardized
    channel pattern scaled to ``sqrt(target_var)``; a per-token offset keeps the
    tokens non-identical without changing their channel variance.
    """
    pattern = torch.linspace(-1.0, 1.0, hidden, dtype=torch.float64)
    pattern = pattern - pattern.mean()
    pattern = pattern / pattern.var(unbiased=False).sqrt()
    offset = torch.linspace(-0.1, 0.1, seq, dtype=torch.float64)
    values = math.sqrt(target_var) * pattern[:, None] + offset[None, :]
    return values.requires_grad_(False)


def _reference_ln(values: torch.Tensor, eps: float) -> torch.Tensor:
    """LayerNorm over channels of a (hidden, seq) tensor.

    ``values`` has one row per hidden channel and one column per sequence
    position, so the normalization/statistics axis is dim=0 (matching
    ``LayerNormReauthored``'s dim=1 on (1, hidden, 1, seq)).
    """
    mean = values.mean(dim=0, keepdim=True)
    centered = values - mean
    var = (centered * centered).mean(dim=0, keepdim=True)
    return centered / torch.sqrt(var + eps)


async def _stage_ln_sweep(hidden: int = 64, seq: int = 32) -> dict:
    layer_norm = LayerNormReauthored(hidden, eps=1e-5).half().eval()
    x_dtype = torch.float16
    x = torch.zeros(1, hidden, 1, seq, dtype=x_dtype)
    exported, raw_nodes = _export_program(layer_norm, (x,))
    program = _to_coreai(exported, ["x"])
    cases = []
    with tempfile.TemporaryDirectory(suffix=".aimodel") as tmpdir:
        directory = Path(tmpdir)
        description = _save_and_describe(program, directory)
        for target_var in (1e-4, 1e-6):
            values = _ln_case(hidden, seq, target_var)
            x = values.to(torch.float16).reshape(1, hidden, 1, seq)
            runtime = await _run_asset(directory, [x], allow_cpu_fallback=True)
            actual = runtime["outputs"][runtime["descriptor"]["output_names"][0]]
            ref_eps = _reference_ln(values, 1e-5).reshape(1, hidden, 1, seq)
            ref_zero = _reference_ln(values, 0.0).reshape(1, hidden, 1, seq)
            cases.append(
                {
                    "target_var": target_var,
                    "actual_channel_var_fp64": values.var(dim=0, unbiased=False).mean().item(),
                    "runtime_compute": runtime["compute"],
                    "cpu_fallback_after_ane_oom": runtime.get(
                        "cpu_fallback_after_ane_oom", False
                    ),
                    "vs_eps1e-5": _metrics(ref_eps, actual),
                    "vs_eps0": _metrics(ref_zero, actual),
                    "nan": bool(torch.isnan(torch.from_numpy(actual)).any()),
                }
            )
    eps_bits = torch.tensor(1e-5, dtype=torch.float16).view(torch.int16).item()
    return {
        "raw_nodes": raw_nodes,
        "description": description,
        "eps_fp16_bits": int(eps_bits) & 0xFFFF,
        "eps_fp16_value": torch.tensor(1e-5, dtype=torch.float16).item(),
        "cases": cases,
        "max_rss_mb": _rss_mb(),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--stage",
        choices=["all", "cast", "main", "ln"],
        default="all",
        help="Run one stage at a time when memory pressure is high.",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "tiny_smoke_report.json"
    report: dict = {}
    if report_path.exists():
        report = json.loads(report_path.read_text())
    report.setdefault("date", "2026-11-11")
    report.setdefault("task", "#17 tiny XLM-R export smoke")
    report.setdefault(
        "environment",
        {
            "torch": torch.__version__,
            "python": __import__("sys").version.split()[0],
            "use_os_coreai": __import__("os").environ.get("USE_OS_COREAI"),
            "device": "Apple M1 (macOS)",
        },
    )
    report.setdefault(
        "architecture",
        {
            "embeddings": (
                "word + position + token_type sum -> permute to BC1S -> "
                "LayerNormReauthored(eps=1e-5); embeddings LN is present"
            ),
            "encoder_layers": (
                "24 x post-LN: x = LN1(x + out_proj(BlockedSDPA(qkv(x)))); "
                "x = LN2(x + fc2(GELU(fc1(x))))"
            ),
            "final_layer_norm": False,
            "cls": "last_hidden_state row 0, then L2 normalize max(norm, 1e-6)",
        },
    )

    def save() -> None:
        report_path.write_text(json.dumps(report, indent=2))

    config = _tiny_config()
    hf_model = XLMRobertaModel(config, add_pooling_layer=False).eval()
    inputs = _tiny_inputs()

    if args.stage in ("all", "cast"):
        print("[stage 1] fp32 export + cast", flush=True)
        model_fp32 = XLMRobertaEncoderForiOS.from_source_model(hf_model).eval()
        exported_fp32, raw_nodes = _export_program(model_fp32, inputs)
        fp32_stats = _graph_stats(exported_fp32)
        cast_program = cast_to_16_bit_precision(exported_fp32)
        cast_stats = _graph_stats(cast_program)
        model_fp16 = XLMRobertaEncoderForiOS.from_source_model(hf_model).half().eval()
        fp16_exported, fp16_raw_nodes = _export_program(model_fp16, inputs)
        fp16_stats = _graph_stats(fp16_exported)
        entrypoint_liveness = {}
        with torch.no_grad():
            hidden = model_fp16.embeddings(inputs[0], inputs[1])
            for name, module, sample_inputs in (
                ("embed", model_fp16.embeddings, (inputs[0], inputs[1])),
                ("layer_00", model_fp16.layers[0], (hidden, inputs[2])),
                ("cls", model_fp16.cls_pooling, (hidden,)),
            ):
                entry_program, entry_raw_nodes = _export_program(module, sample_inputs)
                stats = _graph_stats(entry_program)
                stats["raw_export_nodes"] = entry_raw_nodes
                entrypoint_liveness[name] = stats
        report["cast_segment"] = {
            "raw_export_nodes": raw_nodes,
            "fp32_decomp": fp32_stats,
            "after_cast": cast_stats,
            "fp16_main": {"raw_export_nodes": fp16_raw_nodes, **fp16_stats},
            "entrypoint_liveness": entrypoint_liveness,
            "max_rss_mb": _rss_mb(),
        }
        save()

    if args.stage in ("all", "main"):
        print("[stage 2/3] fp16 asset descriptor + runtime round trip", flush=True)
        model_fp16 = XLMRobertaEncoderForiOS.from_source_model(hf_model).half().eval()
        report["runtime_round_trip"] = await _stage_runtime(model_fp16, inputs)
        save()

    if args.stage in ("all", "ln"):
        print("[stage 4] LayerNorm near-subnormal variance sweep", flush=True)
        report["layer_norm_eps_sweep"] = await _stage_ln_sweep()
        save()

    report.setdefault("failed_ops", [])
    report.setdefault(
        "notes",
        [
            "Tiny config only; no BGE-M3 weights loaded.",
            "No 24-layer / 8192 graph.",
            "Runtime preferred-compute evidence not inspected (no powermetrics/Instruments).",
            (
                "Real-weight feature-variance distribution deferred to #18/#25 "
                "per current no-full-weights scope."
            ),
        ],
    )
    save()

    compact = {
        key: report.get(key)
        for key in ("cast_segment", "runtime_round_trip", "layer_norm_eps_sweep")
        if key in report
    }
    print(json.dumps(compact, indent=2), flush=True)
    print(f"[done] wrote {report_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
