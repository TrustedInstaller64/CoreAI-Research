# Copyright 2026 Apple Inc.
#
# Use of this source code is governed by a BSD-3-clause license that can
# be found in the LICENSE file or at https://opensource.org/licenses/BSD-3-Clause

# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "coreai-core==1.0.0b3",
#     "coreai-opt==0.3.0",
#     "coreai-torch==0.4.3",
#     "torch==2.9.0",
#     "transformers==5.12.1",
# ]
# ///

"""Build the BGE-M3 / XLM-R FP16 encoder graph bundle for iOS.

Two modes:

* **Graph probe** (no ``--weights-file``): random weights shared by all 24
  layer entrypoints. Structurally complete but not usable for inference.
  Metadata marks ``weights=random_shared_graph_probe``.
* **Real weights** (``--weights-file downloads/bge-m3/model/pytorch_model.bin``):
  loads the HF checkpoint lazily with ``torch.load(mmap=True)``, casts tensor
  by tensor to FP16, extracts the 250002 x 1024 word table to a separate
  contiguous FP16 buffer (the graph keeps it as an input), and builds 24
  distinct real layer entrypoints. Records the checkpoint SHA-256, per-layer
  weight digests, table SHA-256, and token-type facts in the export report and
  bundle metadata.

Geometry (from the local ``config.json``): 24 layers, hidden 1024, 16 heads,
FFN 4096, vocab 250002, position table 8194, S=8192, BC1S, B_k=1024, fp16.
Entrypoints: ``embed``, ``layer_00..layer_23``, ``cls``; with
``--mask-mode additive_f16`` a separate ``mask`` entrypoint converts the int32
bundle mask to the f16 key-only additive ``(1,S,1,1)`` mask (27 functions).

Usage (deployment venv, repo root):
    USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
        deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
        --weights-file downloads/bge-m3/model/pytorch_model.bin \
        --distinct-layer-weights --mask-mode additive_f16 \
        --output-dir research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16

Inspect the checkpoint without materializing it:
    ... export.py --weights-file ... --verify-weights-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections import Counter
from pathlib import Path

import torch
from coreai.authoring import AIModelAsset
from coreai.runtime import AIModelAssetMetadata
from coreai_torch import TorchConverter, get_decomp_table

from coreai_models.models.ios.xlmr_encoder import (
    XLMRobertaClsPoolingForiOS,
    XLMRobertaEmbeddingsWithTableForiOS,
    XLMRobertaEncoderLayerForiOS,
    XLMRobertaMaskForiOS,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = (
    PROJECT_ROOT
    / "research-evidence/bge-m3-2026-11-11/hf-config/config.json"
)
DEFAULT_OUTPUT = REPO_ROOT / "exports/bge_m3_ane"
DEFAULT_WEIGHTS_FILE = PROJECT_ROOT / "downloads/bge-m3/model/pytorch_model.bin"
WEIGHTS_SOURCE = "BAAI/bge-M3@5617a9f61b028005a4858fdac845db406aefb181"
ALLOWED_EXTRA_PREFIXES = ("pooler.", "roberta.pooler.")


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _human_bytes(count: int) -> str:
    return f"{count} B ({count / 1e9:.3f} GB)"


def _sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(items) -> str:
    """Digest of named tensors: name, dtype, shape, raw bytes (sorted)."""
    digest = hashlib.sha256()
    for name, tensor in sorted(items, key=lambda pair: pair[0]):
        value = tensor.detach().contiguous().cpu()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _module_weight_digest(module: torch.nn.Module) -> dict:
    named = list(module.state_dict().items())
    return {
        "sha256": _tensor_sha256(named),
        "tensors": len(named),
        "numel": int(sum(tensor.numel() for _, tensor in named)),
    }


def _backup_path(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.bak.{stamp}")
    counter = 1
    while backup.exists():
        backup = path.with_name(f"{path.name}.bak.{stamp}.{counter}")
        counter += 1
    path.rename(backup)
    return backup


def _manifest_entries(output_dir: Path) -> list[dict]:
    """Content-addressed files for the bundle manifest.

    Final logs (build, memory monitors, specialization, unified capture) are
    included once a run is complete. JSON reports under ``logs/`` are excluded
    because verification commands rewrite them; the manifest itself, the export
    reports and ``*.partial`` files are also excluded.
    """
    excluded_names = {
        "bundle_manifest.json",
        "export_report.json",
        "export_report.failed.json",
    }
    entries = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(output_dir)
        if relative.as_posix() in excluded_names:
            continue
        if relative.parts and relative.parts[0] == "logs" and path.suffix == ".json":
            continue
        if path.name.startswith("manifest_regen"):
            continue
        if path.name.endswith(".partial"):
            continue
        entries.append(
            {
                "path": relative.as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return entries


def write_bundle_manifest(output_dir: Path, args, weights_info: dict | None) -> tuple[dict, str]:
    entries = _manifest_entries(output_dir)
    manifest = {
        "generated_at_unix": int(time.time()),
        "task": "#19",
        "weights_label": args.weights,
        "weights_source": (
            None
            if weights_info is None
            else {
                "file": weights_info["checkpoint_file"],
                "bytes": weights_info["checkpoint_bytes"],
                "sha256": weights_info["checkpoint_sha256"],
                "repository": weights_info["checkpoint_source"],
            }
        ),
        "files": entries,
        "total_output_bytes": sum(item["bytes"] for item in entries),
        "usable_asset": weights_info is not None,
    }
    manifest_path = output_dir / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest, _sha256_file(manifest_path)


# --------------------------------------------------------------------------------------
# Checkpoint inventory / facts (no tensor data materialized beyond tiny rows)
# --------------------------------------------------------------------------------------
def resolve_checkpoint_prefix(state_dict) -> str:
    for prefix in ("", "roberta."):
        if f"{prefix}encoder.layer.0.attention.self.query.weight" in state_dict:
            return prefix
    raise KeyError(
        "checkpoint has no encoder.layer.0.attention.self.query.weight; "
        "expected an XLMRobertaModel/BGE-M3 state dict"
    )


def expected_checkpoint_keys(root: str, layers: int) -> tuple[list[str], list[str]]:
    embeddings_prefix = f"{root}embeddings."
    expected = list(
        XLMRobertaEmbeddingsWithTableForiOS.hf_state_dict_keys(embeddings_prefix)
    )
    for index in range(layers):
        prefix = f"{root}encoder.layer.{index}."
        expected.extend(XLMRobertaEncoderLayerForiOS.hf_state_dict_keys(prefix))
    allowed_extra = [
        f"{root}{name}" for name in ("pooler.dense.weight", "pooler.dense.bias")
    ]
    return expected, allowed_extra


def verify_weight_inventory(state_dict, root: str, layers: int) -> dict:
    expected, allowed_extra = expected_checkpoint_keys(root, layers)
    all_keys = set(state_dict.keys())
    missing = [key for key in expected if key not in all_keys]
    ignored = [key for key in allowed_extra if key in all_keys]
    unexpected = [
        key
        for key in state_dict.keys()
        if key not in set(expected)
        and key not in set(allowed_extra)
        and not key.startswith(ALLOWED_EXTRA_PREFIXES[0])
        and not key.startswith(ALLOWED_EXTRA_PREFIXES[1])
    ]
    anchors = [
        f"{root}embeddings.word_embeddings.weight",
        f"{root}embeddings.position_embeddings.weight",
        f"{root}embeddings.token_type_embeddings.weight",
        f"{root}embeddings.LayerNorm.weight",
        f"{root}encoder.layer.0.attention.self.query.weight",
        f"{root}encoder.layer.{layers - 1}.output.dense.weight",
    ]
    anchor_shapes = {
        key: [list(state_dict[key].shape), str(state_dict[key].dtype)]
        for key in anchors
        if key in all_keys
    }
    return {
        "prefix": root or "<none>",
        "checkpoint_keys": len(all_keys),
        "expected_keys": len(expected),
        "missing": missing,
        "unexpected": unexpected,
        "ignored_unused": ignored,
        "anchor_shapes": anchor_shapes,
        "complete": not missing and not unexpected,
    }


def checkpoint_facts(state_dict, root: str) -> dict:
    """Small-row facts that pin the risky embedding semantics."""
    embeddings = f"{root}embeddings."

    def tensor(name: str) -> torch.Tensor:
        return state_dict[embeddings + name]

    token_type = tensor("token_type_embeddings.weight")
    token_type_fp16 = token_type.to(torch.float16).contiguous()
    token_type_float = token_type.float()
    position = tensor("position_embeddings.weight")
    word = tensor("word_embeddings.weight")
    return {
        "token_type_shape": list(token_type.shape),
        "token_type_abs_max": float(token_type_float.abs().max().item()),
        "token_type_mean": float(token_type_float.mean().item()),
        "token_type_std": float(token_type_float.std().item()),
        "token_type_sha256_fp16": _tensor_sha256(
            [("token_type_embeddings.weight", token_type_fp16)]
        ),
        "token_type_nonzero": bool(token_type_float.abs().max().item() > 1e-3),
        "position_shape": list(position.shape),
        "position_pad_row1_all_zero": bool(
            torch.count_nonzero(position[1]).item() == 0
        ),
        "position_row0_abs_max": float(position[0].float().abs().max().item()),
        "word_shape": list(word.shape),
        "word_pad_row1_abs_max": float(word[1].float().abs().max().item()),
    }


def write_word_table(
    state_dict,
    key: str,
    out_path: Path,
    *,
    hidden_size: int,
    chunk_rows: int,
) -> dict:
    """Write the word table as contiguous little-endian FP16 (V,1,D).

    Row chunks keep the transient footprint bounded; the checkpoint pages are
    file-backed and reclaimable. The final file appears atomically; on failure
    the ``.partial`` file is deliberately left for diagnosis.
    """
    table = state_dict[key]
    vocab = int(table.shape[0])
    if tuple(table.shape[1:]) != (hidden_size,):
        raise ValueError(f"{key} has shape {tuple(table.shape)}, expected (V,{hidden_size})")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    if partial.exists():
        raise FileExistsError(f"{partial} exists; remove or rename it first")
    digest = hashlib.sha256()
    written = 0
    started = time.monotonic()
    with partial.open("wb") as handle:
        for start in range(0, vocab, chunk_rows):
            end = min(start + chunk_rows, vocab)
            block = table[start:end].to(torch.float16).contiguous()
            data = block.numpy().tobytes()
            handle.write(data)
            digest.update(data)
            written += len(data)
            if start % (chunk_rows * 16) == 0:
                print(
                    f"[table] rows {start}:{end} written={_human_bytes(written)} "
                    f"rss={_rss_mb():.0f} MB",
                    flush=True,
                )
    expected_bytes = vocab * hidden_size * 2
    if written != expected_bytes:
        raise RuntimeError(f"table wrote {written} B, expected {expected_bytes} B")
    partial.replace(out_path)
    return {
        "file": out_path.name,
        "path": str(out_path),
        "bytes": written,
        "sha256": digest.hexdigest(),
        "shape": [vocab, 1, hidden_size],
        "source_shape": list(table.shape),
        "dtype": "float16",
        "layout": "row-major little-endian, (V,1,D)",
        "chunk_rows": chunk_rows,
        "seconds": round(time.monotonic() - started, 2),
    }


# --------------------------------------------------------------------------------------
# Graph stats (unchanged #18 accounting)
# --------------------------------------------------------------------------------------
def _unfused_liveness_peak_mb(exported_program) -> float:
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
        if node.op == "placeholder" and total > 64 * 1024 * 1024:
            total = 0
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


def graph_stats(exported_program) -> dict:
    ops: Counter[str] = Counter()
    dtypes: Counter[str] = Counter()
    max_rank = 0
    forbidden: Counter[str] = Counter()
    for node in exported_program.graph.nodes:
        if node.op == "call_function":
            target = str(node.target)
            ops[target] += 1
            for name in ("matmul", "reshape", "unflatten", "tensor_split", "einsum"):
                if name in target:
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
        "forbidden_ops": dict(forbidden),
        "unfused_liveness_peak_mb": _unfused_liveness_peak_mb(exported_program),
    }


def export_program(module: torch.nn.Module, inputs: tuple[torch.Tensor, ...]):
    with torch.no_grad():
        program = torch.export.export(module, args=inputs)
        raw_nodes = len(list(program.graph.nodes))
        program = program.run_decompositions(get_decomp_table())
    return program, raw_nodes


# --------------------------------------------------------------------------------------
# Metadata
# --------------------------------------------------------------------------------------
def model_attention_contract(args) -> dict:
    """Non-authoritative embedded-metadata mirror.

    The runtime parser source of truth is the bundle ``metadata.json`` contract;
    the embedded fields stay on the legacy ``full_8192`` vocabulary so old
    parsers do not misinterpret a Q-B asset as a different execution contract.
    """
    if args.attention_mode == "bidi_tiled":
        return {"attention_query_mode": "full_8192"}
    return {
        "attention_query_mode": "full_8192",
        "attention_key_block_size": args.block_size,
    }


def attention_contract(args) -> dict:
    """Authoritative sidecar ``metadata.json -> contract`` attention keys."""
    if args.attention_mode == "bidi_tiled":
        mask_layout = (
            "boundary_f16_(1,S,1,1); internal_bidi_(1,1,1,S)"
            if args.mask_mode == "additive_f16"
            else "boundary_int32_(1,S); internal_bidi_(1,1,1,S)"
        )
        return {
            "attention_impl": "bidi_tiled",
            "attention_query_mode": "query_tile",
            "query_tile_size": args.query_tile_size,
            "query_tile_scope": "in_graph",
            "query_tiling": (args.seq + args.query_tile_size - 1)
            // args.query_tile_size,
            "mask_layout": mask_layout,
            "attention_key_block_size": "n.a.",
        }
    return {
        "attention_impl": "blocked_mpsgraph",
        "attention_query_mode": "full_8192",
        "attention_key_block_size": args.block_size,
    }


def build_metadata(
    args, config: dict, weights_info: dict | None
) -> AIModelAssetMetadata:
    metadata = AIModelAssetMetadata()
    metadata.author = "BAAI / BGE-M3"
    metadata.license = "MIT"
    metadata.model_description = (
        "BGE-M3 XLM-R encoder (24 layers, hidden 1024, 8192 context) for iOS. "
        f"Weights: {args.weights}. Source: https://huggingface.co/BAAI/bge-m3"
    )
    metadata.creation_date = int(time.time())
    custom = {
        **{key: str(value) for key, value in model_attention_contract(args).items()},
        "execution_contract": "single_call_full_context",
        "runtime_query_len": str(args.seq),
        "graph_granularity": "per_layer",
        "mask": "key_only_additive_f16",
        "dtype": "fp16",
        "layers": str(args.layers),
        "context_length": str(args.seq),
        "token_type": (
            "constant_row" if weights_info is None else "constant_row_nonzero"
        ),
        "normalize_embeddings": "true",
        "embedding_table": "graph_input",
        "embedding_table_dtype": "float16",
        "mask_input_dtype": "fp16_additive" if args.mask_mode == "additive_f16" else "int32",
        "mask_entrypoint": "mask" if args.mask_mode == "additive_f16" else "none",
        "weights": args.weights,
        "distinct_layer_weights": str(args.distinct_layer_weights).lower(),
        "hidden_size": str(config["hidden_size"]),
        "vocab_size": str(config["vocab_size"]),
        "gelu": args.gelu,
    }
    if weights_info is not None:
        custom.update(
            {
                "weights_sha256": weights_info["checkpoint_sha256"],
                "weights_source": weights_info["checkpoint_source"],
                "word_table_file": weights_info["table"]["file"],
                "word_table_sha256": weights_info["table"]["sha256"],
                "word_table_bytes": str(weights_info["table"]["bytes"]),
                "word_table_shape": "x".join(
                    str(dim) for dim in weights_info["table"]["shape"]
                ),
                "token_type_sha256": weights_info["facts"]["token_type_sha256_fp16"],
                "token_type_abs_max": f"{weights_info['facts']['token_type_abs_max']:.9g}",
            }
        )
    for key, value in custom.items():
        metadata.set_custom(key, value)
    return metadata


def bundle_metadata(
    args, asset_name: str, config: dict, weights_info: dict | None
) -> dict:
    bundle = {
        "metadata_version": "0.2",
        "kind": "embedding",
        "name": "bge_m3_encoder_fp16",
        "assets": {"main": asset_name},
        "contract": {
            **attention_contract(args),
            "execution_contract": "single_call_full_context",
            "runtime_query_len": args.seq,
            "graph_granularity": "per_layer",
            "mask": "key_only_additive_f16",
            "dtype": "fp16",
            "layers": args.layers,
            "context_length": args.seq,
            "token_type": (
                "constant_row" if weights_info is None else "constant_row_nonzero"
            ),
            "normalize_embeddings": True,
            "embedding_table": "graph_input",
            "embedding_table_dtype": "float16",
            "mask_input_dtype": "fp16_additive" if args.mask_mode == "additive_f16" else "int32",
            "gelu": args.gelu,
            "retrieval_chunk_size": 256,
            "retrieval_chunk_scope": "application",
            "hidden_size": config["hidden_size"],
            "vocab_size": config["vocab_size"],
            "entrypoints": {
                "embed": ["input_ids", "position_ids", "embedding_table"],
                **(
                    {"mask": ["attention_mask"]}
                    if args.mask_mode == "additive_f16"
                    else {}
                ),
                "layer_NN": ["hidden_states", "attention_mask"],
                "cls": ["hidden_states"],
            },
        },
    }
    if weights_info is None:
        bundle["probe"] = {
            "weights": args.weights,
            "distinct_layer_weights": args.distinct_layer_weights,
            "usable_asset": False,
            "note": "#18 graph probe with random weights; rebuild with --weights-file "
            "for a usable asset.",
        }
    else:
        bundle["weights"] = {
            "label": args.weights,
            "distinct_layer_weights": True,
            "usable_asset": True,
            "source": {
                "file": weights_info["checkpoint_file"],
                "bytes": weights_info["checkpoint_bytes"],
                "sha256": weights_info["checkpoint_sha256"],
                "repository": weights_info["checkpoint_source"],
            },
            "embedding_table": weights_info["table"],
            "token_type": {
                "sha256_fp16": weights_info["facts"]["token_type_sha256_fp16"],
                "abs_max": weights_info["facts"]["token_type_abs_max"],
                "folded_to_zero": False,
            },
            "per_layer_sha256": weights_info["per_layer_sha256"],
        }
    return bundle


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seq", type=int, default=8192)
    parser.add_argument("--layers", type=int, default=24)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--gelu", choices=["reauthored", "exact"], default="reauthored")
    parser.add_argument(
        "--mask-mode",
        choices=["int32", "additive_f16"],
        default="int32",
        help=(
            "int32 = #15 frozen probe contract; additive_f16 = separate mask "
            "entrypoint (removes the F32 I/O warning from layer graphs)."
        ),
    )
    parser.add_argument(
        "--attention-mode",
        choices=["blocked", "bidi_tiled"],
        default="blocked",
        help=(
            "blocked = F/BlockedSDPA fallback (MPSGraph, kept for compatibility); "
            "bidi_tiled = Q-B, 32 x BidirectionalSDPA q=256 with full 8192 K/V."
        ),
    )
    parser.add_argument(
        "--query-tile-size",
        type=int,
        default=256,
        help="In-graph query tile for --attention-mode bidi_tiled (<=576).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--weights",
        default=None,
        help=(
            "Weights label recorded in metadata. Default: bge_m3_hf_fp16 when "
            "--weights-file is given, otherwise random_shared_graph_probe."
        ),
    )
    parser.add_argument(
        "--weights-file",
        type=Path,
        default=None,
        help=f"HF FP32 checkpoint, loaded with mmap. Likely {DEFAULT_WEIGHTS_FILE}",
    )
    parser.add_argument(
        "--weights-source",
        default=WEIGHTS_SOURCE,
        help="Human-readable checkpoint provenance recorded in metadata.",
    )
    parser.add_argument(
        "--distinct-layer-weights",
        action="store_true",
        help="Build a separate layer per entrypoint (required for real weights).",
    )
    parser.add_argument(
        "--word-table-out",
        type=Path,
        default=None,
        help="External FP16 word-table path (default: <output-dir>/word_embeddings_fp16.bin).",
    )
    parser.add_argument(
        "--table-chunk-rows",
        type=int,
        default=16384,
        help="Rows converted per write when extracting the word table.",
    )
    parser.add_argument(
        "--verify-weights-only",
        action="store_true",
        help="Inspect the checkpoint keys/tiny rows only; write weights_verify.json.",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help=(
            "Recompute bundle_manifest.json for an existing output dir without "
            "building or loading any weights."
        ),
    )
    parser.add_argument("--skip-embed", action="store_true")
    parser.add_argument("--skip-cls", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.weights is None:
        args.weights = (
            "bge_m3_hf_fp16" if args.weights_file else "random_shared_graph_probe"
        )
    if args.weights_file is not None and not args.weights_file.exists():
        raise FileNotFoundError(f"weights file not found: {args.weights_file}")

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())

    if args.manifest_only:
        sidecar_path = output_dir / "metadata.json"
        if not sidecar_path.is_file():
            parser.error("--manifest-only requires an existing metadata.json")
        bundle_meta = json.loads(sidecar_path.read_text())
        weights_section = bundle_meta.get("weights", {})
        source = weights_section.get("source")
        if weights_section.get("label"):
            args.weights = weights_section["label"]
        manifest_info = (
            None
            if source is None
            else {
                "checkpoint_file": source["file"],
                "checkpoint_bytes": source["bytes"],
                "checkpoint_sha256": source["sha256"],
                "checkpoint_source": source["repository"],
            }
        )
        manifest, manifest_sha256 = write_bundle_manifest(
            output_dir, args, manifest_info
        )
        report_path = output_dir / "export_report.json"
        if report_path.is_file():
            existing = json.loads(report_path.read_text())
            existing["bundle_manifest"] = str(
                output_dir / "bundle_manifest.json"
            )
            existing["bundle_manifest_sha256"] = manifest_sha256
            existing["total_output_bytes"] = manifest["total_output_bytes"]
            report_path.write_text(json.dumps(existing, indent=2))
        print(
            json.dumps(
                {
                    "manifest": str(output_dir / "bundle_manifest.json"),
                    "manifest_sha256": manifest_sha256,
                    "files": manifest["files"],
                    "total_output_bytes": manifest["total_output_bytes"],
                },
                indent=2,
            ),
            flush=True,
        )
        return

    if args.verify_weights_only:
        if args.weights_file is None:
            parser.error("--verify-weights-only requires --weights-file")
        started = time.monotonic()
        state_dict = torch.load(
            args.weights_file, map_location="cpu", mmap=True, weights_only=True
        )
        root = resolve_checkpoint_prefix(state_dict)
        inventory = verify_weight_inventory(state_dict, root, args.layers)
        facts = checkpoint_facts(state_dict, root)
        result = {
            "weights_file": str(args.weights_file),
            "weights_bytes": args.weights_file.stat().st_size,
            "weights_sha256": _sha256_file(args.weights_file),
            "inventory": inventory,
            "facts": facts,
            "rss_mb": _rss_mb(),
            "seconds": round(time.monotonic() - started, 2),
        }
        out_path = output_dir / "weights_verify.json"
        out_path.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)
        if not inventory["complete"]:
            raise SystemExit("checkpoint inventory is incomplete")
        return

    if args.weights_file is not None and not args.distinct_layer_weights:
        print(
            "[weights] --weights-file implies --distinct-layer-weights; enabling it",
            flush=True,
        )
        args.distinct_layer_weights = True

    torch.manual_seed(args.seed)
    hidden = config["hidden_size"]
    heads = config["num_attention_heads"]
    ffn = config["intermediate_size"]
    max_pos = config["max_position_embeddings"]
    vocab = config["vocab_size"]
    eps = config["layer_norm_eps"]
    assert args.seq <= max_pos - 1, f"seq {args.seq} exceeds position table {max_pos}"

    asset_path = output_dir / "bge_m3_encoder_fp16.aimodel"
    backups: list[str] = []
    if asset_path.exists():
        if not args.overwrite:
            raise FileExistsError(f"{asset_path} exists; pass --overwrite to back it up")
        backups.append(str(_backup_path(asset_path)))

    table_path = args.word_table_out or (output_dir / "word_embeddings_fp16.bin")
    if table_path.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{table_path} exists; pass --overwrite to back it up"
            )
        backups.append(str(_backup_path(table_path)))

    report: dict = {
        "date": "2026-11-11",
        "task": "#19 full FP16 asset build",
        "status": "running",
        "environment": {
            "torch": torch.__version__,
            "seq": args.seq,
            "layers": args.layers,
            "block_size": args.block_size,
            "gelu": args.gelu,
            "mask_mode": args.mask_mode,
            "attention_mode": args.attention_mode,
            "query_tile_size": args.query_tile_size,
            "weights": args.weights,
            "weights_file": str(args.weights_file) if args.weights_file else None,
            "distinct_layer_weights": args.distinct_layer_weights,
        },
        "config": config,
        "graphs": {},
        "start_rss_mb": _rss_mb(),
        "backups": backups,
    }
    weights_info: dict | None = None
    per_layer_weights: list[dict] = []

    try:
        state_dict = None
        root = ""
        if args.weights_file is not None:
            stage = time.monotonic()
            print(f"[weights] loading (mmap) {args.weights_file}", flush=True)
            state_dict = torch.load(
                args.weights_file, map_location="cpu", mmap=True, weights_only=True
            )
            root = resolve_checkpoint_prefix(state_dict)
            inventory_layers = int(config.get("num_hidden_layers", args.layers))
            inventory = verify_weight_inventory(state_dict, root, inventory_layers)
            facts = checkpoint_facts(state_dict, root)
            if not inventory["complete"]:
                raise RuntimeError(
                    "checkpoint inventory incomplete: "
                    f"missing={inventory['missing'][:8]} "
                    f"unexpected={inventory['unexpected'][:8]}"
                )
            if not facts["token_type_nonzero"]:
                raise RuntimeError(
                    "token_type_embeddings is (near) zero; bge-m3 contract expects "
                    "a non-zero constant row"
                )
            print(
                f"[weights] token_type abs_max={facts['token_type_abs_max']:.9g} "
                f"sha256={facts['token_type_sha256_fp16'][:16]}…",
                flush=True,
            )
            print(
                f"[table] extracting {root}embeddings.word_embeddings.weight -> {table_path}",
                flush=True,
            )
            table = write_word_table(
                state_dict,
                f"{root}embeddings.word_embeddings.weight",
                table_path,
                hidden_size=hidden,
                chunk_rows=args.table_chunk_rows,
            )
            weights_info = {
                "checkpoint_file": str(args.weights_file),
                "checkpoint_bytes": args.weights_file.stat().st_size,
                "checkpoint_sha256": _sha256_file(args.weights_file),
                "checkpoint_source": args.weights_source,
                "inventory": inventory,
                "facts": facts,
                "table": table,
                "per_layer_sha256": {},
            }
            report["weights"] = {
                "checkpoint_file": weights_info["checkpoint_file"],
                "checkpoint_bytes": weights_info["checkpoint_bytes"],
                "checkpoint_sha256": weights_info["checkpoint_sha256"],
                "checkpoint_source": weights_info["checkpoint_source"],
                "inventory": inventory,
                "facts": facts,
                "table": table,
            }
            report["weights"]["seconds_load_and_table"] = round(
                time.monotonic() - stage, 2
            )
            report["rss_mb_after_table"] = _rss_mb()

        converter = TorchConverter(mode=TorchConverter.Mode.RELEASE)
        inputs_meta: dict = {}

        if not args.skip_embed:
            print("[embed] exporting external-table embeddings", flush=True)
            embeddings = XLMRobertaEmbeddingsWithTableForiOS(
                hidden, max_pos, layer_norm_eps=eps
            ).half().eval()
            if state_dict is not None:
                embeddings.load_hf_state_dict(state_dict, f"{root}embeddings.")
                embed_digest = _module_weight_digest(embeddings)
                # token_type is a non-persistent buffer: hash it explicitly with
                # the same canonical name/shape used by checkpoint_facts().
                embed_digest["token_type_sha256"] = _tensor_sha256(
                    [
                        (
                            "token_type_embeddings.weight",
                            embeddings.token_type_embedding.reshape(1, -1),
                        )
                    ]
                )
                report["embed_weights"] = embed_digest
            input_ids = torch.zeros(1, args.seq, dtype=torch.int32)
            position_ids = torch.arange(2, args.seq + 2, dtype=torch.int32).unsqueeze(0)
            # Stride-0 dummy: the table is a graph input, its data is never embedded.
            table = torch.zeros(1, 1, hidden, dtype=torch.float16).expand(vocab, 1, hidden)
            program, raw_nodes = export_program(
                embeddings, (input_ids, position_ids, table)
            )
            stats = graph_stats(program)
            stats["raw_export_nodes"] = raw_nodes
            int8_placeholders = [
                {
                    "name": node.name,
                    "shape": list(node.meta["val"].shape),
                    "users": len(node.users),
                }
                for node in program.graph.nodes
                if node.op == "placeholder"
                and getattr(node.meta.get("val"), "dtype", None) == torch.int8
            ]
            stats["int8_placeholders"] = int8_placeholders
            table_node = next(
                node for node in program.graph.nodes if node.name == "embedding_table"
            )
            if table_node.meta["val"].dtype != torch.float16:
                msg = (
                    "embedding_table input must be Float16, got "
                    f"{table_node.meta['val'].dtype}"
                )
                raise ValueError(msg)
            stats["embedding_table_input_dtype"] = "float16"
            stats["int8_note"] = (
                "int8 entries are the dead scalar p_gather_embeddings_zero_point "
                "parameter from GatherEmbeddings (0 users), not the word table; "
                "the embedding_table graph input is Float16."
            )
            report["graphs"]["embed"] = stats
            inputs_meta["embed"] = {
                "input_ids": [1, args.seq],
                "position_ids": [1, args.seq],
                "embedding_table": [vocab, 1, hidden],
            }
            converter.add_exported_program(
                program,
                entrypoint_name="embed",
                input_names=["input_ids", "position_ids", "embedding_table"],
                output_names=["hidden_states"],
            )
            del embeddings, program, input_ids, position_ids, table
            report["graphs"]["embed"]["rss_mb_after"] = _rss_mb()

        print("[layer] exporting full-size layer graph", flush=True)
        hidden_states = torch.zeros(1, hidden, 1, args.seq, dtype=torch.float16)
        attention_mask = torch.ones(1, args.seq, dtype=torch.int32)

        if args.mask_mode == "additive_f16":
            print("[mask] exporting int32 -> additive f16 mask entrypoint", flush=True)
            mask_module = XLMRobertaMaskForiOS().half().eval()
            mask_program, raw_nodes = export_program(mask_module, (attention_mask,))
            stats = graph_stats(mask_program)
            stats["raw_export_nodes"] = raw_nodes
            report["graphs"]["mask"] = stats
            converter.add_exported_program(
                mask_program,
                entrypoint_name="mask",
                input_names=["attention_mask"],
                output_names=["additive_mask"],
            )
            with torch.no_grad():
                layer_mask = mask_module(attention_mask)
            del mask_module, mask_program
            report["graphs"]["mask"]["rss_mb_after"] = _rss_mb()
        else:
            layer_mask = attention_mask

        def make_layer() -> XLMRobertaEncoderLayerForiOS:
            return XLMRobertaEncoderLayerForiOS(
                hidden,
                heads,
                ffn,
                block_size=args.block_size,
                layer_norm_eps=eps,
                gelu_variant=args.gelu,
                mask_mode=args.mask_mode,
                attention_mode=args.attention_mode,
                query_tile_size=args.query_tile_size,
            ).half().eval()

        shared_program = None
        layer_stats_recorded = False
        for index in range(args.layers):
            if state_dict is not None:
                layer = make_layer()
                layer.load_hf_state_dict(
                    state_dict, f"{root}encoder.layer.{index}."
                )
                digest = _module_weight_digest(layer)
                per_layer_weights.append({"index": index, **digest})
                weights_info["per_layer_sha256"][f"layer_{index:02d}"] = digest[
                    "sha256"
                ]
                program, raw_nodes = export_program(layer, (hidden_states, layer_mask))
                del layer
            elif args.distinct_layer_weights:
                layer = make_layer()
                program, raw_nodes = export_program(layer, (hidden_states, layer_mask))
                del layer
            else:
                if shared_program is None:
                    shared_layer = make_layer()
                    shared_program, raw_nodes = export_program(
                        shared_layer, (hidden_states, layer_mask)
                    )
                    del shared_layer
                program = shared_program

            if not layer_stats_recorded:
                layer_stats = graph_stats(program)
                layer_stats["raw_export_nodes"] = raw_nodes
                report["graphs"]["layer"] = layer_stats
                report["graphs"]["layer"]["rss_mb_after"] = _rss_mb()
                layer_stats_recorded = True

            converter.add_exported_program(
                program,
                entrypoint_name=f"layer_{index:02d}",
                input_names=["hidden_states", "attention_mask"],
                output_names=["hidden_states"],
            )
            if state_dict is not None or args.distinct_layer_weights:
                del program
            if index in (0, args.layers - 1):
                print(
                    f"[layer_{index:02d}] added (rss {_rss_mb():.0f} MB)", flush=True
                )
        if shared_program is not None:
            del shared_program

        if not args.skip_cls:
            print("[cls] exporting CLS pooling", flush=True)
            cls_pool = XLMRobertaClsPoolingForiOS().half().eval()
            program, raw_nodes = export_program(cls_pool, (hidden_states,))
            stats = graph_stats(program)
            stats["raw_export_nodes"] = raw_nodes
            report["graphs"]["cls"] = stats
            converter.add_exported_program(
                program,
                entrypoint_name="cls",
                input_names=["hidden_states"],
                output_names=["cls_embedding"],
            )
            del cls_pool, program
        del hidden_states, attention_mask
        if state_dict is not None:
            for name in list(state_dict.keys()):
                del state_dict[name]
            del state_dict
            print("[weights] mmap state dict released", flush=True)

        print("[convert] to Core AI", flush=True)
        convert_started = time.monotonic()
        coreai_program = converter.to_coreai()
        report["convert_seconds"] = round(time.monotonic() - convert_started, 2)

        metadata = build_metadata(args, config, weights_info)
        save_started = time.monotonic()
        coreai_program.save_asset(asset_path, metadata)
        report["save_asset_seconds"] = round(time.monotonic() - save_started, 2)
        report["asset"] = str(asset_path)
        report["asset_bytes"] = sum(
            path.stat().st_size for path in asset_path.rglob("*") if path.is_file()
        )
        report["asset_sha256_files"] = {
            str(path.relative_to(asset_path)): _sha256_file(path)
            for path in sorted(asset_path.rglob("*"))
            if path.is_file()
        }
        report["asset_storage_types"] = [
            list(item) for item in AIModelAsset.load(asset_path).summary(
                include_statistics=True
            ).storage_types
        ]
        report["inputs"] = inputs_meta
        report["inputs"]["layer_NN"] = {
            "hidden_states": [1, hidden, 1, args.seq],
            "attention_mask": (
                [1, args.seq, 1, 1]
                if args.mask_mode == "additive_f16"
                else [1, args.seq]
            ),
        }
        report["metadata_custom"] = dict(metadata.creator_defined_metadata)
        if weights_info is not None:
            report["per_layer_weights"] = per_layer_weights
            report["weights"]["per_layer_sha256"] = weights_info["per_layer_sha256"]

        (output_dir / "metadata.json").write_text(
            json.dumps(
                bundle_metadata(args, asset_path.name, config, weights_info),
                indent=2,
            )
        )
        report["end_rss_mb"] = _rss_mb()
        report["status"] = "ok"

        manifest, manifest_sha256 = write_bundle_manifest(
            output_dir, args, weights_info
        )
        report["bundle_manifest"] = str(output_dir / "bundle_manifest.json")
        report["bundle_manifest_sha256"] = manifest_sha256
        report["total_output_bytes"] = manifest["total_output_bytes"]
        # The report is written last; the manifest intentionally excludes it so
        # the recorded hashes stay stable.
        (output_dir / "export_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["end_rss_mb"] = _rss_mb()
        try:
            (output_dir / "export_report.failed.json").write_text(
                json.dumps(report, indent=2)
            )
        except Exception:  # noqa: BLE001 - keep the original failure visible
            print("[report] could not write failed report", flush=True)
        print(
            "[failed] partial outputs, logs and any .partial table are retained "
            f"under {output_dir}",
            flush=True,
        )
        raise


if __name__ == "__main__":
    main()
