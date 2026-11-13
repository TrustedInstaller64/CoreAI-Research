#!/usr/bin/env python3
"""Export a reduced-bucket Qwen3-0.6B iOS static bundle.

The stock iOS export compiles 8 context buckets x 3 query lengths x 2 graphs
= 48 decoder functions, which produces a very large MPSGraph cache for a 0.6B
model. This script keeps only selected buckets/query lengths and still returns
a normal Core AI bundle that llm-server can load.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from coreai_models.models.base import (  # noqa: E402
    CAUSAL_MASK_INPUT_NAME,
    EXTEND_FUNCTION_NAME,
    GATHER_EMBEDDINGS_FUNCTION_NAME,
    KEY_CACHE_INPUT_NAME,
    LOAD_EMBEDDINGS_FUNCTION_NAME,
    POSITION_IDS_INPUT_NAME,
    TOKEN_IDS_INPUT_NAME,
    TRANSFORMER_INPUT_NAME,
    VALUE_CACHE_INPUT_NAME,
    BaseForCausalLMForiOS,
)
from coreai_models.export.pipeline import ExportConfig, export_model  # noqa: E402

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT.parents[1] / "downloads/qwen3-0.6b/model"
MODELS = ROOT / "models"


def parse_ints(value: str) -> tuple[int, ...]:
    items = tuple(int(part) for part in value.split(",") if part.strip())
    if not items:
        raise argparse.ArgumentTypeError("empty list")
    return items


def make_reduced_config(cache_lens: tuple[int, ...], query_lens: tuple[int, ...]):
    def export_static_shape_configs(cls, config, max_context_length: int):
        kv_embed_size = config.num_key_value_heads * cls._head_dim(config)
        transformer: dict[str, dict[str, tuple[int, ...]]] = {}
        for cache_len in cache_lens:
            if cache_len > max_context_length:
                continue
            for q_len in query_lens:
                if q_len > cache_len:
                    continue
                transformer[f'"{cache_len}_{q_len}"'] = {
                    TRANSFORMER_INPUT_NAME: (1, q_len, 1, config.hidden_size),
                    POSITION_IDS_INPUT_NAME: (1, q_len),
                    CAUSAL_MASK_INPUT_NAME: (1, cache_len, 1, q_len),
                    KEY_CACHE_INPUT_NAME: (
                        config.num_hidden_layers,
                        1,
                        kv_embed_size,
                        1,
                        cache_len,
                    ),
                    VALUE_CACHE_INPUT_NAME: (
                        config.num_hidden_layers,
                        1,
                        kv_embed_size,
                        1,
                        cache_len,
                    ),
                }
        return {
            LOAD_EMBEDDINGS_FUNCTION_NAME: {},
            GATHER_EMBEDDINGS_FUNCTION_NAME: {
                f'"{q}"': {TOKEN_IDS_INPUT_NAME: (1, q)} for q in query_lens
            },
            EXTEND_FUNCTION_NAME: transformer,
        }

    return export_static_shape_configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-lens", type=parse_ints, default=(256, 4096, 32768))
    parser.add_argument("--query-lens", type=parse_ints, default=(8, 64))
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument(
        "--output-name",
        default="qwen3-0.6b-static-fp16-ctx32768-embedfp16-buckets3",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cache_lens = tuple(sorted(set(args.cache_lens)))
    query_lens = tuple(sorted(set(args.query_lens)))
    if cache_lens[-1] > args.max_context:
        raise SystemExit("cache lens cannot exceed --max-context")
    if not MODEL_DIR.is_dir():
        raise SystemExit(f"missing local model: {MODEL_DIR}")
    target = MODELS / args.output_name
    if target.exists():
        raise SystemExit(f"refusing to overwrite: {target}")

    functions = len(cache_lens) * len(query_lens) * 2 + len(query_lens) + 1
    print(f"model: {MODEL_DIR}")
    print(f"cache_lens: {cache_lens}")
    print(f"query_lens: {query_lens}")
    print(f"expected decoder functions: {functions}")
    print(f"output: {target}")
    if args.dry_run:
        return

    BaseForCausalLMForiOS.export_static_shape_configs = classmethod(
        make_reduced_config(cache_lens, query_lens)
    )
    BaseForCausalLMForiOS.IOS_STATIC_QUERY_LENS = query_lens

    config = ExportConfig(
        hf_model_id=str(MODEL_DIR),
        variant="iOS",
        max_context_length=args.max_context,
        compute_precision="float16",
        compression="none",
        disable_embedding_quantization=True,
        output_dir=str(MODELS),
        output_name=args.output_name,
    )
    export_model(config)


if __name__ == "__main__":
    main()
