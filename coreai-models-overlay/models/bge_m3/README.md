# BGE-M3 / XLM-R encoder export (iOS, per-layer)

Builds the BGE-M3 XLM-R encoder as a Core AI bundle for iOS using
`coreai_models.models.ios.xlmr_encoder`:

- 24 post-LN layers, hidden 1024, 16 heads, FFN 4096, S=8192, B_k=1024, fp16;
- entrypoints: `embed`, `layer_00..layer_23`, `cls`
  (optionally `mask` with `--mask-mode additive_f16`);
- external word-embedding table as a graph input (250002 x 1024 is never
  materialized in the asset); position/token-type embeddings and the
  embedding LayerNorm stay in the graph;
- metadata: asset author/license/description plus `creator_defined_metadata`
  with the frozen #15 keys, and a sidecar `metadata.json` for runtime-cli.

No HF checkpoint is loaded by this script. By default it builds a **random
graph probe with shared layer weights**, so its weights are not usable for
inference or quality evaluation; metadata marks this explicitly
(`weights=random_shared_graph_probe`, `distinct_layer_weights=false`).

## Usage

```bash
# graph probe (default int32 layer-mask contract, 26 entrypoints)
PYTHONPATH=coreai-models/python/src \
  deployment/qwen3-0.6b/venv/bin/python coreai-models/models/bge_m3/export.py \
  --seq 8192 --layers 24 \
  --output-dir research-evidence/bge-m3-2026-11-11/graph-export/full_build \
  --overwrite

# F32 I/O warning elimination experiment: separate mask entrypoint,
# layer graphs take f16 additive mask (1,S,1,1) (27 entrypoints)
... --mask-mode additive_f16 --output-dir <dir> --overwrite

# #19: real per-layer weights (memory heavy, do not run on the tiny/dev host
# without the Gate B memory plan)
... --distinct-layer-weights --weights bge_m3_hf_fp16

# Q-B (#34): Bidi tiled q256, A form = 27 entrypoints incl. mask entrypoint.
# Pilot evidence: single layer S=8192 cold load is fullyPlacedOnANE.
... --weights-file downloads/bge-m3/model/pytorch_model.bin \
    --distinct-layer-weights --attention-mode bidi_tiled \
    --mask-mode additive_f16 --query-tile-size 256 \
    --layers 24 --seq 8192
```

With `--attention-mode bidi_tiled` the sidecar `metadata.json → contract`
carries `attention_query_mode=query_tile`, `query_tile_size=256`,
`query_tile_scope=in_graph`, `attention_impl=bidi_tiled` and `mask_layout`;
the embedded asset metadata keeps `attention_query_mode=full_8192` as a
non-authoritative mirror. F/blocked remains the default and fallback.

Outputs:

| File | Meaning |
|---|---|
| `bge_m3_encoder_fp16.aimodel` | asset (must end in `.aimodel`) |
| `metadata.json` | bundle metadata / runtime contract |
| `export_report.json` | graph stats, liveness, storage, RSS |

## Inputs / outputs

| Entrypoint | Inputs | Output |
|---|---|---|
| `embed` | `input_ids` int32 (1,S), `position_ids` int32 (1,S), `embedding_table` f16 (V,1,D) | `hidden_states` f16 (1,D,1,S) |
| `mask` (additive mode) | `attention_mask` int32 (1,S) | `additive_mask` f16 (1,S,1,1) |
| `layer_NN` | `hidden_states` f16 (1,D,1,S); int32 `attention_mask` (1,S) or f16 `(1,S,1,1)` in additive mode | `hidden_states` f16 (1,D,1,S) |
| `cls` | `hidden_states` f16 (1,D,1,S) | `cls_embedding` f16 (1,D) |

Contract facts:

- `position_ids` follow the HF RoBERTa rule `(cumsum(ids != 1) + past) * mask + 1`
  (first real token id = 2; pad = 1; 8192 valid tokens use 2..8193).
- `attention_mask` is int32 1/0 at the bundle boundary. `BlockedSDPA` receives
  the key-only additive mask in `(1,S,1,1)` layout (never `(1,1,1,S)`).
- token-type embedding is a constant `(1,1,D)` row (non-zero in BGE-M3).
- There is **no final LayerNorm**; `cls` takes last-layer row 0 and L2-normalizes
  with `max(norm, 1e-6)`.
- Retrieval chunk 256 belongs to the application layer, not the graph
  (`retrieval_chunk_size=256`, `retrieval_chunk_scope=application` in metadata).

## Known limitations (measured in #18)

- Asset storage has one Float32 entry, but the MLIR graph has zero f32 types;
  it is not a compute tensor.
- With the default int32 layer mask, single-layer S=8192 preferred-ANE load
  emits `F32 I/Os not supported` from the mask cast plus an ANECCompile
  topological-sort failure, yet loads successfully. `--mask-mode additive_f16`
  removes the F32 I/O warning (0 occurrences) but **not** the topological-sort
  failure. Do not claim ANE-first or per-region residency.
- 24 shared random layer weights keep the probe asset at ~50 MB; a real
  distinct-weight build is expected to hold ~604 MB of layer weights.
- Q-B ANE evidence is currently for a **layers-only** asset (24/24 layers
  fully placed). The combined 27-entrypoint asset (embed + mask + layers +
  cls) has been observed on MPSGraph, and the 4-layer combined asset is ANE.
  A split-bundle layout needs explicit approval before this builder changes;
  do not claim the combined asset is ANE-first.
- `embed` uses a stride-0 dummy table for tracing; the runtime must pass a
  contiguous **Float16** table `(V,1,D)`. int8 table quantization is #19 scope.
- `graphs.embed.dtypes` contains one `torch.int8` entry. It is the dead scalar
  `p_gather_embeddings_zero_point` (shape `()`, 0 users) from
  `GatherEmbeddings`, not the word table. The `embedding_table` input is
  Float16; the builder asserts this and records `int8_placeholders` in
  `export_report.json`. Do not infer an int8 table from that dtype count.
