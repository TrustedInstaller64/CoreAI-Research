#!/usr/bin/env python3
"""Write the #40 multi-asset roles draft in the exact shape of
docs/research/bge-m3-layers-only-bundle.md, plus provenance for #41."""

from __future__ import annotations

import json
from pathlib import Path

BUNDLE = Path(
    "research-evidence/bge-m3-2026-11-11/asset-build/"
    "full_build_hf_fp16_bidi_tiled_layers24_verify"
)
ROOT_COPY = Path(
    "research-evidence/bge-m3-2026-11-11/asset-build/"
    "QB_MULTI_ASSET_ROLES_DRAFT.json"
)


def main() -> None:
    sidecar = json.loads((BUNDLE / "metadata.json").read_text())
    draft = {
        "metadata_version": "0.2-draft",
        "status": "draft_pending_41",
        "kind": "embedding",
        "name": "bge_m3_encoder_fp16",
        "assets": {
            "roles": {
                "embed": "assets/prepost.aimodel",
                "layers": "assets/layers.aimodel",
                "cls": "assets/prepost.aimodel",
                "mask": "assets/mask.aimodel",
            },
        },
        "contract": sidecar["contract"],
        "role_provenance": {
            "layers": {
                "source_bundle": "full_build_hf_fp16_bidi_tiled_layers24_verify",
                "source_asset": "bge_m3_encoder_fp16.aimodel",
                "main_sha256": "ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56",
                "entrypoints": ["mask", "layer_00..layer_23"],
                "function_count": 25,
                "ane": {
                    "fully_placed_24_of_24": True,
                    "no_gpu_activity": True,
                    "context_open_s": 635.304,
                    "rss_mb": [51.8, 2271.95],
                    "f32_io_warnings": 3,
                },
            },
            "prepost": {
                "source_bundle": "full_build_hf_fp16_bidi_tiled_prepost_verify",
                "source_asset": "bge_m3_encoder_fp16.aimodel",
                "main_sha256": "076960b03ee4317b068d09daf5a9ab202d1c26a7696d13facc1dbe1a073e1490",
                "entrypoints": ["embed", "cls"],
                "function_count": 2,
                "ane": {
                    "any_ane_region": True,
                    "fully_placed_on_ane": True,
                    "no_gpu_activity": True,
                    "context_open_s": 0.784,
                    "rss_mb": [51.84375, 103.5],
                    "f32_io_warnings": 0,
                    "topological_sort": 0,
                },
            },
            "mask": {
                "source_bundle": "ane-compiler/probe/assets/mask-f16_s8192.aimodel",
                "source_asset": "mask-f16_s8192.aimodel",
                "main_sha256": "defe278a6217b80855583712a1e23bba93b09787b21a1a84876243c1055be95c",
                "entrypoints": ["attention_mask_f16"],
                "outputs": ["additive_mask"],
                "function_count": 1,
                "ane": {
                    "fully_placed_on_ane": True,
                    "no_gpu_activity": True,
                    "callee": 1,
                    "region": 1,
                    "load_s": 0.53,
                    "rss_mb": 408.6,
                },
            },
            "embed_fallback": {
                "source_bundle": "full_build_hf_fp16_bidi_tiled_embed_verify",
                "main_sha256": "c6b0982b95ef21a3558cf88a4d2235a4131e59c87cb6356705b613384f820026",
                "note": "embed-only asset; not used because prepost is fully ANE, retained as fallback",
            },
        },
        "shared": {
            "embedding_table": {
                "file": "word_embeddings_fp16.bin",
                "bytes": 512004096,
                "sha256": "5b33515cfb2653f4fe6a0cf1604110223ad4a2313e01b9fc1dbc102b6b6baf4f",
            },
            "tokenizer": {
                "dir": "tokenizer",
                "files": [
                    {
                        "name": "tokenizer.json",
                        "bytes": 17098108,
                        "sha256": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
                    },
                    {
                        "name": "tokenizer_config.json",
                        "bytes": 444,
                        "sha256": "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4",
                    },
                    {
                        "name": "special_tokens_map.json",
                        "bytes": 964,
                        "sha256": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
                    },
                ],
            },
        },
        "prepost": {
            "asset": "assets/prepost.aimodel",
            "status": "selected; cold manifest fullyPlacedOnANE=true / noGPUActivity=true; roles.embed and roles.cls reuse the same asset",
            "no_host_cls": True,
        },
        "mask": {
            "asset": "assets/mask.aimodel",
            "status": "selected; fullyPlacedOnANE=true/noGPUActivity=true; one entrypoint attention_mask_f16 -> additive_mask",
        },
        "authority": "per-role sidecar metadata; roles paths relative to the final assembled bundle root; not read by current parser",
    }
    payload = json.dumps(draft, indent=2)
    (BUNDLE / "metadata.roles-draft.json").write_text(payload)
    ROOT_COPY.write_text(payload)
    print("wrote", BUNDLE / "metadata.roles-draft.json")
    print("wrote", ROOT_COPY)


if __name__ == "__main__":
    main()
