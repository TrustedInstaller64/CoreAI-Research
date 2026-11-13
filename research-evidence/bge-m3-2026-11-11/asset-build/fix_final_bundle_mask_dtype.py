#!/usr/bin/env python3
"""#42 metadata-only fix: disambiguate mask dtype fields.

Adds contract.mask_entrypoint_input_dtype="int32" and
contract.layer_mask_input_dtype="fp16_additive", keeps the legacy
mask_input_dtype for parser compatibility, and regenerates manifest/verification.
Assets and their SHA are untouched. No AIModel.load.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

BUNDLE = Path(
    "research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16"
)
LAYERS_SHA = "ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56"
PREPOST_SHA = "076960b03ee4317b068d09daf5a9ab202d1c26a7696d13facc1dbe1a073e1490"
TABLE_SHA = "5b33515cfb2653f4fe6a0cf1604110223ad4a2313e01b9fc1dbc102b6b6baf4f"
TOKENIZER_SHA = {
    "tokenizer.json": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
    "tokenizer_config.json": "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4",
    "special_tokens_map.json": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    bundle = BUNDLE.resolve()
    metadata_path = bundle / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    contract = metadata["contract"]
    contract["mask_entrypoint_input_dtype"] = "int32"
    contract["layer_mask_input_dtype"] = "fp16_additive"
    metadata_path.write_text(json.dumps(metadata, indent=2))

    entries = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(bundle).as_posix()
        if relative in {"bundle_manifest.json", "verification.json"}:
            continue
        entries.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    manifest = {
        "generated_at_unix": int(time.time()),
        "task": "#42",
        "weights_label": metadata["weights"].get("label"),
        "weights_source": metadata["weights"].get("source"),
        "roles": metadata["assets"]["roles"],
        "files": entries,
        "total_output_bytes": sum(item["bytes"] for item in entries),
        "usable_asset": bool(metadata["weights"].get("usable_asset")),
    }
    manifest_path = bundle / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    manifest_sha = sha256_file(manifest_path)

    verification = {
        "date": "2026-11-11",
        "task": "#42 multi-asset bundle",
        "revision": "mask_dtype_disambiguation",
        "bundle": str(bundle),
        "metadata_sha256": sha256_file(metadata_path),
        "roles": metadata["assets"]["roles"],
        "assets_main_absent": "main" not in metadata["assets"],
        "contract_mask_fields": {
            "mask_input_dtype_legacy": contract.get("mask_input_dtype"),
            "mask_entrypoint_input_dtype": contract.get(
                "mask_entrypoint_input_dtype"
            ),
            "layer_mask_input_dtype": contract.get("layer_mask_input_dtype"),
        },
        "layers": {
            "main_sha256": sha256_file(bundle / "assets/layers.aimodel/main.mlirb"),
            "expected": LAYERS_SHA,
        },
        "prepost": {
            "main_sha256": sha256_file(bundle / "assets/prepost.aimodel/main.mlirb"),
            "expected": PREPOST_SHA,
        },
        "tokenizer": {
            name: {
                "sha256": sha256_file(bundle / "tokenizer" / name),
                "expected": expected,
            }
            for name, expected in TOKENIZER_SHA.items()
        },
        "word_table": {
            "bytes": (bundle / "word_embeddings_fp16.bin").stat().st_size,
            "sha256": sha256_file(bundle / "word_embeddings_fp16.bin"),
            "expected": TABLE_SHA,
        },
        "manifest_sha256": manifest_sha,
        "manifest_files": len(entries),
        "manifest_total_bytes": manifest["total_output_bytes"],
    }
    verification["manifest_ok"] = all(
        (bundle / item["path"]).is_file()
        and (bundle / item["path"]).stat().st_size == item["bytes"]
        and sha256_file(bundle / item["path"]) == item["sha256"]
        for item in entries
    )
    verification["checks"] = {
        "mask_entrypoint_input_dtype_int32": verification[
            "contract_mask_fields"
        ]["mask_entrypoint_input_dtype"]
        == "int32",
        "layer_mask_input_dtype_fp16": verification["contract_mask_fields"][
            "layer_mask_input_dtype"
        ]
        == "fp16_additive",
        "layers_sha": verification["layers"]["main_sha256"] == LAYERS_SHA,
        "prepost_sha": verification["prepost"]["main_sha256"] == PREPOST_SHA,
        "tokenizer_sha": all(
            item["sha256"] == item["expected"]
            for item in verification["tokenizer"].values()
        ),
        "table_sha": verification["word_table"]["sha256"] == TABLE_SHA,
        "table_bytes": verification["word_table"]["bytes"] == 512004096,
        "roles_exact": metadata["assets"]["roles"]
        == {
            "embed": "assets/prepost.aimodel",
            "layers": "assets/layers.aimodel",
            "cls": "assets/prepost.aimodel",
        },
        "no_assets_main": verification["assets_main_absent"],
        "manifest_ok": verification["manifest_ok"],
    }
    (bundle / "verification.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
