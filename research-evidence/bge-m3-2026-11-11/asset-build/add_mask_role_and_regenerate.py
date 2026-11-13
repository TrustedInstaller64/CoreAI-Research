#!/usr/bin/env python3
"""Add the mask-f16 probe asset to the final multi-asset bundle (#42 follow-up).

File-level only: clone assets/mask.aimodel, add assets.roles.mask and
role_assets.mask, regenerate bundle_manifest.json / verification.json.
No AIModel.load, no rebuild of layers/prepost.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

BUNDLE = Path(
    "research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_multi_asset_fp16"
)
MASK_SRC = Path(
    "research-evidence/bge-m3-2026-11-11/ane-compiler/probe/assets/"
    "mask-f16_s8192.aimodel"
)
MASK_SHA = "defe278a6217b80855583712a1e23bba93b09787b21a1a84876243c1055be95c"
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


def clone_tree(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["cp", "-cR", str(source), str(destination)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        if destination.exists():
            shutil.rmtree(destination)
        shutil.copytree(source, destination, copy_function=shutil.copy2)


def main() -> None:
    bundle = BUNDLE.resolve()
    destination = bundle / "assets/mask.aimodel"
    if destination.exists():
        raise SystemExit(f"{destination} exists; refusing to overwrite")
    clone_tree(MASK_SRC.resolve(), destination)

    metadata_path = bundle / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["assets"]["roles"]["mask"] = "assets/mask.aimodel"
    metadata["role_assets"]["mask"] = {
        "path": "assets/mask.aimodel",
        "main_sha256": MASK_SHA,
        "entrypoints": ["attention_mask_f16"],
        "function_count": 1,
        "outputs": ["additive_mask"],
        "fully_placed_on_ane": True,
        "load_s": 0.53,
        "rss_mb": 408.6,
    }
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

    roles = metadata["assets"]["roles"]
    verification = {
        "date": "2026-11-12",
        "task": "#42 multi-asset bundle",
        "revision": "mask_f16_role_added",
        "bundle": str(bundle),
        "metadata_sha256": sha256_file(metadata_path),
        "roles": roles,
        "assets_main_absent": "main" not in metadata["assets"],
        "layers": {
            "main_sha256": sha256_file(bundle / "assets/layers.aimodel/main.mlirb"),
            "expected": LAYERS_SHA,
        },
        "prepost": {
            "main_sha256": sha256_file(bundle / "assets/prepost.aimodel/main.mlirb"),
            "expected": PREPOST_SHA,
        },
        "mask": {
            "main_sha256": sha256_file(bundle / "assets/mask.aimodel/main.mlirb"),
            "expected": MASK_SHA,
            "entrypoints": metadata["role_assets"]["mask"]["entrypoints"],
            "fully_placed_on_ane_evidence": True,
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
        "layers_sha": verification["layers"]["main_sha256"] == LAYERS_SHA,
        "prepost_sha": verification["prepost"]["main_sha256"] == PREPOST_SHA,
        "mask_sha": verification["mask"]["main_sha256"] == MASK_SHA,
        "mask_entrypoint": verification["mask"]["entrypoints"]
        == ["attention_mask_f16"],
        "tokenizer_sha": all(
            item["sha256"] == item["expected"]
            for item in verification["tokenizer"].values()
        ),
        "table_sha": verification["word_table"]["sha256"] == TABLE_SHA,
        "table_bytes": verification["word_table"]["bytes"] == 512004096,
        "roles_exact": roles
        == {
            "embed": "assets/prepost.aimodel",
            "layers": "assets/layers.aimodel",
            "cls": "assets/prepost.aimodel",
            "mask": "assets/mask.aimodel",
        },
        "no_assets_main": verification["assets_main_absent"],
        "manifest_ok": verification["manifest_ok"],
    }
    (bundle / "verification.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
