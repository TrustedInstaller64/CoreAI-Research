#!/usr/bin/env python3
"""#42: assemble the final multi-asset bundle (file-level only).

Layout:
    bge_m3_multi_asset_fp16/
      metadata.json
      bundle_manifest.json
      assets/layers.aimodel     (ba55af2c..., 25 functions)
      assets/prepost.aimodel    (076960b0..., embed+cls, fully ANE)
      tokenizer/{3 files}
      word_embeddings_fp16.bin  (5b33515c...)

No AIModel.load / specialization is performed.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("research-evidence/bge-m3-2026-11-11/asset-build")
LAYERS = ROOT / "full_build_hf_fp16_bidi_tiled_layers24_verify"
PREPOST = ROOT / "full_build_hf_fp16_bidi_tiled_prepost_verify"
MASK_SRC = (
    Path("research-evidence/bge-m3-2026-11-11/ane-compiler/probe/assets")
    / "mask-f16_s8192.aimodel"
)
TOKENIZER = ROOT / "full_build_hf_fp16/tokenizer"
DEST = ROOT / "bge_m3_multi_asset_fp16"

LAYERS_SHA = "ba55af2cabdfd31010ae22c17d1354fc94c473ff0c8e143798f9893eb9a23e56"
PREPOST_SHA = "076960b03ee4317b068d09daf5a9ab202d1c26a7696d13facc1dbe1a073e1490"
MASK_SHA = "defe278a6217b80855583712a1e23bba93b09787b21a1a84876243c1055be95c"
TOKENIZER_SHA = {
    "tokenizer.json": "21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08",
    "tokenizer_config.json": "a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4",
    "special_tokens_map.json": "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835",
}
TABLE_SHA = "5b33515cfb2653f4fe6a0cf1604110223ad4a2313e01b9fc1dbc102b6b6baf4f"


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


def clone_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        ["cp", "-c", str(source), str(destination)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        shutil.copy2(source, destination)


def main() -> None:
    if DEST.exists():
        raise SystemExit(f"{DEST} exists; refusing to overwrite")
    assets = DEST / "assets"
    tokenizer_dest = DEST / "tokenizer"
    assets.mkdir(parents=True)
    tokenizer_dest.mkdir(parents=True)

    clone_tree(LAYERS / "bge_m3_encoder_fp16.aimodel", assets / "layers.aimodel")
    clone_tree(PREPOST / "bge_m3_encoder_fp16.aimodel", assets / "prepost.aimodel")
    clone_tree(MASK_SRC, assets / "mask.aimodel")

    for name in TOKENIZER_SHA:
        clone_file(TOKENIZER / name, tokenizer_dest / name)
    clone_file(LAYERS / "word_embeddings_fp16.bin", DEST / "word_embeddings_fp16.bin")

    layers_sidecar = json.loads((LAYERS / "metadata.json").read_text())
    contract = dict(layers_sidecar["contract"])
    # The single legacy field is ambiguous: the mask entrypoint takes int32
    # and the layer graphs take the f16 additive mask. Keep the legacy field
    # for parser compatibility and add the two explicit fields.
    contract["mask_entrypoint_input_dtype"] = "int32"
    contract["layer_mask_input_dtype"] = "fp16_additive"
    metadata = {
        "metadata_version": "0.2",
        "kind": "embedding",
        "name": layers_sidecar["name"],
        "assets": {
            "roles": {
                "embed": "assets/prepost.aimodel",
                "layers": "assets/layers.aimodel",
                "cls": "assets/prepost.aimodel",
                "mask": "assets/mask.aimodel",
            }
        },
        "contract": contract,
        "weights": layers_sidecar["weights"],
        "role_assets": {
            "layers": {
                "path": "assets/layers.aimodel",
                "main_sha256": LAYERS_SHA,
                "entrypoints": ["mask", "layer_00..layer_23"],
                "function_count": 25,
            },
            "prepost": {
                "path": "assets/prepost.aimodel",
                "main_sha256": PREPOST_SHA,
                "entrypoints": ["embed", "cls"],
                "function_count": 2,
                # Asset-level True was an overclaim: the per-function manifest shows
                # only cls carries mps.fullyPlacedOnANE/noGPUActivity; embed is partial.
                "fully_placed_on_ane": False,
                "fully_placed_functions": ["cls"],
                "non_fully_placed_functions": ["embed"],
            },
            "mask": {
                "path": "assets/mask.aimodel",
                "main_sha256": MASK_SHA,
                "entrypoints": ["attention_mask_f16"],
                "outputs": ["additive_mask"],
                "function_count": 1,
                "fully_placed_on_ane": True,
            },
        },
        "notes": [
            "assets.main is intentionally absent; roles are authoritative paths",
            "cls reuses assets/prepost.aimodel (no host CLS)",
            "contract fields follow the layers-only sidecar",
        ],
    }
    table = metadata["weights"]["embedding_table"]
    table["path"] = "word_embeddings_fp16.bin"
    table["file"] = "word_embeddings_fp16.bin"
    (DEST / "metadata.json").write_text(json.dumps(metadata, indent=2))

    entries = []
    for path in sorted(DEST.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(DEST).as_posix()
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
    manifest_path = DEST / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    manifest_sha = sha256_file(manifest_path)

    verification = {
        "date": "2026-11-11",
        "task": "#42 multi-asset bundle",
        "bundle": str(DEST),
        "metadata_sha256": sha256_file(DEST / "metadata.json"),
        "roles": metadata["assets"]["roles"],
        "assets_main_absent": "main" not in json.loads(
            (DEST / "metadata.json").read_text()
        )["assets"],
        "layers": {
            "main_sha256": sha256_file(assets / "layers.aimodel/main.mlirb"),
            "expected": LAYERS_SHA,
        },
        "prepost": {
            "main_sha256": sha256_file(assets / "prepost.aimodel/main.mlirb"),
            "expected": PREPOST_SHA,
        },
        "mask": {
            "main_sha256": sha256_file(assets / "mask.aimodel/main.mlirb"),
            "expected": MASK_SHA,
        },
        "tokenizer": {
            name: {
                "sha256": sha256_file(tokenizer_dest / name),
                "expected": expected,
            }
            for name, expected in TOKENIZER_SHA.items()
        },
        "word_table": {
            "bytes": (DEST / "word_embeddings_fp16.bin").stat().st_size,
            "sha256": sha256_file(DEST / "word_embeddings_fp16.bin"),
            "expected": TABLE_SHA,
        },
        "manifest_sha256": manifest_sha,
        "manifest_files": len(entries),
        "manifest_total_bytes": manifest["total_output_bytes"],
    }
    verification["manifest_ok"] = all(
        (DEST / item["path"]).is_file()
        and (DEST / item["path"]).stat().st_size == item["bytes"]
        and sha256_file(DEST / item["path"]) == item["sha256"]
        for item in entries
    )
    verification["checks"] = {
        "layers_sha": verification["layers"]["main_sha256"] == LAYERS_SHA,
        "prepost_sha": verification["prepost"]["main_sha256"] == PREPOST_SHA,
        "mask_sha": verification["mask"]["main_sha256"] == MASK_SHA,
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
            "mask": "assets/mask.aimodel",
        },
        "no_assets_main": verification["assets_main_absent"],
        "manifest_ok": verification["manifest_ok"],
    }
    (DEST / "verification.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
