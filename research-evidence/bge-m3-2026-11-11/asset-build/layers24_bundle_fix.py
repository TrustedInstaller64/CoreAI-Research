#!/usr/bin/env python3
"""#35 (layers-only bundle) metadata/manifest/SHA corrections.

File-level only: no asset load, no rebuild. Produces:

* corrected ``metadata.json`` entrypoints (mask + layer_00..23 only);
* regenerated ``bundle_manifest.json`` with task "#35" and final log hashes;
* ``verification.json`` with main/hash/table/tokenizer/metadata SHA facts.

Run from the repo root with the deployment venv.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

BUNDLE = Path(
    "research-evidence/bge-m3-2026-11-11/asset-build/"
    "full_build_hf_fp16_bidi_tiled_layers24_verify"
)
TASK = "#35 Q-B A layers-only (mask + layer_00..23; embed/cls skipped)"
EXCLUDED_NAMES = {
    "bundle_manifest.json",
    "export_report.json",
    "export_report.failed.json",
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


def manifest_entries(bundle: Path) -> list[dict]:
    entries = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(bundle).as_posix()
        if relative in EXCLUDED_NAMES:
            continue
        if path.name.startswith("manifest_regen"):
            continue
        if path.name.endswith(".partial"):
            continue
        entries.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return entries


def main() -> None:
    bundle = BUNDLE.resolve()
    sidecar_path = bundle / "metadata.json"
    sidecar = json.loads(sidecar_path.read_text())
    contract = sidecar["contract"]
    before = dict(contract.get("entrypoints", {}))
    contract["entrypoints"] = {
        "mask": ["attention_mask"],
        "layer_NN": ["hidden_states", "attention_mask"],
    }
    sidecar_path.write_text(json.dumps(sidecar, indent=2))

    report_path = bundle / "export_report.json"
    report = json.loads(report_path.read_text())
    report["task"] = TASK
    report["bundle_corrections"] = {
        "entrypoints_before": before,
        "entrypoints_after": contract["entrypoints"],
        "reason": "layers-only build (--skip-embed/--skip-cls) must not list embed/cls",
        "task_label_fixed_from": "#19 full FP16 asset build",
    }

    entries = manifest_entries(bundle)
    manifest = {
        "generated_at_unix": int(time.time()),
        "task": "#35",
        "weights_label": sidecar.get("weights", {}).get("label"),
        "weights_source": sidecar.get("weights", {}).get("source"),
        "files": entries,
        "total_output_bytes": sum(item["bytes"] for item in entries),
        "usable_asset": bool(sidecar.get("weights", {}).get("usable_asset")),
    }
    manifest_path = bundle / "bundle_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    manifest_sha = sha256_file(manifest_path)
    report["bundle_manifest_sha256"] = manifest_sha
    report["total_output_bytes"] = manifest["total_output_bytes"]
    report_path.write_text(json.dumps(report, indent=2))

    asset = next(bundle.glob("*.aimodel"))
    main_mlirb = asset / "main.mlirb"
    main_hash = asset / "main.hash"
    main_sha = sha256_file(main_mlirb)
    main_hash_raw = main_hash.read_bytes()
    table = bundle / "word_embeddings_fp16.bin"
    tokenizer_dir = bundle / "tokenizer"
    cold_summary_path = bundle / "logs" / "cold_asset_check" / "cold_summary.json"
    cold = json.loads(cold_summary_path.read_text()) if cold_summary_path.exists() else {}

    verification = {
        "date": "2026-11-11",
        "task": "#35 layers-only bundle",
        "bundle": str(bundle),
        "asset": str(asset),
        "asset_main_sha256": main_sha,
        "asset_main_bytes": main_mlirb.stat().st_size,
        "main_hash_hex": main_hash_raw.hex(),
        "main_hash_matches_main_mlirb": main_hash_raw == bytes.fromhex(main_sha),
        "asset_metadata_sha256": sha256_file(asset / "metadata.json"),
        "sidecar_metadata_sha256": sha256_file(sidecar_path),
        "word_table": {
            "present": table.is_file(),
            "bytes": table.stat().st_size if table.is_file() else None,
            "sha256": sha256_file(table) if table.is_file() else None,
        },
        "tokenizer": {
            "present": tokenizer_dir.is_dir(),
            "expected_files": [
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
            ],
            "note": "not packaged in this role bundle; available in full_build_hf_fp16/tokenizer",
        },
        "entrypoints": contract["entrypoints"],
        "function_count": 25,  # mask + layer_00..23
        "cold_summary": {
            "context_open_s": cold.get("child", {}).get("context_open_s"),
            "rss_mb": [
                cold.get("child", {}).get("before_rss_mb"),
                cold.get("child", {}).get("after_rss_mb"),
            ],
            "all_functions_load": cold.get("child", {}).get("all_functions_load"),
            "stderr_markers": cold.get("stderr_markers"),
            "manifest": [
                {
                    "any_ane_region": item.get("any_ane_region"),
                    "fully_placed_on_ane": item.get("fully_placed_on_ane"),
                    "no_gpu_activity": item.get("no_gpu_activity"),
                }
                for item in cold.get("manifest", [])
            ],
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
        "main_sha_is_ba55af2c": main_sha.startswith("ba55af2c"),
        "main_hash_matches": verification["main_hash_matches_main_mlirb"],
        "word_table_sha_5b33515c": str(verification["word_table"]["sha256"]).startswith(
            "5b33515c"
        ),
        "entrypoints_layers_only": set(contract["entrypoints"])
        == {"mask", "layer_NN"},
        "manifest_ok": verification["manifest_ok"],
        "tokenizer_present": verification["tokenizer"]["present"],
    }
    verification_path = bundle / "verification.json"
    verification_path.write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
