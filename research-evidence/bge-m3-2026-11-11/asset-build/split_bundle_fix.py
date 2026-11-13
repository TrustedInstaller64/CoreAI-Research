#!/usr/bin/env python3
"""Correct a role bundle's sidecar entrypoints, task label, manifest and SHA.

File-level only (no asset load). Usage:

    python split_bundle_fix.py --bundle <dir> --task "#35 ..." \
      --entrypoints '{"embed": [...], "cls": [...]}' --function-count 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--entrypoints", required=True)
    parser.add_argument("--function-count", type=int, required=True)
    args = parser.parse_args()

    bundle = args.bundle.resolve()
    entrypoints = json.loads(args.entrypoints)
    sidecar_path = bundle / "metadata.json"
    sidecar = json.loads(sidecar_path.read_text())
    before = dict(sidecar["contract"].get("entrypoints", {}))
    sidecar["contract"]["entrypoints"] = entrypoints
    sidecar_path.write_text(json.dumps(sidecar, indent=2))

    report_path = bundle / "export_report.json"
    report = json.loads(report_path.read_text())
    report["task"] = args.task
    report["bundle_corrections"] = {
        "entrypoints_before": before,
        "entrypoints_after": entrypoints,
        "reason": "builder template lists entrypoints unconditionally",
        "task_label_fixed_from": "#19 full FP16 asset build",
    }

    entries = []
    for path in sorted(bundle.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(bundle).as_posix()
        if relative in EXCLUDED_NAMES:
            continue
        if path.name.startswith("manifest_regen") or path.name.endswith(".partial"):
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
    main_sha = sha256_file(main_mlirb)
    main_hash = (asset / "main.hash").read_bytes()
    table = bundle / "word_embeddings_fp16.bin"
    cold_path = bundle / "logs" / "cold_asset_check" / "cold_summary.json"
    cold = json.loads(cold_path.read_text()) if cold_path.is_file() else {}
    cold_manifest = cold.get("manifest", [])
    verification = {
        "date": "2026-11-11",
        "task": args.task,
        "bundle": str(bundle),
        "asset": str(asset),
        "asset_main_sha256": main_sha,
        "asset_main_bytes": main_mlirb.stat().st_size,
        "main_hash_hex": main_hash.hex(),
        "main_hash_matches_main_mlirb": main_hash == bytes.fromhex(main_sha),
        "sidecar_metadata_sha256": sha256_file(sidecar_path),
        "asset_metadata_sha256": sha256_file(asset / "metadata.json"),
        "word_table": {
            "present": table.is_file(),
            "bytes": table.stat().st_size if table.is_file() else None,
            "sha256": sha256_file(table) if table.is_file() else None,
        },
        "entrypoints": entrypoints,
        "function_count": args.function_count,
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
                    key: item.get(key)
                    for key in (
                        "any_ane_region",
                        "fully_placed_on_ane",
                        "no_gpu_activity",
                        "ane_callee",
                        "ane_region_markers",
                        "marker_counts",
                    )
                }
                for item in cold_manifest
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
        "main_hash_matches": verification["main_hash_matches_main_mlirb"],
        "word_table_sha_5b33515c": str(verification["word_table"]["sha256"]).startswith(
            "5b33515c"
        ),
        "manifest_ok": verification["manifest_ok"],
        "cold_fully_placed": (
            any(item.get("fully_placed_on_ane") for item in cold_manifest)
            if cold_manifest
            else None
        ),
    }
    (bundle / "verification.json").write_text(json.dumps(verification, indent=2))
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
