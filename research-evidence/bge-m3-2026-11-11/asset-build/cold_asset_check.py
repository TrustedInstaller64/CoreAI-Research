#!/usr/bin/env python3
"""Whole-asset cold load-only acceptance for a Q-B / Bidi tiled BGE-M3 asset.

Correct cold semantics (#35 correction): a Core AI asset has ONE main.mlirb
SHA, so specialization is compiled for the whole asset once. This script:

1. (optional ``--cold``) moves ONLY this asset SHA's existing cache entry to a
   caller-supplied archive on the same volume (rename; never deletes, never
   touches the old F asset's cache);
2. runs one child process that opens the preferred-ANE specialization for the
   whole asset and loads every function (no inference);
3. records ``context_open_s`` (the cold specialization window) and per-function
   handle load times, explicitly labelled warm after the cold window;
4. parses ``mpsExecutable.mpsgraphpackage/manifest.plist`` for the real ANE
   markers (#33): non-empty second ANERegionsHash segment, fullyPlacedOnANE,
   noGPUActivity, ane.calleeName, ANE_region.

Per-layer cold compiles would require 24 separate one-layer assets with
distinct SHAs (optional experiment, not Gate C); do not move the cache per
layer.

Prepared but not executed before #34/#38 freeze the builder and the user
confirms the contract.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import plistlib
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_CACHE_ROOT = Path("/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache")
EMPTY_SHA256 = "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"
LAYER_INPUTS = ["hidden_states", "attention_mask"]
EXPECTED_INPUTS = {
    "embed": ["input_ids", "position_ids", "embedding_table"],
    "mask": ["attention_mask"],
    "cls": ["hidden_states"],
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


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def parse_mpsgraph_manifest(manifest_path: Path) -> dict:
    try:
        obj = plistlib.loads(manifest_path.read_bytes())
    except Exception as error:  # noqa: BLE001 - explicit unknown
        return {"manifest": str(manifest_path), "error": f"{type(error).__name__}: {error}"}
    result: dict = {"manifest": str(manifest_path), "ane_regions": []}

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "ANERegionsHash" and isinstance(value, dict):
                    for device, digest in value.items():
                        parts = str(digest).split("_")
                        region = parts[1] if len(parts) > 1 else ""
                        result["ane_regions"].append(
                            {
                                "device": device,
                                "hash": str(digest),
                                "ane_region_non_empty": bool(region)
                                and region.upper() != EMPTY_SHA256,
                            }
                        )
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(obj)
    serialized = json.dumps(obj, default=str)
    result["marker_counts"] = {
        marker: serialized.count(marker)
        for marker in (
            "mps.fullyPlacedOnANE",
            "mps.noGPUActivity",
            "mps.ane.calleeName",
            "ANE_region",
            "aneAlignedIO",
        )
    }
    result["fully_placed_on_ane"] = result["marker_counts"]["mps.fullyPlacedOnANE"] > 0
    result["no_gpu_activity"] = result["marker_counts"]["mps.noGPUActivity"] > 0
    result["ane_callee"] = result["marker_counts"]["mps.ane.calleeName"] > 0
    result["ane_region_markers"] = result["marker_counts"]["ANE_region"] > 0
    result["any_ane_region"] = any(
        item["ane_region_non_empty"] for item in result["ane_regions"]
    )
    return result


def find_asset_cache_entries(
    cache_root: Path, asset_sha: str, namespace: str
) -> list[Path]:
    """Bucket-agnostic lookup: <root>/<os-build>/<namespace>/<asset SHA>."""
    return sorted(
        path
        for path in cache_root.glob(f"*/*/{asset_sha}")
        if path.is_dir() and path.parent.name == namespace
    )


def archive_entries(entries: list[Path], destination: Path) -> list[str]:
    destination.mkdir(parents=True, exist_ok=True)
    moved = []
    for index, entry in enumerate(entries):
        target = destination / f"{entry.parent.name}-{index}"
        if target.exists():
            raise FileExistsError(f"archive target exists: {target}")
        shutil.move(str(entry), str(target))
        moved.append(str(target))
    return moved


def parse_manifests(entries: list[Path]) -> list[dict]:
    reports = []
    for entry in entries:
        for manifest in entry.rglob("manifest.plist"):
            if "mpsgraphpackage" in str(manifest):
                reports.append(parse_mpsgraph_manifest(manifest))
    return reports


def expected_functions(bundle: Path) -> list[str]:
    contract = json.loads((bundle / "metadata.json").read_text())["contract"]
    names = ["embed"]
    if contract.get("mask_input_dtype") == "fp16_additive":
        names.append("mask")
    names.extend(f"layer_{index:02d}" for index in range(int(contract["layers"])))
    names.append("cls")
    return names


async def child_load(bundle: Path, functions: list[str], json_out: Path) -> int:
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, SpecializationOptions

    asset = next(bundle.glob("*.aimodel"))
    options = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    result = {
        "bundle": str(bundle),
        "asset": str(asset),
        "before_rss_mb": rss_mb(),
        "preferred": str(options.preferred_compute_unit_kind),
        "allowed": [str(kind) for kind in options.allowed_compute_unit_kinds],
        "functions": {},
    }
    started = time.monotonic()
    try:
        async with AIModelAsset.load(asset).executable(options) as model:
            result["context_open_s"] = round(time.monotonic() - started, 3)
            for name in functions:
                begin = time.monotonic()
                try:
                    loaded = model.load_function(name)
                    desc = loaded.desc
                    result["functions"][name] = {
                        "load_ok": True,
                        "load_s": round(time.monotonic() - begin, 3),
                        "load_kind": (
                            "cold_context" if name == functions[0] else "warm_handle"
                        ),
                        "inputs": list(desc.input_names),
                        "outputs": list(desc.output_names),
                    }
                except Exception as error:  # noqa: BLE001 - recorded
                    result["functions"][name] = {
                        "load_ok": False,
                        "load_s": round(time.monotonic() - begin, 3),
                        "load_kind": (
                            "cold_context" if name == functions[0] else "warm_handle"
                        ),
                        "error": f"{type(error).__name__}: {error}",
                    }
    except Exception as error:  # noqa: BLE001 - recorded
        result["context_error"] = f"{type(error).__name__}: {error}"
        result["context_open_s"] = None
    result["total_s"] = round(time.monotonic() - started, 2)
    result["after_rss_mb"] = rss_mb()
    result["all_functions_load"] = all(
        item["load_ok"] for item in result["functions"].values()
    ) and bool(result["functions"])
    result["wiring"] = {
        name: item.get("inputs")
        for name, item in result["functions"].items()
        if item.get("load_ok")
    }
    connectivity_failures = []
    for name, inputs in result["wiring"].items():
        if name in EXPECTED_INPUTS and inputs != EXPECTED_INPUTS[name]:
            connectivity_failures.append(name)
        elif name.startswith("layer_") and inputs != LAYER_INPUTS:
            connectivity_failures.append(name)
    result["wiring_ok"] = not connectivity_failures
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["all_functions_load"] and result["wiring_ok"] else 1


def count_markers(log_path: Path) -> dict:
    text = log_path.read_text(errors="replace")
    return {
        "f32_io_warnings": text.count("F32 I/Os not supported"),
        "topological_sort": text.count("Couldn't do topological sort"),
        "anecompile_failed_blocks": text.count("ANECCompile() FAILED"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Archive this asset SHA's cache entry once before the child run.",
    )
    parser.add_argument("--archive-cache-dir", type=Path, default=None)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--namespace", default="org.python.python")
    parser.add_argument("--functions", default="all")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--child-json", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    bundle = args.bundle_dir.resolve()
    asset = next(bundle.glob("*.aimodel"))
    asset_sha = sha256_file(asset / "main.mlirb")
    out_dir = args.out_dir or (bundle / "logs" / "cold_asset_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.functions == "all":
        functions = expected_functions(bundle)
    else:
        functions = [item.strip() for item in args.functions.split(",") if item.strip()]

    if args.child:
        if args.child_json is None:
            parser.error("--child requires --child-json")
        return asyncio.run(child_load(bundle, functions, args.child_json))

    archived_before = []
    if args.cold:
        if args.archive_cache_dir is None:
            parser.error("--cold requires --archive-cache-dir")
        existing = find_asset_cache_entries(
            args.cache_root, asset_sha, args.namespace
        )
        if existing:
            target = args.archive_cache_dir / asset_sha / "pre_cold"
            archived_before = archive_entries(existing, target)
        else:
            print("[cold] no cache entry for this asset SHA (already cold)", flush=True)

    log_path = out_dir / "child.log"
    child_json = out_dir / "child.json"
    env = dict(os.environ)
    env["USE_OS_COREAI"] = "1"
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--bundle-dir",
        str(bundle),
        "--child",
        "--child-json",
        str(child_json),
        "--functions",
        args.functions,
        "--out-dir",
        str(out_dir),
    ]
    started = time.monotonic()
    with log_path.open("w") as log:
        process = subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, env=env
        )
    wall_s = round(time.monotonic() - started, 2)
    child = json.loads(child_json.read_text()) if child_json.is_file() else {}
    markers = count_markers(log_path)

    entries_after = find_asset_cache_entries(
        args.cache_root, asset_sha, args.namespace
    )
    manifests = parse_manifests(entries_after)
    summary = {
        "bundle": str(bundle),
        "asset_main_sha256": asset_sha,
        "cold_requested": args.cold,
        "archived_cache_before": archived_before,
        "cache_root": str(args.cache_root),
        "namespace": args.namespace,
        "cache_entries_after": [str(path) for path in entries_after],
        "process_returncode": process.returncode,
        "wall_s": wall_s,
        "stderr_markers": markers,
        "child": child,
        "manifest": manifests,
        "per_function_loads_are": "warm_handle after the single cold specialization window",
    }
    summary_path = out_dir / "cold_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            {
                "returncode": process.returncode,
                "cold_requested": args.cold,
                "context_open_s": child.get("context_open_s"),
                "rss": [child.get("before_rss_mb"), child.get("after_rss_mb")],
                "all_functions_load": child.get("all_functions_load"),
                "wiring_ok": child.get("wiring_ok"),
                "stderr": markers,
                "manifest_any_ane_region": [m.get("any_ane_region") for m in manifests],
                "manifest_fully_placed": [
                    m.get("fully_placed_on_ane") for m in manifests
                ],
                "summary": str(summary_path),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0 if process.returncode == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
