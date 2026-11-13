#!/usr/bin/env python3
"""#19 hard acceptance: verify the bundle and specialize every function.

Checks, in order:

1. ``bundle_manifest.json``: every recorded file exists with the recorded bytes
   and SHA-256.
2. Bundle metadata: usable real-weight asset, distinct per-layer weights,
   non-zero token-type row, external FP16 word table exists with its SHA.
3. Contract sanity: declared layer count/context and expected entrypoint names.
4. Preferred-Neural-Engine OS-runtime specialization of every function
   (``embed``, optional ``mask``, ``layer_00..N-1``, ``cls``). This is a load /
   specialization check only: no inference is executed.

Exit code 0 only when every hard check passes. ANECCompile warnings printed by
the OS runtime are captured by the caller's log (see ``run_full_build.sh``);
this script itself cannot see region-level residency.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import resource
import time
from pathlib import Path

from coreai.authoring import AIModelAsset
from coreai.runtime import ComputeUnitKind, SpecializationOptions

EXPECTED_INPUTS = {
    "embed": ["input_ids", "position_ids", "embedding_table"],
    "mask": ["attention_mask"],
    "cls": ["hidden_states"],
}
LAYER_INPUTS = ["hidden_states", "attention_mask"]


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def expected_functions(contract: dict) -> list[str]:
    layers = int(contract["layers"])
    names = ["embed"]
    if contract.get("mask_input_dtype") == "fp16_additive":
        names.append("mask")
    names.extend(f"layer_{index:02d}" for index in range(layers))
    names.append("cls")
    return names


def descriptor_summary(desc) -> dict:
    """Best-effort serialization of the runtime input/output descriptors."""
    summary = {}
    for attribute in ("input_descriptor", "output_descriptor"):
        value = getattr(desc, attribute, None)
        if value is None:
            continue
        # The runtime exposes these as bound methods, not properties.
        if callable(value):
            try:
                value = value()
            except Exception as error:  # noqa: BLE001
                summary[attribute] = f"<call failed: {type(error).__name__}: {error}>"
                continue
        try:
            items = dict(value)
        except Exception:  # noqa: BLE001 - shape of this API is not guaranteed
            summary[attribute] = repr(value)
            continue
        entries = {}
        for name, item in items.items():
            entry = {}
            for field in ("dtype", "shape", "kind", "element_type"):
                field_value = getattr(item, field, None)
                if field_value is None:
                    continue
                entry[field] = (
                    list(field_value) if field == "shape" else str(field_value)
                )
            entries[name] = entry or repr(item)
        summary[attribute] = entries
    return summary


def check_manifest(bundle: Path, manifest: dict) -> tuple[bool, list[dict]]:
    failures = []
    for item in manifest.get("files", []):
        path = bundle / item["path"]
        if not path.is_file():
            failures.append({"path": item["path"], "reason": "missing"})
            continue
        if path.stat().st_size != item["bytes"]:
            failures.append(
                {
                    "path": item["path"],
                    "reason": "size",
                    "expected": item["bytes"],
                    "actual": path.stat().st_size,
                }
            )
            continue
        actual = sha256_file(path)
        if actual != item["sha256"]:
            failures.append(
                {
                    "path": item["path"],
                    "reason": "sha256",
                    "expected": item["sha256"],
                    "actual": actual,
                }
            )
    return not failures, failures


async def specialize(
    asset_path: Path,
    functions: list[str],
    preferred: str,
    progress_path: Path | None = None,
) -> dict:
    if preferred == "ane":
        kind = ComputeUnitKind.neural_engine()
    elif preferred == "gpu":
        kind = ComputeUnitKind.gpu()
    elif preferred == "cpu":
        kind = ComputeUnitKind.cpu()
    else:
        raise SystemExit(f"unknown preferred compute unit: {preferred}")
    options = SpecializationOptions.from_preferred_compute_unit_kind(kind)
    results: dict[str, dict] = {}
    started = time.monotonic()

    def flush(complete: bool) -> None:
        if progress_path is None:
            return
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        progress_path.write_text(
            json.dumps(
                {
                    "complete": complete,
                    "preferred": str(options.preferred_compute_unit_kind),
                    "allowed": [
                        str(item) for item in options.allowed_compute_unit_kinds
                    ],
                    "elapsed_s": round(time.monotonic() - started, 2),
                    "functions": results,
                },
                indent=2,
            )
        )

    async with AIModelAsset.load(asset_path).executable(options) as model:
        for name in functions:
            begin = time.monotonic()
            try:
                function = model.load_function(name)
                desc = function.desc
                results[name] = {
                    "load_ok": True,
                    "load_s": round(time.monotonic() - begin, 3),
                    "inputs": list(desc.input_names),
                    "outputs": list(desc.output_names),
                    "descriptors": descriptor_summary(desc),
                }
            except Exception as error:  # noqa: BLE001 - recorded per function
                results[name] = {
                    "load_ok": False,
                    "load_s": round(time.monotonic() - begin, 3),
                    "error": f"{type(error).__name__}: {error}",
                }
            flush(complete=False)
    flush(complete=True)
    return {
        "preferred": str(options.preferred_compute_unit_kind),
        "allowed": [str(kind) for kind in options.allowed_compute_unit_kinds],
        "total_s": round(time.monotonic() - started, 2),
        "functions": results,
    }


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path(
            "research-evidence/bge-m3-2026-11-11/asset-build/full_build_hf_fp16"
        ),
    )
    parser.add_argument(
        "--preferred", choices=["ane", "gpu", "cpu"], default="ane"
    )
    parser.add_argument(
        "--functions",
        default=None,
        help="Comma-separated subset for a quick check (default: all).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Default: <bundle-dir>/logs/specialization_report.json",
    )
    parser.add_argument(
        "--verify-bundle-only",
        action="store_true",
        help="Hash/check the bundle and metadata only; skip AIModel.load entirely.",
    )
    parser.add_argument("--expect-layers", type=int, default=None)
    parser.add_argument("--expect-context", type=int, default=None)
    args = parser.parse_args()

    bundle = args.bundle_dir
    manifest_path = bundle / "bundle_manifest.json"
    metadata_path = bundle / "metadata.json"
    if not manifest_path.is_file() or not metadata_path.is_file():
        raise SystemExit(f"missing manifest/metadata under {bundle}")

    manifest = json.loads(manifest_path.read_text())
    bundle_meta = json.loads(metadata_path.read_text())
    contract = bundle_meta["contract"]
    weights = bundle_meta.get("weights", {})
    export_report_path = bundle / "export_report.json"
    export_report = (
        json.loads(export_report_path.read_text())
        if export_report_path.is_file()
        else {}
    )

    manifest_ok, manifest_failures = check_manifest(bundle, manifest)
    token_type = weights.get("token_type", {})
    table = weights.get("embedding_table", {})
    table_path = bundle / table.get("file", "__missing__")
    table_ok = (
        table_path.is_file()
        and table_path.stat().st_size == table.get("bytes")
        and sha256_file(table_path) == table.get("sha256")
    )
    expected = expected_functions(contract)
    if args.functions:
        expected = [name.strip() for name in args.functions.split(",") if name.strip()]

    expected_table_bytes = int(contract["vocab_size"]) * int(
        contract["hidden_size"]
    ) * 2
    per_layer_sha256 = weights.get("per_layer_sha256", {})
    embed_stats = export_report.get("graphs", {}).get("embed", {})
    int8_placeholders = embed_stats.get("int8_placeholders")
    checks = {
        "manifest_ok": manifest_ok,
        "usable_asset": bool(weights.get("usable_asset")),
        "distinct_layer_weights": bool(weights.get("distinct_layer_weights")),
        "token_type_nonzero": float(token_type.get("abs_max", 0.0)) > 1e-3,
        "token_type_not_folded": token_type.get("folded_to_zero") is False,
        "word_table_ok": table_ok,
        "word_table_expected_bytes": table.get("bytes") == expected_table_bytes,
        "per_layer_digests": len(per_layer_sha256) == int(contract["layers"]),
        "per_layer_digests_unique": len(set(per_layer_sha256.values()))
        == int(contract["layers"]),
        "context_consistent": contract["context_length"] == contract["runtime_query_len"],
        "weights_source_bound": bool(weights.get("source", {}).get("sha256")),
    }
    if embed_stats:
        checks["embedding_table_graph_input_f16"] = (
            embed_stats.get("embedding_table_input_dtype") == "float16"
        )
    if int8_placeholders is not None:
        checks["int8_placeholders_dead"] = all(
            placeholder.get("users") == 0 for placeholder in int8_placeholders
        )
    embed_weights = export_report.get("embed_weights", {})
    if embed_weights.get("token_type_sha256"):
        checks["token_type_digest_consistent"] = (
            embed_weights["token_type_sha256"]
            == token_type.get("sha256_fp16")
        )
    if args.expect_layers is not None:
        checks["expected_layers"] = int(contract["layers"]) == args.expect_layers
    if args.expect_context is not None:
        checks["expected_context"] = int(contract["context_length"]) == args.expect_context

    json_out = args.json_out or (
        bundle
        / "logs"
        / ("bundle_verify.json" if args.verify_bundle_only else "specialization_report.json")
    )
    if args.verify_bundle_only:
        report = {
            "date": "2026-11-11",
            "task": "#19 acceptance",
            "verification_mode": "bundle-only",
            "bundle": str(bundle),
            "contract": contract,
            "checks": checks,
            "manifest_failures": manifest_failures,
            "word_table": {
                "file": str(table_path),
                "bytes": table.get("bytes"),
                "sha256": table.get("sha256"),
            },
            "source_weights": weights.get("source"),
            "export_report": {
                "embed": embed_stats,
                "int8_placeholders": int8_placeholders,
                "int8_note": embed_stats.get("int8_note"),
                "asset_bytes": export_report.get("asset_bytes"),
                "end_rss_mb": export_report.get("end_rss_mb"),
            },
            "specialization": None,
        }
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2))
        print(json.dumps(checks, indent=2))
        print(f"report {json_out}")
        return 0 if all(checks.values()) else 1

    assets = sorted(bundle.glob("*.aimodel"))
    if len(assets) != 1:
        raise SystemExit(f"expected exactly one .aimodel under {bundle}, got {assets}")
    asset = assets[0]

    rss_before = rss_mb()
    specialization = await specialize(
        asset,
        expected,
        args.preferred,
        progress_path=json_out.with_name(json_out.stem + "_progress.json"),
    )
    rss_after = rss_mb()

    wiring_failures = []
    for name, result in specialization["functions"].items():
        if not result["load_ok"]:
            continue
        if name in EXPECTED_INPUTS:
            wanted = EXPECTED_INPUTS[name]
        elif name.startswith("layer_"):
            wanted = LAYER_INPUTS
        else:
            wanted = None
        if wanted is not None and result["inputs"] != wanted:
            wiring_failures.append(
                {"function": name, "expected": wanted, "actual": result["inputs"]}
            )
    checks["all_functions_load"] = all(
        result["load_ok"] for result in specialization["functions"].values()
    )
    checks["function_wiring"] = not wiring_failures

    descriptor_dtype = None
    embed_descriptors = (
        specialization["functions"]
        .get("embed", {})
        .get("descriptors", {})
        .get("input_descriptor")
    )
    if isinstance(embed_descriptors, dict):
        table_descriptor = embed_descriptors.get("embedding_table")
        if isinstance(table_descriptor, dict):
            descriptor_dtype = table_descriptor.get("dtype")
    if descriptor_dtype is not None:
        normalized = descriptor_dtype.lower().replace("_", "")
        checks["embedding_table_descriptor_f16"] = (
            "float16" in normalized or normalized.endswith("f16")
        )

    report = {
        "date": "2026-11-11",
        "task": "#19 acceptance",
        "bundle": str(bundle),
        "asset": str(asset),
        "asset_main_sha256": sha256_file(asset / "main.mlirb"),
        "asset_bytes": sum(
            path.stat().st_size for path in asset.rglob("*") if path.is_file()
        ),
        "word_table": {
            "file": str(table_path),
            "bytes": table.get("bytes"),
            "sha256": table.get("sha256"),
        },
        "source_weights": weights.get("source"),
        "contract": contract,
        "checks": checks,
        "manifest_failures": manifest_failures,
        "wiring_failures": wiring_failures,
        "specialization": specialization,
        "descriptor_embedding_table_dtype": descriptor_dtype,
        "export_report": {
            "embed": embed_stats,
            "int8_placeholders": int8_placeholders,
            "int8_note": embed_stats.get("int8_note"),
            "per_layer_weights": export_report.get("per_layer_weights"),
            "asset_bytes": export_report.get("asset_bytes"),
            "end_rss_mb": export_report.get("end_rss_mb"),
        },
        "rss_mb_before": rss_before,
        "rss_mb_after": rss_after,
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2))
    print(
        json.dumps(
            {
                **report["checks"],
                "functions": len(expected),
                "embedding_table_descriptor_dtype": descriptor_dtype,
            },
            indent=2,
        )
    )
    print(f"asset_main_sha256 {report['asset_main_sha256']}")
    print(f"word_table_sha256 {report['word_table']['sha256']}")
    print(f"rss {rss_before:.0f} -> {rss_after:.0f} MB")
    print(f"report {json_out}")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
