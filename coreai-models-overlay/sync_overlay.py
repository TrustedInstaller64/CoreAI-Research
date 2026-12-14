#!/usr/bin/env python3
"""Sync BGE-M3 custom overlay files with an upstream apple/coreai-models checkout.

Uses Python 3 standard library only so it runs in any clean checkout without venv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

UPSTREAM_REPO = "https://github.com/apple/coreai-models.git"
UPSTREAM_COMMIT = "7fd2063f3ceeba2df21f22eb844e920673aaa1fa"

OVERLAY_FILES: tuple[str, ...] = (
    "models/bge_m3/export.py",
    "models/bge_m3/README.md",
    "python/src/coreai_models/models/ios/xlmr_encoder.py",
    "python/tests/test_model_units/test_models/test_ios_layers/test_xlmr_encoder.py",
)

OVERLAY_ROOT = Path(__file__).resolve().parent
REPO_ROOT = OVERLAY_ROOT.parent


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def check_overlay(target_dir: Path) -> int:
    """Compare SHA-256 of all overlay files against target_dir."""
    if not target_dir.is_dir():
        print(f"ERROR: target directory does not exist: {target_dir}", file=sys.stderr)
        return 2

    matched = 0
    results: list[dict[str, str]] = []
    for rel in OVERLAY_FILES:
        src = OVERLAY_ROOT / rel
        dst = target_dir / rel
        if not src.is_file():
            status = "MISSING_OVERLAY"
            src_hash = ""
            dst_hash = _sha256_file(dst) if dst.is_file() else ""
        elif not dst.is_file():
            status = "MISSING_TARGET"
            src_hash = _sha256_file(src)
            dst_hash = ""
        else:
            src_hash = _sha256_file(src)
            dst_hash = _sha256_file(dst)
            if src_hash == dst_hash:
                status = "MATCH"
                matched += 1
            else:
                status = "DIFF"
        results.append({"file": rel, "status": status, "overlay_sha256": src_hash, "target_sha256": dst_hash})
        print(f"[{status}] {rel}")

    summary = f"{matched}/{len(OVERLAY_FILES)} MATCH (upstream {UPSTREAM_REPO}@{UPSTREAM_COMMIT[:12]})"
    print(summary)
    return 0 if matched == len(OVERLAY_FILES) else 1


def sync_files(src_root: Path, dst_root: Path, *, direction: str, dry_run: bool) -> int:
    """Copy OVERLAY_FILES from src_root to dst_root."""
    if not src_root.is_dir():
        print(f"ERROR: source directory does not exist: {src_root}", file=sys.stderr)
        return 2
    if not dst_root.is_dir():
        print(f"ERROR: target directory does not exist: {dst_root}", file=sys.stderr)
        return 2

    missing = [rel for rel in OVERLAY_FILES if not (src_root / rel).is_file()]
    if missing:
        for rel in missing:
            print(f"ERROR: missing source file ({direction}): {src_root / rel}", file=sys.stderr)
        return 2

    copied = 0
    unchanged = 0
    for rel in OVERLAY_FILES:
        src = src_root / rel
        dst = dst_root / rel
        if dst.is_file() and _sha256_file(src) == _sha256_file(dst):
            print(f"[UNCHANGED] {rel}")
            unchanged += 1
            continue
        action = "WOULD_COPY" if dry_run else "COPIED"
        print(f"[{action}] {rel} ({src} -> {dst})")
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        copied += 1

    print(
        json.dumps(
            {
                "direction": direction,
                "dry_run": dry_run,
                "copied": copied,
                "unchanged": unchanged,
                "total": len(OVERLAY_FILES),
            }
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check or sync BGE-M3 custom overlay files with apple/coreai-models."
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=REPO_ROOT / "coreai-models",
        help="Path to local apple/coreai-models clone (default: <repo_root>/coreai-models)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify SHA-256 parity between overlay and target-dir (default).",
    )
    mode.add_argument(
        "--apply",
        action="store_true",
        help="Copy overlay files into --target-dir.",
    )
    mode.add_argument(
        "--pull",
        action="store_true",
        help="Pull updated files from --target-dir back into overlay.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview --apply / --pull changes without writing files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    target_dir = args.target_dir.resolve()

    if args.apply:
        return sync_files(OVERLAY_ROOT, target_dir, direction="apply", dry_run=args.dry_run)
    if args.pull:
        return sync_files(target_dir, OVERLAY_ROOT, direction="pull", dry_run=args.dry_run)
    return check_overlay(target_dir)


if __name__ == "__main__":
    raise SystemExit(main())
