#!/usr/bin/env python3
"""Prepare a local-only SwiftPM workspace from the pinned downloaded archives.

No model export, Swift build, or network access is performed. Re-running refreshes
the copied manifests and sources from the same originals and archives. Requires
Python 3.12+ for tarfile's safe data extraction filter.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile


DEPLOYMENT = Path(__file__).resolve().parent
ROOT = DEPLOYMENT.parents[1]
ORIGINAL = ROOT / "coreai-models"
DOWNLOADS = ROOT / "downloads/qwen3-0.6b"
WORKSPACE = DEPLOYMENT / "swift-workspace"
DEPS = DEPLOYMENT / "swift-deps"
OPTIONAL = {"swift-xet", "yams", "swift-docc-plugin", "package-benchmark"}


def extract_archive(archive: Path, destination: Path) -> None:
    """Preserve the archive tree, stripping only its single enclosing directory."""
    with tempfile.TemporaryDirectory(prefix="swift-extract-", dir=DEPLOYMENT) as temporary:
        with tarfile.open(archive) as source:
            source.extractall(temporary, filter="data")
        entries = list(Path(temporary).iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            raise ValueError(f"Unexpected archive root: {archive}")
        shutil.copytree(entries[0], destination, dirs_exist_ok=True, symlinks=True)


def closing_paren(text: str, opening: int) -> int:
    """Locate one Swift call's final parenthesis, respecting quoted strings."""
    depth, quoted, escaped = 0, False, False
    for index in range(opening, len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
            continue
        if char == '"':
            quoted = True
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return index + 1
    raise ValueError("Unclosed Swift call")


def rewrite_manifest(path: Path, known_ids: set[str]) -> dict:
    text = path.read_text()
    changes: list[dict[str, str]] = []
    # These optional top-level blocks add unneeded packages and build targets.
    # Both are at the end of their pinned manifests.
    if path.parent.name == "hummingbird":
        text, count = re.subn(
            r'\nif Context\.environment\["ENABLE_HB_BENCHMARKS"\] != nil \{[\s\S]*\Z',
            "\n// Offline deployment: optional benchmark target omitted.\n", text,
        )
        if count != 1:
            raise ValueError("Pinned Hummingbird benchmark block changed")
        changes.append({"optional_removed": "package-benchmark"})
    if path.parent.name == "swift-configuration":
        text, count = re.subn(
            r'\nif addDoccPlugin \{[\s\S]*\Z',
            "\n// Offline deployment: optional documentation plugin omitted.\n", text,
        )
        if count != 1:
            raise ValueError("Pinned Configuration documentation block changed")
        changes.append({"optional_removed": "swift-docc-plugin"})

    # Rewrite actual URL-based dependency declarations. The xgrammar header has
    # a commented example declaration; skip comments rather than editing prose.
    edits = []
    for match in re.finditer(r'\.package\(\s*url:\s*"([^"\n]+)"', text):
        line_start = text.rfind("\n", 0, match.start()) + 1
        if text[line_start:match.start()].lstrip().startswith("//"):
            continue
        end = closing_paren(text, text.index("(", match.start()))
        identity = match.group(1).rstrip("/").rsplit("/", 1)[-1].removesuffix(".git").lower()
        if identity in OPTIONAL:
            if end < len(text) and text[end] == ",":
                end += 1
            replacement = ""
            changes.append({"optional_removed": identity})
        else:
            if identity not in known_ids:
                raise ValueError(f"Unprepared remote dependency {identity} in {path}")
            arguments = text[match.start():end]
            traits = re.search(r"\btraits:\s*(\[[^\]]*\])", arguments)
            trait_argument = f", traits: {traits.group(1)}" if traits else ""
            replacement = f'.package(path: "{DEPS / identity}"{trait_argument})'
            changes.append({"local_dependency": identity})
        edits.append((match.start(), end, replacement))
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]

    # Remove optional product references as well, leaving inactive feature
    # definitions in place. Defaults do not enable Xet or YAML.
    edits = []
    for match in re.finditer(r"\.product\(", text):
        end = closing_paren(text, text.index("(", match.start()))
        arguments = text[match.start():end]
        package = re.search(r'\bpackage:\s*"([^"]+)"', arguments)
        if package and package.group(1).lower() in OPTIONAL:
            if end < len(text) and text[end] == ",":
                end += 1
            edits.append((match.start(), end))
    for start, end in reversed(edits):
        text = text[:start] + text[end:]
    path.write_text(text)
    return {"manifest": str(path), "changes": changes}


def main() -> None:
    pins = json.loads((DOWNLOADS / "metadata/coreai-models.Package.resolved").read_text())["pins"]
    known_ids = {pin["identity"] for pin in pins}
    hashes = {}
    for line in (DOWNLOADS / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        hashes[name.lstrip("*")] = digest

    DEPS.mkdir(parents=True, exist_ok=True)
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    evidence = {"upstream_sources_modified": False, "build_started": False, "archives": [], "manifests": []}
    archive_records = [(pin["identity"], pin["state"]["revision"]) for pin in pins]
    archive_records.append(("dlpack", "bbd2f4d32427e548797929af08cfe2a9cbb3cf12"))
    for identity, revision in archive_records:
        archive = DOWNLOADS / "swift-sources" / f"{identity}-{revision}.tar.gz"
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        if digest != hashes[str(archive.relative_to(DOWNLOADS))]:
            raise ValueError(f"Archive hash mismatch: {archive}")
        destination = DEPS / identity if identity != "dlpack" else DEPS / "xgrammar/3rdparty/dlpack"
        extract_archive(archive, destination)
        evidence["archives"].append({"identity": identity, "revision": revision, "sha256": digest})

    shutil.copytree(ORIGINAL / "swift", WORKSPACE / "swift", dirs_exist_ok=True)
    for filename in ("Package.swift", "LICENSE", "README.md"):
        shutil.copy2(ORIGINAL / filename, WORKSPACE / filename)
    # Keep provenance without introducing a lockfile for the original remote graph.
    shutil.copy2(ORIGINAL / "Package.resolved", WORKSPACE / "upstream.Package.resolved")

    for package in [WORKSPACE, *(DEPS / identity for identity in sorted(known_ids))]:
        # Current Swift 6.4 supports all primary manifests. Preserve historical
        # compiler-compatibility variants without letting SwiftPM select them.
        for variant in package.glob("Package@swift-*.swift"):
            variant.rename(variant.with_name(variant.name + ".offline-original"))
        manifest = package / "Package.swift"
        shutil.copy2(manifest, package / "Package.swift.offline-original")
        evidence["manifests"].append(rewrite_manifest(manifest, known_ids))

    for name in ("swiftpm", "swift-config", "swift-security", "clang-modules", "swift-build"):
        (DEPLOYMENT / "cache" / name).mkdir(parents=True, exist_ok=True)
    (DEPLOYMENT / "swift-offline-preparation.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Prepared {len(pins)} local Swift packages plus DLPack")
    print(f"Workspace: {WORKSPACE}")
    print("No build or network access performed.")


if __name__ == "__main__":
    main()
