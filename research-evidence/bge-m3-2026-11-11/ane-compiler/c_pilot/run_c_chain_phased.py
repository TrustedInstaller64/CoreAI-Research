#!/usr/bin/env python3
"""Phased 24-layer C chain: 4 single-layer C assets per process.

Each phase runs in a fresh Python process (max 4 ANE contexts), reading and
writing BC1S hidden dumps. Caches are archived before each phase so every
asset is specialized fresh (avoids the recurring _GenericObjCError on cached
contexts). Finally cls is applied and a judge-compatible manifest is written.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/run_c_chain_phased.py
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

EVID = Path("/Users/TrustedInstaller/Documents/CoreAI/research-evidence/bge-m3-2026-11-11")
ASSETS = EVID / "ane-compiler/c_pilot/assets"
PHASE = EVID / "ane-compiler/c_pilot/run_c_phase.py"
CLS = EVID / "ane-compiler/c_pilot/run_c_cls.py"
REF = EVID / "parity/results/exact8192_gate/ref_exact8192.json"
EMB = EVID / "parity/results/exact8192_gate/layers/emb_zh_exact8192.f16"
OUT = EVID / "parity/results/exact8192_gate/asset_cchain_phased"
LOGS = EVID / "parity/results/logs"
CACHE = Path("/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache/26A434")
ARCH = Path("/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache-archive/c_phased_2026-11-12")
SEQ = 8192
PHASES = [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]


def archive_layer_caches(indices):
    ARCH.mkdir(parents=True, exist_ok=True)
    for index in indices:
        asset = ASSETS / f"layer{index:02d}_vec_b256_s{SEQ}.aimodel"
        h = (asset / "main.hash").read_bytes().hex()
        for ns in ("org.python.python", "coreai"):
            p = CACHE / ns / h
            if p.exists():
                d = ARCH / ns
                d.mkdir(parents=True, exist_ok=True)
                shutil.move(str(p), str(d / h))


def run_phase(start, end, hidden_in, hidden_out, layout_in, tag, retry=True):
    log = LOGS / f"c_phase_{tag}_{start:02d}_{end:02d}.log"
    cmd = [sys.executable, str(PHASE), "--start", str(start), "--end", str(end),
           "--hidden-in", str(hidden_in), "--hidden-out", str(hidden_out),
           "--layout-in", layout_in, "--assets-dir", str(ASSETS)]
    for attempt in (1, 2):
        with log.open("a") as fh:
            fh.write(f"== attempt {attempt} {time.strftime('%H:%M:%S')} ==\n")
            fh.flush()
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            return True
        if attempt == 1:
            print(f"phase {start}-{end} failed (rc={rc}); archiving and retrying", flush=True)
            archive_layer_caches(range(start, end))
    return False


def main() -> int:
    global ASSETS, OUT, ARCH
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-phase", type=int, default=0)
    ap.add_argument("--assets-dir", default=str(ASSETS))
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--archive-tag", default="c_phased")
    args = ap.parse_args()
    ASSETS = Path(args.assets_dir)
    OUT = Path(args.out_dir)
    ARCH = Path("/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache-archive") / args.archive_tag
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    phases = PHASES[args.start_phase:]
    archive_layer_caches(range(4 * args.start_phase, 24))
    ref = json.loads(REF.read_text())
    sample = next(x for x in ref["samples"] if x["id"] == "zh_exact8192")
    t0 = time.time()
    if args.start_phase == 0:
        hidden_in = EMB
        layout_in = "rowmajor"
    else:
        hidden_in = OUT / f"hidden_after_{4 * args.start_phase:02d}.f16"
        layout_in = "bc1s"
    for start, end in phases:
        hidden_out = OUT / (f"hidden_after_{end:02d}.f16" if end < 24 else "hidden_zh_exact8192.f16")
        print(f"phase {start}-{end}", flush=True)
        if not run_phase(start, end, hidden_in, hidden_out, layout_in, ARCH.name):
            print(f"phase {start}-{end} failed twice", flush=True)
            return 4
        hidden_in = hidden_out
        layout_in = "bc1s"
    dense_path = OUT / "dense_zh_exact8192.f16"
    rc = subprocess.run([sys.executable, str(CLS), "--hidden-in", str(hidden_in),
                         "--dense-out", str(dense_path)],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(rc.stdout.decode(errors="replace").strip(), flush=True)
    if rc.returncode != 0:
        return 5
    total = time.time() - t0
    dense = np.fromfile(dense_path, dtype=np.float16)
    manifest = {
        "spec": "C chain phased (6 x 4 single-layer vec-blocked assets) - Python Core AI runtime",
        "compute": "ANE preferred (AIModelAsset.executable; no residency claim)",
        "padded_length": SEQ,
        "hidden_size": 1024,
        "embedding_table": str(EVID / "asset-build/bge_m3_multi_asset_fp16/word_embeddings_fp16.bin"),
        "reference": str(REF),
        "hidden_layout": "row-major float16 little-endian, shape (1,1024,1,8192)",
        "dense_layout": "float16 little-endian, shape (1024)",
        "mask_mode": "cpu-host additive f16 (1,S,1,1)",
        "evidence_boundary": "6 phases x 4 single-layer C assets; sparse/ColBERT host CPU heads",
        "phases": [list(p) for p in PHASES],
        "samples": [{
            "id": "zh_exact8192", "kind": "reference",
            "valid_tokens": int(sample["valid_tokens"]),
            "max_length": int(sample["valid_tokens"]),
            "token_count": int(sample["valid_tokens"]), "truncated": False,
            "position_max": int(max(sample["position_ids"])),
            "dense_file": "dense_zh_exact8192.f16",
            "hidden_file": "hidden_zh_exact8192.f16",
            "dense_shape": [1024], "hidden_shape": [1, 1024, 1, SEQ],
            "dense_norm": float(np.linalg.norm(dense.astype(np.float32))),
            "infer_seconds": total,
        }],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"total_s": round(total, 1), "dense_norm": manifest["samples"][0]["dense_norm"],
                      "out": str(OUT)}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
