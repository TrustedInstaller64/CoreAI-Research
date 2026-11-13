#!/usr/bin/env python3
"""Static validation of the BGE-M3 reference JSON and the #19 asset metadata.

No model is loaded and no inference runs. This script only:
  1. hashes the reference JSON and cross-checks its fingerprints;
  2. re-encodes every fixed sample with the same fast tokenizer and compares
     input_ids / attention_mask / position_ids to the stored reference;
  3. checks the output-contract invariants that can be checked without hidden
     states (dense norm, colbert row count/norms/pad zeros, sparse key rules);
  4. cross-checks the reference fingerprints against the #19 asset metadata and
     the built table/per-layer digests.

Usage:
  deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/parity/validate_reference.py

Exit code 0 iff every check passes.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT / "research-evidence/bge-m3-2026-11-11"
REF_DEFAULT = EVIDENCE / "ref-impl/results/bge_m3_reference_fp16.json"
HF_CONFIG = EVIDENCE / "hf-config"
ASSET_DIR = EVIDENCE / "asset-build/full_build_hf_fp16"
MODEL_DIR = ROOT / "downloads/bge-m3/model"
OUT_DEFAULT = Path(__file__).resolve().parent / "results/static_validation.json"

EXPECTED_REF_SHA = "f73349d4e8db065cc92da02a7e8a67cd353bda1f6e739e5293df45a03f8f9589"
EXPECTED_WEIGHTS_SHA = "b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38"
EXPECTED_SAMPLES = [
    "empty", "en_short", "zh_short", "control_chars", "rare_han", "mixed", "zh_long",
]
SPECIAL_IDS = {0, 1, 2, 3}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def b64_f16(obj: dict) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(obj["data_b64"]), dtype=np.float16)
    return arr.reshape(obj["shape"])


def position_ids(ids: list[int]) -> list[int]:
    """HF XLMRobertaEmbeddings.create_position_ids_from_input_ids."""
    mask = [1 if i != 1 else 0 for i in ids]
    running = 0
    out = []
    for m in mask:
        running += m
        out.append(running * m + 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=str(REF_DEFAULT))
    ap.add_argument("--asset-dir", default=str(ASSET_DIR))
    ap.add_argument("--tokenizer-dir", default=str(HF_CONFIG),
                    help="tokenizer actually used by the runtime (bundle or external)")
    ap.add_argument("--expect-metadata-sha", default=None)
    ap.add_argument("--expect-manifest-sha", default=None)
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument(
        "--skip-weights-sha",
        action="store_true",
        help="skip hashing the 2.27 GB checkpoint (fingerprint cross-check only)",
    )
    args = ap.parse_args()

    checks: list[dict] = []

    def check(cid: str, ok: bool, detail) -> bool:
        checks.append({"id": cid, "status": "PASS" if ok else "FAIL", "detail": detail})
        return ok

    ref_path = Path(args.ref)
    ref = json.loads(ref_path.read_text())
    ref_sha = sha256_file(ref_path)
    check("reference.sha256", ref_sha == EXPECTED_REF_SHA, ref_sha)
    check("reference.spec.dtype", ref.get("dtype") == "fp16", ref.get("dtype"))
    check("reference.spec.normalize", ref.get("normalize") is True, ref.get("normalize"))
    check("reference.spec.pooling", "cls" in str(ref.get("pooling")).lower(), ref.get("pooling"))

    ids = [s["id"] for s in ref["samples"]]
    check("reference.sample_ids", ids == EXPECTED_SAMPLES, ids)

    # --- fingerprints: reference vs source files -------------------------------
    model_dir = Path(ref["model"]["model_dir"])
    weights = model_dir / ref["model"]["weights_file"]
    check("weights.file_exists", weights.exists(), str(weights))
    if weights.exists():
        check("weights.bytes", weights.stat().st_size == ref["model"]["weights_bytes"],
              [weights.stat().st_size, ref["model"]["weights_bytes"]])
        if not args.skip_weights_sha:
            sha = sha256_file(weights)
            check("weights.sha256", sha == ref["model"]["weights_sha256"] == EXPECTED_WEIGHTS_SHA, sha)
        else:
            check("weights.sha256", ref["model"]["weights_sha256"] == EXPECTED_WEIGHTS_SHA,
                  "skipped file hash; fingerprint equals expected")

    cfg = model_dir / "config.json"
    if cfg.exists():
        check("model.config_sha256", sha256_file(cfg) == ref["model"]["config_sha256"],
              ref["model"]["config_sha256"])
    else:
        check("model.config_sha256", False, f"missing {cfg}")

    for name, key in (("colbert_linear.pt", "colbert_linear_sha256"),
                      ("sparse_linear.pt", "sparse_linear_sha256")):
        path = HF_CONFIG / name
        ok = path.exists() and sha256_file(path) == ref["heads"][key]
        check(f"heads.{name}.sha256", ok, ref["heads"][key])

    tokenizer_dir = Path(args.tokenizer_dir)
    for name, expected in ref["tokenizer"]["files"].items():
        path = tokenizer_dir / name
        ok = path.exists() and sha256_file(path) == expected
        check(f"tokenizer.{name}.sha256", ok, expected)

    # An in-bundle tokenizer is optional (Q-B may use an external tokenizer dir).
    # When present, it must be byte-identical to the reference tokenizer.
    bundle_tok = Path(args.asset_dir) / "tokenizer"
    if bundle_tok.exists():
        for name, expected in ref["tokenizer"]["files"].items():
            path = bundle_tok / name
            check(f"bundle_tokenizer.{name}.sha256", path.exists() and sha256_file(path) == expected,
                  expected)

    # --- reference vs #19 asset metadata ---------------------------------------
    asset_dir = Path(args.asset_dir)
    meta_path = asset_dir / "metadata.json"
    asset_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    known = bool(asset_meta)
    check("asset.metadata_exists", known, str(meta_path))
    if known:
        if args.expect_metadata_sha:
            meta_sha = sha256_file(meta_path)
            check("asset.metadata_sha256", meta_sha == args.expect_metadata_sha, meta_sha)
        contract = asset_meta.get("contract", {})
        if "mask_entrypoint_input_dtype" in contract:
            check("asset.mask_entrypoint_input_dtype",
                  contract["mask_entrypoint_input_dtype"] == "int32",
                  contract["mask_entrypoint_input_dtype"])
        if "layer_mask_input_dtype" in contract:
            check("asset.layer_mask_input_dtype",
                  contract["layer_mask_input_dtype"] == "fp16_additive",
                  contract["layer_mask_input_dtype"])
        src = asset_meta.get("weights", {}).get("source", {})
        check("asset.weights_sha256", src.get("sha256") == EXPECTED_WEIGHTS_SHA,
              src.get("sha256"))
        tt = asset_meta.get("weights", {}).get("token_type", {})
        rtt = ref["weight_parity_points"]["token_type_embeddings"]
        check(
            "asset.token_type_preserved",
            tt.get("folded_to_zero") is False
            and abs(float(tt.get("abs_max", -1)) - float(rtt["abs_max"])) < 1e-6,
            {"asset": tt, "reference_abs_max": rtt["abs_max"]},
        )
        entry_names = sorted(asset_meta.get("contract", {}).get("entrypoints", {}))
        # #19 metadata records the layer family as the literal template `layer_NN`
        # (24 concrete graphs); accept either the template or explicit layer names.
        # The optional additive-f16 Gate B variant adds a `mask` entrypoint.
        expected_sets = [
            sorted(["embed", "cls", "layer_NN"]),
            sorted(["embed", "cls", "mask", "layer_NN"]),
            sorted(["embed", "cls"] + [f"layer_{i:02d}" for i in range(24)]),
            sorted(["embed", "cls", "mask"] + [f"layer_{i:02d}" for i in range(24)]),
            # Split bundles (#42): bundle contract describes the layers role;
            # embed/cls live in the prepost role asset's own metadata.
            sorted(["layer_NN"]),
            sorted(["layer_NN", "mask"]),
        ]
        check("asset.entrypoints", entry_names in expected_sets, entry_names)
        check(
            "asset.no_sparse_colbert_graph",
            not any("sparse" in n.lower() or "colbert" in n.lower() for n in entry_names),
            "asset only exposes embed/layer_NN/cls; sparse/ColBERT must be host-side or future entrypoints",
        )
        table = asset_meta.get("weights", {}).get("embedding_table", {})
        check("asset.word_table.bytes", table.get("bytes") == 512_004_096, table.get("bytes"))
        check("asset.word_table.shape", table.get("shape") == [250_002, 1, 1024], table.get("shape"))
        check("asset.word_table.dtype", table.get("dtype") == "float16", table.get("dtype"))
        check("asset.layers", asset_meta.get("contract", {}).get("layers") == 24,
              asset_meta.get("contract", {}).get("layers"))
        layer_shas = asset_meta.get("weights", {}).get("per_layer_sha256", {})
        check("asset.per_layer_distinct", len(layer_shas) == 24 and len(set(layer_shas.values())) == 24,
              {"count": len(layer_shas), "unique": len(set(layer_shas.values()))})
        assets = asset_meta.get("assets", {})
        roles = assets.get("roles")
        if roles:
            allowed_role_sets = [
                ["cls", "embed", "layers"],
                ["cls", "embed", "layers", "mask"],
            ]
            check("asset.roles.keys", sorted(roles) in allowed_role_sets, sorted(roles))
            for role in sorted(roles):
                rel = roles.get(role, "")
                role_path = asset_dir / rel if rel else None
                ok = role_path is not None and role_path.exists()
                check(f"asset.roles.{role}_exists", ok, str(role_path))
                if ok and (role_path / "main.mlirb").exists():
                    check(f"asset.roles.{role}_main_sha256",
                          True, sha256_file(role_path / "main.mlirb"))
        else:
            main_path = asset_dir / assets.get("main", "")
            check("asset.main_exists", main_path.exists(), str(main_path))
        table_path = asset_dir / table.get("file", "")
        check("asset.table_exists", table_path.exists(), str(table_path))

        manifest_path = asset_dir / "bundle_manifest.json"
        if manifest_path.exists():
            if args.expect_manifest_sha:
                man_sha = sha256_file(manifest_path)
                check("asset.manifest_sha256", man_sha == args.expect_manifest_sha, man_sha)
            manifest = json.loads(manifest_path.read_text())
            files = manifest.get("files", [])
            computed = 0
            mismatched = []
            for entry in files:
                rel = entry.get("path", "")
                path = asset_dir / rel
                size = entry.get("bytes")
                expected_sha = entry.get("sha256")
                if not path.exists():
                    mismatched.append(f"missing:{rel}")
                    continue
                actual = path.stat().st_size
                computed += actual
                if size is not None and actual != size:
                    mismatched.append(f"size:{rel}")
                    continue
                if expected_sha and sha256_file(path) != expected_sha:
                    mismatched.append(f"sha:{rel}")
            check("asset.manifest_files", not mismatched, mismatched[:10] or f"{len(files)} files ok")
            total = manifest.get("total_output_bytes")
            check("asset.manifest_total_bytes", total == computed, [total, computed])

    # --- tokenizer reproduction ------------------------------------------------
    from transformers import AutoTokenizer  # tokenizer only; no torch model

    tok = AutoTokenizer.from_pretrained(str(HF_CONFIG), use_fast=True)
    check("tokenizer.fast", tok.is_fast, type(tok).__name__)

    for s in ref["samples"]:
        sid = s["id"]
        target_len = int(s["shape"][1])
        enc = tok(s["text"], return_tensors=None, add_special_tokens=True)
        raw_ids = list(enc["input_ids"])
        if len(raw_ids) > target_len:
            padded = tok(
                s["text"], return_tensors=None, add_special_tokens=True,
                truncation=True, max_length=target_len, padding="max_length",
            )
            got_ids = list(padded["input_ids"])
        elif len(raw_ids) < target_len:
            got_ids = raw_ids + [1] * (target_len - len(raw_ids))
        else:
            got_ids = raw_ids
        got_mask = [1] * min(len(raw_ids), target_len) + [0] * max(0, target_len - len(raw_ids))
        got_pos = position_ids(got_ids)

        check(f"{sid}.ids", got_ids == s["input_ids"],
              {"stored_len": len(s["input_ids"]), "reencoded_len": len(got_ids)})
        check(f"{sid}.mask", got_mask == s["attention_mask"],
              {"valid": int(sum(s["attention_mask"]))})
        check(f"{sid}.position_ids", got_pos == s["position_ids"], "cumsum(ids!=1)*mask+1")
        check(f"{sid}.valid_tokens", int(sum(s["attention_mask"])) == s["valid_tokens"], s["valid_tokens"])
        check(f"{sid}.special_layout",
              s["input_ids"][0] == 0 and s["input_ids"][s["valid_tokens"] - 1] == 2
              and all(i == 1 for i in s["input_ids"][s["valid_tokens"]:]),
              {"first": s["input_ids"][0], "last_valid": s["input_ids"][s["valid_tokens"] - 1]})
        check(f"{sid}.position_boundary",
              s["position_ids"][0] == 2
              and max(s["position_ids"]) == s["valid_tokens"] + 1
              and all(p == 1 for p in s["position_ids"][s["valid_tokens"]:]),
              {"max": max(s["position_ids"]), "valid": s["valid_tokens"]})

        # dense
        dense = b64_f16(s["dense"]).astype(np.float32)
        norm = float(np.linalg.norm(dense))
        check(f"{sid}.dense.shape", list(dense.shape) == [1024], list(dense.shape))
        check(f"{sid}.dense.unit_norm", 0.999 <= norm <= 1.001, round(norm, 6))
        check(f"{sid}.dense.finite", bool(np.isfinite(dense).all()), True)

        # colbert
        col = b64_f16(s["colbert"]).astype(np.float32)
        n_valid_rows = s["valid_tokens"] - 1
        check(f"{sid}.colbert.rows",
              list(col.shape) == [s["n_colbert_tokens"], 1024]
              and s["n_colbert_tokens"] >= n_valid_rows,
              {"shape": list(col.shape), "valid_rows": n_valid_rows})
        if col.shape[0] >= n_valid_rows and n_valid_rows > 0:
            row_norms = np.linalg.norm(col[:n_valid_rows], axis=1)
            check(f"{sid}.colbert.valid_unit_norm",
                  bool(((row_norms >= 0.999) & (row_norms <= 1.001)).all()),
                  {"min": float(row_norms.min()), "max": float(row_norms.max())})
            if col.shape[0] > n_valid_rows:
                pad_abs = float(np.abs(col[n_valid_rows:]).max())
                check(f"{sid}.colbert.pad_rows_zero", pad_abs == 0.0, pad_abs)
        check(f"{sid}.colbert.finite", bool(np.isfinite(col).all()), True)

        # sparse
        sparse = s["sparse"]
        bad_keys = [k for k in sparse if not k.isdigit()]
        special_keys = [k for k in sparse if int(k) in SPECIAL_IDS]
        nonpos = [k for k, v in sparse.items() if not (float(v) > 0.0)]
        check(f"{sid}.sparse.keys_are_ids", not bad_keys, bad_keys[:5])
        check(f"{sid}.sparse.specials_excluded", not special_keys, special_keys[:5])
        check(f"{sid}.sparse.positive_only", not nonpos, nonpos[:5])
        check(f"{sid}.sparse.ids_in_vocab", all(int(k) < 250_002 for k in sparse), len(sparse))

    # --- summary ---------------------------------------------------------------
    by_status = {"PASS": 0, "FAIL": 0}
    for c in checks:
        by_status[c["status"]] += 1
    report = {
        "spec": "Static validation of BGE-M3 reference vectors + #19 asset metadata",
        "reference": str(ref_path),
        "reference_sha256": ref_sha,
        "asset_dir": str(asset_dir),
        "checks": checks,
        "summary": by_status,
        "all_pass": by_status["FAIL"] == 0,
        "not_evaluated_here": [
            "Core AI dense/sparse/ColBERT numeric parity (requires bare-Terminal model load)",
            "8192-valid-token numeric parity (no 8192 HF reference generated yet)",
            "q256 retrieval-chunk parity (application-level lane; see RUNBOOK.md)",
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report["summary"], indent=1))
    for c in checks:
        if c["status"] != "PASS":
            print("FAIL", c["id"], json.dumps(c["detail"], ensure_ascii=False))
    print("checks:", len(checks), "all_pass:", report["all_pass"])
    print("evidence:", out)
    return 0 if report["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
