#!/usr/bin/env python3
"""Build a 24-layer C (vec-blocked exact online softmax) layers asset.

Runs the production BGE-M3 exporter with --attention-mode blocked, but patches
XLMRobertaEncoderLayerForiOS.__init__ so every layer's SDPA is replaced by
VectorizedBlockedSDPA(16, 64, 256). No upstream source is modified.

Usage (same flags as the production exporter):
  USE_OS_COREAI=1 PYTHONPATH=coreai-models/python/src \
    deployment/qwen3-0.6b/venv/bin/python \
    research-evidence/bge-m3-2026-11-11/ane-compiler/c_pilot/export_c_layers24.py \
    --weights-file downloads/bge-m3/model/pytorch_model.bin \
    --seq 8192 --layers 24 --distinct-layer-weights \
    --attention-mode blocked --mask-mode additive_f16 \
    --skip-embed --skip-cls \
    --output-dir research-evidence/bge-m3-2026-11-11/asset-build/bge_m3_layers24_vec_c_fp16
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

ROOT = Path("/Users/TrustedInstaller/Documents/CoreAI")
EVID = ROOT / "research-evidence/bge-m3-2026-11-11"
COREAI_PY = ROOT / "coreai-models/python/src"
PROBE = EVID / "ane-compiler/probe"
EXPORT = ROOT / "coreai-models/models/bge_m3/export.py"
for p in (COREAI_PY, PROBE):
    sys.path.insert(0, str(p))

import coreai_models.models.ios.xlmr_encoder as xe  # noqa: E402
from vec_blocked_reference import VectorizedBlockedSDPA  # noqa: E402

_orig_init = xe.XLMRobertaEncoderLayerForiOS.__init__


def _init(self, *args, **kwargs):  # type: ignore[no-untyped-def]
    _orig_init(self, *args, **kwargs)
    if kwargs.get("attention_mode") == "blocked":
        self.self_attention.sdpa = VectorizedBlockedSDPA(16, 64, 256)


xe.XLMRobertaEncoderLayerForiOS.__init__ = _init  # type: ignore[method-assign]

runpy.run_path(str(EXPORT), run_name="__main__")
