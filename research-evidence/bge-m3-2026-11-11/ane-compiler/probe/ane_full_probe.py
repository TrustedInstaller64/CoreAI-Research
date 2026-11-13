#!/usr/bin/env python3
"""Probe fully-ANE variants for the two non-fully-placed functions.

Modes:
  embed-const : embeddings with the 250002x1024 word table baked as a constant
                (no external table graph input); inputs int32 ids/positions.
  mask-f16    : int32-free mask graph; input f16 (1,S) 0/1, output f16
                (1,S,1,1) additive.  The host must cast/produce the f16 mask.

Exports the asset, cold-loads it with preferred ANE, and parses the manifest.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import plistlib
import resource
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path("/Users/TrustedInstaller/Documents/CoreAI")
COREAI_PY = ROOT / "coreai-models/python/src"
PROBE = Path(__file__).resolve().parent
sys.path.insert(0, str(COREAI_PY))
sys.path.insert(0, str(PROBE))

from coreai_torch import TorchConverter, get_decomp_table  # noqa: E402
from coreai_models.models.ios.xlmr_encoder import (  # noqa: E402
    XLMRobertaEmbeddingsForiOS,
    XLMRobertaEmbeddingsWithTableForiOS,
)
from coreai_models.export.mlir_ops import (  # noqa: E402
    _get_operands,
    register_custom_torch_lowering,
)


@torch.library.custom_op("probe::iosurface_view", mutates_args=[])
def iosurface_view(table: torch.Tensor) -> torch.Tensor:
    return table.clone()


@iosurface_view.register_fake
def _iosurface_view_fake(table: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(table)


def iosurface_view_lowering(values_map, node, location):  # type: ignore[no-untyped-def]
    from coreai._compiler.dialects import coreaix
    from coreai.authoring.types import AllocationType, HardwareConstraints

    table = values_map[node.args[0].name]
    enc = HardwareConstraints(
        AllocationType.IOSurface, alignments=[1, 1, 1], interleave=[8, 1]
    )
    if table.type.encoding is None or table.type.encoding != enc.to_mlir():
        return coreaix.copy_with_constraints(table, enc)
    return table


class Int8ViewEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "_scale", torch.tensor(1.0, dtype=torch.float16), persistent=False
        )

    def forward(self, input_ids: torch.Tensor, table: torch.Tensor) -> torch.Tensor:
        constrained = iosurface_view(table)
        gathered = torch.nn.functional.embedding(input_ids.to(torch.long), constrained)
        return (gathered.to(torch.float16) * self._scale).unsqueeze(2)


def simple_fused_gather_lowering(values_map, node, location):  # type: ignore[no-untyped-def]
    """Direct int8 gather+dequant lowering without the composite wrapper."""
    from coreai._compiler.dialects import coreai, coreaix
    from coreai.authoring.types import AllocationType, HardwareConstraints
    import numpy as np

    emb_table, input_ids, scale = _get_operands(values_map, node, [0, 1, 2])
    vocab, _, hidden_size = emb_table.type.shape
    table2d = coreai.reshape(emb_table, [vocab, hidden_size])
    emb_enc = HardwareConstraints(
        AllocationType.IOSurface, alignments=[1, 1, 1], interleave=[8, 1]
    )
    if table2d.type.encoding is None or table2d.type.encoding != emb_enc.to_mlir():
        table2d = coreaix.copy_with_constraints(table2d, emb_enc)
    gathered = coreai.gather_nd(table2d, coreai.expand_dims(input_ids, [2]))
    scale_scalar = coreai.reshape(scale, [])
    deq = coreai.blockwise_shift_scale(
        gathered,
        scale_scalar,
        coreai.constant(0, dtype=np.int8),
        coreai.constant(0, dtype=np.float16),
    )
    return coreai.expand_dims(deq, [2])
from probe_ane import _graph_stats  # noqa: E402

CHECKPOINT = ROOT / "downloads/bge-m3/model/pytorch_model.bin"
OUT = PROBE / "assets"
EMPTY_SHA = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def checkpoint_prefix(state) -> str:
    for p in ("", "roberta."):
        if f"{p}encoder.layer.0.attention.self.query.weight" in state:
            return p
    raise KeyError("checkpoint prefix")


class WordGather(nn.Module):
    def __init__(self, weight: torch.Tensor, bc1s: bool) -> None:
        super().__init__()
        self.emb = nn.Embedding.from_pretrained(weight, freeze=True)
        self.bc1s = bc1s

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids)  # (1,S,D)
        if self.bc1s:
            return x.permute(0, 2, 1).unsqueeze(2)  # (1,D,1,S)
        return x


class IndexSelectGather(nn.Module):
    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        flat = input_ids.reshape(-1).to(torch.long)
        x = torch.index_select(self.weight, 0, flat)
        x = x.reshape(1, -1, self.weight.shape[1])
        return x.permute(0, 2, 1).unsqueeze(2)


class MaskF16(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "_neg_fill", torch.tensor([-40000.0], dtype=torch.float16), persistent=False
        )

    def forward(self, attention_mask: torch.Tensor) -> torch.Tensor:
        neg = self._neg_fill.to(device=attention_mask.device)
        additive = (torch.ones_like(attention_mask) - attention_mask) * neg
        return additive.unsqueeze(2).unsqueeze(3)


def build(mode: str, seq: int, state):
    if mode == "embed-const":
        emb = XLMRobertaEmbeddingsForiOS(
            250002, 1024, 8194, layer_norm_eps=1e-5
        ).half().eval()
        prefix = checkpoint_prefix(state) + "embeddings."
        emb.word_embeddings.weight.data.copy_(
            state[prefix + "word_embeddings.weight"].to(torch.float16)
        )
        emb.position_embeddings.weight.data.copy_(
            state[prefix + "position_embeddings.weight"].to(torch.float16)
        )
        emb.token_type_embedding.data.copy_(
            state[prefix + "token_type_embeddings.weight"]
            .reshape(1, 1, 1024)
            .to(torch.float16)
        )
        emb.layer_norm.weight.data.copy_(
            state[prefix + "LayerNorm.weight"].reshape(1, -1, 1, 1).to(torch.float16)
        )
        emb.layer_norm.bias.data.copy_(
            state[prefix + "LayerNorm.bias"].reshape(1, -1, 1, 1).to(torch.float16)
        )
        ids = torch.zeros(1, seq, dtype=torch.int32)
        pos = torch.arange(2, seq + 2, dtype=torch.int32).unsqueeze(0)
        args = (ids, pos)
        names = ["input_ids", "position_ids"]
        outputs = ["hidden_states"]
        return emb, args, names, outputs
    if mode == "embed-int8-view":
        mod = Int8ViewEmbed().eval()
        prefix = checkpoint_prefix(state) + "embeddings."
        word = state[prefix + "word_embeddings.weight"].float()
        scale = (word.abs().max() / 127.0).clamp_min(1e-8)
        q = torch.round(word / scale).clamp(-127, 127).to(torch.int8)
        padded_vocab = ((q.shape[0] + 7) // 8) * 8
        if padded_vocab != q.shape[0]:
            q = torch.cat(
                [q, torch.zeros(padded_vocab - q.shape[0], q.shape[1], dtype=torch.int8)],
                dim=0,
            )
        mod._scale.data.copy_(scale.to(torch.float16))
        ids = torch.zeros(1, seq, dtype=torch.int32)
        return mod, (ids, q), ["input_ids", "embedding_table"], ["hidden_states"]
    if mode in ("embed-int8", "embed-int8-simple"):
        emb = XLMRobertaEmbeddingsWithTableForiOS(
            1024, 8194, layer_norm_eps=1e-5
        ).half().eval()
        prefix = checkpoint_prefix(state) + "embeddings."
        emb.load_hf_state_dict(state, prefix)
        word = state[prefix + "word_embeddings.weight"].float()
        scale = (word.abs().max() / 127.0).clamp_min(1e-8)
        q = torch.round(word / scale).clamp(-127, 127).to(torch.int8)
        emb.gather_embeddings.scale.data.copy_(scale.to(torch.float16))
        ids = torch.zeros(1, seq, dtype=torch.int32)
        pos = torch.arange(2, seq + 2, dtype=torch.int32).unsqueeze(0)
        padded_vocab = ((q.shape[0] + 7) // 8) * 8
        if padded_vocab != q.shape[0]:
            q = torch.cat(
                [q, torch.zeros(padded_vocab - q.shape[0], q.shape[1], dtype=torch.int8)],
                dim=0,
            )
        table = q.reshape(padded_vocab, 1, 1024)
        return (
            emb,
            (ids, pos, table),
            ["input_ids", "position_ids", "embedding_table"],
            ["hidden_states"],
        )
    if mode == "gather-index-select":
        prefix = checkpoint_prefix(state) + "embeddings."
        weight = state[prefix + "word_embeddings.weight"].to(torch.float16)
        mod = IndexSelectGather(weight).eval()
        ids = torch.zeros(1, seq, dtype=torch.int32)
        return mod, (ids,), ["input_ids"], ["hidden_states"]
    if mode in ("gather-const", "gather-const-r3", "gather-small", "gather-tiny"):
        prefix = checkpoint_prefix(state) + "embeddings."
        weight = state[prefix + "word_embeddings.weight"].to(torch.float16)
        if mode == "gather-small":
            weight = weight[:32768].contiguous()
        if mode == "gather-tiny":
            weight = weight[:1024].contiguous()
        mod = WordGather(weight, bc1s=(mode != "gather-const-r3")).eval()
        ids = torch.zeros(1, seq, dtype=torch.int32)
        return mod, (ids,), ["input_ids"], ["hidden_states"]
    if mode == "mask-f16":
        mod = MaskF16().eval()
        mask = torch.ones(1, seq, dtype=torch.float16)
        return mod, (mask,), ["attention_mask_f16"], ["additive_mask"]
    raise SystemExit(f"unknown mode {mode}")


async def cold_load(asset: Path, fn: str) -> dict:
    from coreai.authoring import AIModelAsset
    from coreai.runtime import ComputeUnitKind, SpecializationOptions

    opts = SpecializationOptions.from_preferred_compute_unit_kind(
        ComputeUnitKind.neural_engine()
    )
    started = time.monotonic()
    async with AIModelAsset.load(asset).executable(opts) as model:
        loaded = model.load_function(fn)
        return {
            "load_s": round(time.monotonic() - started, 2),
            "inputs": list(loaded.desc.input_names),
            "outputs": list(loaded.desc.output_names),
            "rss_mb": round(rss_mb(), 1),
        }


def manifest_for(asset: Path) -> dict:
    h = (asset / "main.hash").read_bytes().hex()
    pls = list(
        Path("/Volumes/ExternalCoreLibrary/CoreAI/coreai-cache").glob(
            f"**/{h}/*/model.aimodelx/**/manifest.plist"
        )
    )
    if not pls:
        return {"found": False, "sha": h}
    s = json.dumps(plistlib.loads(pls[0].read_bytes()))
    pv = plistlib.loads(pls[0].read_bytes()).get("Package Version", {}).get("7.0.63", {})
    ar = pv.get("ANERegionsHash", {})
    return {
        "found": True,
        "sha": h,
        "manifest": str(pls[0]),
        "aner": ar,
        "aner_nonempty": bool(ar) and EMPTY_SHA not in json.dumps(ar).lower(),
        "fully": s.count("mps.fullyPlacedOnANE"),
        "nogpu": s.count("mps.noGPUActivity"),
        "callee": s.count("mps.ane.calleeName"),
        "region": s.count("ANE_region"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=[
            "embed-const",
            "embed-int8",
            "embed-int8-simple",
            "embed-int8-view",
            "gather-const",
            "gather-const-r3",
            "gather-small",
            "gather-tiny",
            "gather-index-select",
            "mask-f16",
        ],
        required=True,
    )
    ap.add_argument("--seq", type=int, default=8192)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    asset = OUT / f"{args.mode}_s{args.seq}.aimodel"
    state = torch.load(CHECKPOINT, map_location="cpu", mmap=True, weights_only=True)
    mod, inputs, in_names, out_names = build(args.mode, args.seq, state)
    ep = torch.export.export(mod, args=inputs)
    ep = ep.run_decompositions(get_decomp_table())
    stats = _graph_stats(ep)
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    register_custom_torch_lowering(conv)
    if args.mode == "embed-int8-simple":
        conv._user_defined_torch_lowering[
            "coreai::fused_dequant_gather_reshape.default"
        ] = simple_fused_gather_lowering
    if args.mode == "embed-int8-view":
        conv._user_defined_torch_lowering[
            "probe::iosurface_view.default"
        ] = iosurface_view_lowering
    conv.add_exported_program(
        ep, entrypoint_name="main", input_names=in_names, output_names=out_names
    )
    program = conv.to_coreai()
    if asset.exists():
        import shutil

        shutil.rmtree(asset)
    program.save_asset(asset)
    h = hashlib.sha256((asset / "main.mlirb").read_bytes()).hexdigest()
    print(json.dumps({
        "mode": args.mode, "asset": str(asset), "main_sha256": h,
        "nodes": stats["nodes"], "max_rank": stats["max_rank"],
        "liveness_mb": stats["unfused_liveness_peak_mb"],
        "asset_mb": round(sum(p.stat().st_size for p in asset.rglob("*") if p.is_file()) / 1e6, 2),
        "rss_mb": round(rss_mb(), 1),
    }, indent=2), flush=True)
    load = asyncio.run(cold_load(asset, "main"))
    mf = manifest_for(asset)
    out = {"mode": args.mode, "asset": str(asset), "main_sha256": h,
           "load": load, "manifest": mf, "rss_mb_final": round(rss_mb(), 1)}
    (OUT / f"{args.mode}_s{args.seq}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
