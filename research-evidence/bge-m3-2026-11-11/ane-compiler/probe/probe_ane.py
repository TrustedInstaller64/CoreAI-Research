#!/usr/bin/env python3
"""Tiny Core AI / ANE probe for BGE-M3 attention shapes.

Only tiny modules: no BGE-M3 weights, no full model, no 8192x8192 full attention.
Stages (--stage):
  smoke       tiny conv graph; validates export -> .aimodel -> summary -> OS runtime
  bidi        BidirectionalSDPA, 16 heads x 64, q=256/576/577, key=512/8192
  blocked     BlockedSDPA, 16 heads x 64, q=512/1024/8192, ctx=2048/4096/8192, block=512/1024/2048
  headmajor   per-head, per-tile Q-HM prototype export (no head-score cat; softmax on last dim)
  norms       LayerNormReauthored(1024) + gelu_ane at S=256/8192, random or constant input
  ffn         1024->4096->1024 conv+GELU at S=256/512/8192
  stack       N chained BlockedSDPA graphs (proxy for per-layer vs whole-model scaling)

Set USE_OS_COREAI=1 for the OS runtime (preferred compute unit).
Use --no-runtime to export/convert/summary only (avoids multi-minute specialization).
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
COREAI_MODELS_PY = Path("/Users/TrustedInstaller/Documents/CoreAI/coreai-models/python/src")
sys.path.insert(0, str(COREAI_MODELS_PY))

from coreai_torch import TorchConverter, get_decomp_table  # noqa: E402

from coreai_models.primitives.ios.bidirectional_sdpa import BidirectionalSDPA  # noqa: E402
from coreai_models.primitives.ios.gelu import gelu_ane  # noqa: E402
from coreai_models.primitives.ios.layer_norm import LayerNormReauthored  # noqa: E402
from coreai_models.primitives.ios.sdpa import BlockedSDPA  # noqa: E402

N_HEADS = 16
HEAD_DIM = 64


def _rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _graph_stats(ep) -> dict:
    from collections import Counter

    nodes = list(ep.graph.nodes)
    ops: Counter[str] = Counter()
    max_rank = 0
    sizes: dict = {}
    for node in nodes:
        if node.op == "call_function":
            raw = str(node.target)
            name = raw.split(".")[1] if raw.startswith("aten.") else raw.split(".")[0]
            ops[name] += 1
        val = node.meta.get("val")
        vals = val if isinstance(val, (list, tuple)) else [val]
        total = 0
        for v in vals:
            shape = getattr(v, "shape", None)
            if shape is not None:
                max_rank = max(max_rank, len(shape))
                numel = 1
                for d in shape:
                    numel *= int(d)
                total += numel * getattr(v, "element_size", lambda: 2)()
        sizes[node] = total
    # unfused liveness upper bound: every node output stays live until last use.
    last_use: dict = {}
    for i, node in enumerate(nodes):
        for inp in node.all_input_nodes:
            last_use[inp] = i
    live = 0
    peak = 0
    for i, node in enumerate(nodes):
        live += sizes.get(node, 0)
        peak = max(peak, live)
        live -= sum(sz for n, sz in sizes.items() if last_use.get(n) == i)
    view_like = sum(ops[k] for k in ("view", "permute", "unflatten", "narrow", "slice", "split",
                                     "split_with_sizes", "tensor_split", "cat", "expand", "select",
                                     "squeeze", "unsqueeze", "reshape", "alias", "getitem"))
    resid = {k: ops[k] for k in ("matmul", "reshape", "unflatten", "tensor_split") if ops[k]}
    return {"nodes": len(nodes), "max_rank": max_rank,
            "view_like_ops": view_like, "ops_top": dict(ops.most_common(30)),
            "ops_total_kinds": len(ops), "unfused_liveness_peak_mb": round(peak / 1e6, 1),
            "residual_named_ops": resid}


def _export_and_convert(model: nn.Module, inputs: tuple[torch.Tensor, ...], input_names, name: str):
    with torch.no_grad():
        ep = torch.export.export(model, args=inputs)
    raw_nodes = len(list(ep.graph.nodes))
    with torch.no_grad():
        ep = ep.run_decompositions(get_decomp_table())
    stats = _graph_stats(ep)
    stats["nodes_raw_export"] = raw_nodes
    stats["nodes_after_cast"] = "n/a (coreai_torch 0.4.3 exposes no cast_to_16_bit_precision; exported directly in fp16)"
    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)
    conv.add_exported_program(ep, input_names=input_names, output_names=["out"], entrypoint_name="main")
    program = conv.to_coreai()
    path = ASSETS / name
    if path.exists():
        import shutil
        shutil.rmtree(path)
    program.save_asset(path)
    return path, stats


def _summarize(path: Path) -> dict:
    from coreai.authoring import AIModelAsset
    summary = AIModelAsset.load(path).summary(include_statistics=True)
    if summary is None:
        return {"summary": None}
    out = {
        "functions": list(summary.function_names),
        "compute_types": list(summary.compute_types),
        "storage_types": list(summary.storage_types),
        "operations": dict(summary.operation_distribution),
    }
    fn = out["functions"][0] if out["functions"] else None
    if fn:
        out["inputs"] = list(summary.function_inputs(fn))
        out["outputs"] = list(summary.function_outputs(fn))
        for attr in ("function_states",):
            try:
                out["states"] = list(getattr(summary, attr)(fn))
            except Exception as exc:
                out["states"] = {"error": f"{type(exc).__name__}: {exc}"}
    out["schema_dir"] = [n for n in dir(summary) if not n.startswith("_")]
    return out


def _run_os_runtime(path: Path, inputs: dict[str, torch.Tensor], ref: torch.Tensor | None) -> dict:
    import asyncio
    from coreai.runtime import AIModel, ComputeUnitKind, NDArray, SpecializationOptions

    result: dict = {"os_runtime_supported": SpecializationOptions.is_supported(),
                    "available_kinds": [str(k) for k in ComputeUnitKind.available_kinds()]}
    if not SpecializationOptions.is_supported():
        return result
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.neural_engine())
    result["allowed_compute_unit_kinds"] = [str(k) for k in opts.allowed_compute_unit_kinds]
    result["preferred_compute_unit_kind"] = str(opts.preferred_compute_unit_kind)

    async def _load_run() -> dict:
        out: dict = {}
        t0 = time.perf_counter()
        loaded = await AIModel.load(path, opts)
        out["load_s"] = round(time.perf_counter() - t0, 3)
        out["functions"] = list(loaded.function_names)
        fn = loaded.load_function("main")
        feeds = {k: NDArray(v.cpu().numpy()) for k, v in inputs.items()}
        t0 = time.perf_counter()
        outs = await fn(feeds)
        out["run_s"] = round(time.perf_counter() - t0, 3)
        y = outs["out"].numpy()
        out["out_shape"] = list(y.shape)
        out["nan_or_inf"] = bool(~np.isfinite(y).all())
        if ref is not None:
            diff = np.abs(y.astype(np.float32) - ref.cpu().numpy().astype(np.float32))
            mse = float(np.mean(diff ** 2))
            out["max_abs_err"] = float(diff.max())
            out["psnr_db"] = float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))
        return out

    result.update(asyncio.run(_load_run()))
    result["asset_artifacts"] = sorted(p.name for p in path.iterdir())
    return result


def _report(name: str, path: Path, inputs: dict[str, torch.Tensor], ref: torch.Tensor | None,
            stats: dict | None = None, extra: dict | None = None, run: bool = True) -> None:
    rec = {
        "name": name,
        "asset": str(path),
        "asset_mb": round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6, 3),
        "summary": _summarize(path),
        "max_rss_mb": round(_rss_mb(), 1),
    }
    if stats:
        rec["graph"] = stats
    if extra:
        rec.update(extra)
    if not run:
        rec["runtime"] = {"skipped": True}
    else:
        try:
            rec["runtime"] = _run_os_runtime(path, inputs, ref)
        except Exception as exc:  # keep the failure as evidence
            rec["runtime"] = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(rec, ensure_ascii=False, indent=2))


class Smoke(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(32, 64, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.conv(x))


class BidiWrap(nn.Module):
    def __init__(self, q_chunk: int = 576, mask_mode: str = "full") -> None:
        super().__init__()
        self.sdpa = BidirectionalSDPA(num_heads=N_HEADS, head_dim=HEAD_DIM, query_chunk_size=q_chunk)
        self.mask_mode = mask_mode

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.sdpa(q, k, v, None if self.mask_mode == "none" else mask)


class BlockedWrap(nn.Module):
    def __init__(self, block_size: int = 1024) -> None:
        super().__init__()
        self.sdpa = BlockedSDPA(head_dim=HEAD_DIM, block_size=block_size)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.sdpa(q, k, v, mask)


class HeadMajorSDPA(nn.Module):
    """Per-head, per-query-tile attention (Q-HM prototype shape probe)."""

    def __init__(self, num_heads: int = N_HEADS, head_dim: int = HEAD_DIM) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.register_buffer("_scale", torch.tensor(head_dim ** -0.5, dtype=torch.float16))

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        outs = []
        for h in range(self.num_heads):
            c0, c1 = h * self.head_dim, (h + 1) * self.head_dim
            qh = q[:, c0:c1].permute(0, 2, 3, 1)  # (1,1,Q,D)
            kh = k[:, c0:c1].permute(0, 2, 3, 1)  # (1,1,K,D)
            vh = v[:, c0:c1].permute(0, 2, 3, 1)  # (1,1,K,D)
            s = (qh * self._scale) @ kh.transpose(-1, -2)  # (1,1,Q,K)
            s = s + mask
            p = torch.softmax(s, dim=-1)
            o = p @ vh  # (1,1,Q,D)
            outs.append(o.permute(0, 3, 1, 2))
        return torch.cat(outs, dim=1)


class StackWrap(nn.Module):
    def __init__(self, layers: int, block_size: int) -> None:
        super().__init__()
        self.sdpas = nn.ModuleList([BlockedSDPA(head_dim=HEAD_DIM, block_size=block_size) for _ in range(layers)])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = q
        for sdpa in self.sdpas:
            x = sdpa(x, k, v, mask)
        return x


class NormsWrap(nn.Module):
    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.ln = LayerNormReauthored(1024, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gelu_ane(self.ln(x))


class FFNWrap(nn.Module):
    def __init__(self, variant: str = "reauthored") -> None:
        super().__init__()
        self.up = nn.Conv2d(1024, 4096, 1)
        self.down = nn.Conv2d(4096, 1024, 1)
        self.variant = variant

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        if self.variant == "exact":
            h = torch.nn.functional.gelu(h)
        elif self.variant == "sigmoid":
            h = h * torch.sigmoid(1.702 * h)
        else:
            h = gelu_ane(h)
        return self.down(h)


def _make_mask(kind: str, q_len: int, key: int, layout: str) -> torch.Tensor:
    """Padding mask with the second half of the keys masked out.

    layout="bidi":    key-only (1,1,1,key) / full (1,1,q,key)   [GPU layout for BidirectionalSDPA]
    layout="blocked": key-only (1,key,1,1) / full (1,key,1,q)   [BlockedSDPA layout]
    """
    if layout == "bidi":
        shape = (1, 1, 1, key) if kind == "keyonly" else (1, 1, q_len, key)
    else:
        shape = (1, key, 1, 1) if kind == "keyonly" else (1, key, 1, q_len)
    mask = torch.zeros(*shape, dtype=torch.float16)
    if layout == "bidi":
        mask[..., key // 2:] = -40000.0
    else:
        mask[..., key // 2:, :, :] = -40000.0
    return mask


def stage_smoke(run: bool) -> None:
    torch.manual_seed(0)
    model = Smoke().eval().to(torch.float16)
    x = torch.randn(1, 32, 1, 8, dtype=torch.float16)
    with torch.no_grad():
        ref = model(x)
    path, stats = _export_and_convert(model, (x,), ["x"], "smoke.aimodel")
    _report("smoke", path, {"x": x}, ref, stats, run=run)


def stage_bidi(q_len: int, key: int, mask_mode: str, run: bool) -> None:
    torch.manual_seed(0)
    model = BidiWrap(q_chunk=576, mask_mode=mask_mode).eval().to(torch.float16)
    q = torch.randn(1, N_HEADS * HEAD_DIM, 1, q_len, dtype=torch.float16)
    k = torch.randn(1, N_HEADS * HEAD_DIM, 1, key, dtype=torch.float16)
    v = torch.randn(1, N_HEADS * HEAD_DIM, 1, key, dtype=torch.float16)
    mask = _make_mask(mask_mode if mask_mode != "none" else "keyonly", q_len, key, "bidi")
    ref = None
    if run:
        with torch.no_grad():
            # reference: full per-query additive mask, same values
            ref_sdpa = BidirectionalSDPA(num_heads=N_HEADS, head_dim=HEAD_DIM, query_chunk_size=10**9)
            ref = ref_sdpa(q, k, v, _make_mask("full", q_len, key, "bidi"))
    name = f"bidi_q{q_len}_k{key}_{mask_mode}"
    try:
        path, stats = _export_and_convert(model, (q, k, v, mask), ["q", "k", "v", "mask"], name + ".aimodel")
    except Exception as exc:
        print(json.dumps({"name": name, "export_error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return
    _report(name, path, {"q": q, "k": k, "v": v, "mask": mask}, ref, stats,
            {"score_mb": N_HEADS * q_len * key * 2 / 1e6}, run=run)


def stage_blocked(q_len: int, ctx: int, block: int, mask_mode: str, run: bool) -> None:
    torch.manual_seed(0)
    model = BlockedWrap(block_size=block).eval().to(torch.float16)
    q = torch.randn(1, N_HEADS * HEAD_DIM, 1, q_len, dtype=torch.float16)
    k = torch.randn(1, N_HEADS * HEAD_DIM, 1, ctx, dtype=torch.float16)
    v = torch.randn(1, N_HEADS * HEAD_DIM, 1, ctx, dtype=torch.float16)
    mask = _make_mask(mask_mode, q_len, ctx, "blocked")
    ref = None
    if run:
        with torch.no_grad():
            ref_sdpa = BlockedSDPA(head_dim=HEAD_DIM, block_size=block)
            # reference = same primitive but explicit per-query mask (exact, no broadcast)
            ref = ref_sdpa(q, k, v, _make_mask("full", q_len, ctx, "blocked"))
    name = f"blocked_q{q_len}_k{ctx}_b{block}_{mask_mode}"
    try:
        path, stats = _export_and_convert(model, (q, k, v, mask), ["q", "k", "v", "mask"], name + ".aimodel")
    except Exception as exc:
        print(json.dumps({"name": name, "export_error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return
    _report(name, path, {"q": q, "k": k, "v": v, "mask": mask}, ref, stats,
            {"p_block_mb": q_len * block * 2 / 1e6}, run=run)


def stage_headmajor(q_len: int, key: int, run: bool) -> None:
    torch.manual_seed(0)
    model = HeadMajorSDPA().eval().to(torch.float16)
    q = torch.randn(1, N_HEADS * HEAD_DIM, 1, q_len, dtype=torch.float16)
    k = torch.randn(1, N_HEADS * HEAD_DIM, 1, key, dtype=torch.float16)
    v = torch.randn(1, N_HEADS * HEAD_DIM, 1, key, dtype=torch.float16)
    mask = _make_mask("keyonly", q_len, key, "bidi")  # (1,1,1,key), broadcasts over query rows
    ref = None
    if run:
        with torch.no_grad():
            ref = model(q, k, v, mask)
    name = f"headmajor_q{q_len}_k{key}"
    try:
        path, stats = _export_and_convert(model, (q, k, v, mask), ["q", "k", "v", "mask"], name + ".aimodel")
    except Exception as exc:
        print(json.dumps({"name": name, "export_error": f"{type(exc).__name__}: {exc}"}, indent=2))
        return
    _report(name, path, {"q": q, "k": k, "v": v, "mask": mask}, ref, stats,
            {"per_head_score_mb": q_len * key * 2 / 1e6}, run=run)


def stage_norms(seq: int, constant: bool, eps: float, run: bool) -> None:
    torch.manual_seed(0)
    model = NormsWrap(eps).eval().to(torch.float16)
    x = (torch.ones if constant else torch.randn)(1, 1024, 1, seq, dtype=torch.float16)
    import copy
    with torch.no_grad():
        ref = model(x)
        ref32 = copy.deepcopy(model).float()(x.float())
    name = f"norms_s{seq}_{'const' if constant else 'rand'}_eps{eps:g}"
    path, stats = _export_and_convert(model, (x,), ["x"], name + ".aimodel")
    _report(name, path, {"x": x}, ref, stats,
            {"ref32_finite": bool(torch.isfinite(ref32).all()), "ref32_max": float(ref32.abs().max())}, run=run)


def stage_ffn(seq: int, variant: str, run: bool) -> None:
    torch.manual_seed(0)
    model = FFNWrap(variant).eval().to(torch.float16)
    x = torch.randn(1, 1024, 1, seq, dtype=torch.float16)
    with torch.no_grad():
        ref = model(x)
    name = f"ffn_s{seq}_{variant}"
    path, stats = _export_and_convert(model, (x,), ["x"], name + ".aimodel")
    _report(name, path, {"x": x}, ref, stats, {"mid_mb": seq * 4096 * 2 / 1e6}, run=run)


def stage_maskcast(key: int, run: bool) -> None:
    class MaskCast(nn.Module):
        def forward(self, ids_mask: torch.Tensor) -> torch.Tensor:
            # int32 (1,1,1,S) -> additive f16 mask, no f32 literal
            m = ids_mask.to(torch.float16)
            return (torch.ones_like(m) - m) * -40000.0

    torch.manual_seed(0)
    model = MaskCast().eval()
    ids = torch.ones(1, 1, 1, key, dtype=torch.int32)
    ids[..., key // 2:] = 0
    ref = model(ids)
    name = f"maskcast_k{key}"
    path, stats = _export_and_convert(model, (ids,), ["ids_mask"], name + ".aimodel")
    _report(name, path, {"ids_mask": ids}, ref, stats, run=run)


def stage_stack(layers: int, q_len: int, ctx: int, block: int, run: bool) -> None:
    torch.manual_seed(0)
    model = StackWrap(layers, block).eval().to(torch.float16)
    q = torch.randn(1, N_HEADS * HEAD_DIM, 1, q_len, dtype=torch.float16)
    k = torch.randn(1, N_HEADS * HEAD_DIM, 1, ctx, dtype=torch.float16)
    v = torch.randn(1, N_HEADS * HEAD_DIM, 1, ctx, dtype=torch.float16)
    mask = _make_mask("keyonly", q_len, ctx, "blocked")
    ref = None
    if run and layers <= 8:  # skip the expensive CPU reference for the 24-layer proxy
        with torch.no_grad():
            ref = model(q, k, v, mask)
    name = f"stack{layers}_q{q_len}_k{ctx}_b{block}"
    path, stats = _export_and_convert(model, (q, k, v, mask), ["q", "k", "v", "mask"], name + ".aimodel")
    _report(name, path, {"q": q, "k": k, "v": v, "mask": mask}, ref, stats, run=run)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["smoke", "bidi", "blocked", "headmajor", "norms", "ffn", "maskcast", "stack"])
    ap.add_argument("--key", type=int, default=512)
    ap.add_argument("--q", type=int, default=256)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--mask", default="keyonly", choices=["keyonly", "full", "none"])
    ap.add_argument("--variant", default="reauthored", choices=["reauthored", "exact", "sigmoid"])
    ap.add_argument("--constant", action="store_true")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--no-runtime", action="store_true", help="export/convert/summary only; no specialization")
    args = ap.parse_args()
    run = not args.no_runtime
    if args.stage == "smoke":
        stage_smoke(run)
    elif args.stage == "bidi":
        stage_bidi(args.q, args.key, args.mask, run)
    elif args.stage == "blocked":
        stage_blocked(args.q, args.ctx, args.block, args.mask, run)
    elif args.stage == "headmajor":
        stage_headmajor(args.q, args.key, run)
    elif args.stage == "norms":
        stage_norms(args.seq, args.constant, args.eps, run)
    elif args.stage == "ffn":
        stage_ffn(args.seq, args.variant, run)
    elif args.stage == "maskcast":
        stage_maskcast(args.key, run)
    else:
        stage_stack(args.layers, args.q, args.ctx, args.block, run)


if __name__ == "__main__":
    main()
