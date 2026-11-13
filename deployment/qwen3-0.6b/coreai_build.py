#!/usr/bin/env python3
"""Build Qwen3-Embedding-0.6B as a static FP16 Core AI bundle.

The command is intentionally self-contained:
  - downloads the official ModelScope model if missing
  - exports a last-token-pooled, L2-normalized embedding graph
  - prints [debug] stage logs and a live resource panel

Embedding models have no thinking mode. Thinking belongs to the Qwen3 chat
model, not to Qwen3-Embedding.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COREAI_ROOT = ROOT.parents[1]
MODEL_REPO = "Qwen/Qwen3-Embedding-0.6B"
MODEL_DIR = COREAI_ROOT / "downloads/qwen3-embedding-0.6b/model"
MODELS_DIR = ROOT / "models"
DEFAULT_CTX = 1024
TMP_EXT = Path("/Volumes/ExternalCoreLibrary/CoreAI/tmp")
if TMP_EXT.is_dir():
    os.environ["TMPDIR"] = str(TMP_EXT) + "/"
    os.environ["TMP"] = str(TMP_EXT)
    os.environ["TEMP"] = str(TMP_EXT)
TARGET = "qwen3-embedding-0.6b"
SPARK = "▁▂▃▄▅▆▇█"
BAR_FULL = "█"
BAR_EMPTY = "░"


def _run(cmd: list[str], timeout: float = 10.0) -> str:
    try:
        return subprocess.check_output(cmd, text=True, timeout=timeout).strip()
    except Exception:
        return ""


def _opener():
    # ModelScope is reachable without a proxy; bypass inherited proxy settings.
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _spark(values: list[float]) -> str:
    if not values:
        return ""
    values = values[-24:]
    low, high = min(values), max(values)
    if high <= low:
        return SPARK[3] * len(values)
    return "".join(
        SPARK[min(7, max(0, int((value - low) / (high - low) * 7)))]
        for value in values
    )


class LiveBuildUI:
    def __init__(self, log_file: str | None = None) -> None:
        self.start = time.monotonic()
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.stage = "准备"
        self.percent = 0
        self.detail = ""
        self.samples: dict[str, list[float]] = {
            "rss": [],
            "swap": [],
            "cpu": [],
            "ane": [],
        }
        self.values: dict[str, float] = {}
        self._out = sys.stdout
        self.tty = self._out.isatty()
        self._panel_lines = 0
        self._last_draw = 0.0
        self.log_file = (
            open(log_file, "a", encoding="utf-8") if log_file else None
        )
        self._sample()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _sample(self) -> None:
        pid = os.getpid()
        rss = _run(["ps", "-p", str(pid), "-o", "rss="])
        cpu = _run(["ps", "-p", str(pid), "-o", "%cpu="])
        swap = _run(["sysctl", "-n", "vm.swapusage"])
        used = free = 0.0
        try:
            used = float(swap.split("used = ")[1].split("M")[0])
            free = float(swap.split("free = ")[1].split("M")[0])
        except Exception:
            pass
        internal = _run(["df", "-k", "/System/Volumes/Data"])
        internal_free = 0.0
        try:
            internal_free = int(internal.splitlines()[-1].split()[3]) / 1024 / 1024
        except Exception:
            pass
        cache_free = 0.0
        cache_target = Path.home() / "Library/Caches/coreai-cache"
        try:
            if cache_target.is_symlink():
                cache_target = Path(os.readlink(cache_target))
            cache_free = int(
                _run(["df", "-k", str(cache_target)]).splitlines()[-1].split()[3]
            ) / 1024 / 1024
        except Exception:
            pass
        tmp_free = 0.0
        try:
            tmp_free = int(
                _run(["df", "-k", os.environ.get("TMPDIR", "/tmp")])
                .splitlines()[-1]
                .split()[3]
            ) / 1024 / 1024
        except Exception:
            pass
        ane = _run(
            [
                "ps",
                "-axo",
                "%cpu=,comm=",
            ]
        )
        ane_cpu = 0.0
        for line in ane.splitlines():
            if "ANECompilerService" in line:
                try:
                    ane_cpu += float(line.split()[0])
                except Exception:
                    pass
        self.values.update(
            rss=float(rss or 0) / 1024,
            swap_used=used,
            swap_free=free,
            internal=internal_free,
            cache_ext=cache_free,
            tmp_ext=tmp_free,
            cpu=float(cpu or 0),
            ane=ane_cpu,
        )
        for key, value in (
            ("rss", self.values["rss"]),
            ("swap", self.values["swap_used"]),
            ("cpu", self.values["cpu"]),
            ("ane", self.values["ane"]),
        ):
            self.samples[key].append(value)

    def _bar(self, percent: int, width: int = 34) -> str:
        percent = max(0, min(100, percent))
        filled = percent * width // 100
        return BAR_FULL * filled + BAR_EMPTY * (width - filled)

    def _lines(self) -> list[str]:
        values = self.values
        elapsed = int(time.monotonic() - self.start)
        hours, rem = divmod(elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            elapsed_text = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        else:
            elapsed_text = f"{minutes:02d}:{seconds:02d}"
        rss = values.get("rss", 0) / 1024
        swap_used = values.get("swap_used", 0) / 1024
        swap_free = values.get("swap_free", 0) / 1024
        internal = values.get("internal", 0)
        cache_ext = values.get("cache_ext", 0)
        tmp_ext = values.get("tmp_ext", 0)
        cpu = values.get("cpu", 0)
        ane = values.get("ane", 0)
        return [
            f"RSS {rss:5.1f}G {_spark(self.samples['rss']):<24} | "
            f"SWAP {swap_used:5.1f}G / {swap_free:5.1f}G free {_spark(self.samples['swap']):<20}",
            f"DISK int {internal:6.1f}G | cache_ext {cache_ext:6.1f}G | "
            f"tmp_ext {tmp_ext:6.1f}G",
            f"CPU {cpu:5.1f}% {_spark(self.samples['cpu']):<24} | "
            f"ANE {ane:5.1f}% {_spark(self.samples['ane']):<20}",
            f"STAGE {self.stage}  {self.detail}",
            f"{self._bar(self.percent)} {self.percent:3d}%  {elapsed_text}",
        ]

    def _erase_panel(self) -> None:
        if not self.tty or self._panel_lines == 0:
            return
        self._out.write(f"\033[{self._panel_lines}A\033[J")
        self._out.flush()
        self._panel_lines = 0

    @staticmethod
    def _display_width(text: str) -> int:
        return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)

    def _fit(self, text: str, width: int) -> str:
        if self._display_width(text) <= width:
            return text
        out: list[str] = []
        used = 0
        for ch in text:
            step = 2 if unicodedata.east_asian_width(ch) in "WF" else 1
            if used + step > width - 1:
                break
            out.append(ch)
            used += step
        return "".join(out) + "…"

    def _draw(self, force: bool = False) -> None:
        if not self.tty:
            return
        now = time.monotonic()
        if not force and now - self._last_draw < 0.2:
            return
        self._last_draw = now
        self._erase_panel()
        width = max(40, shutil.get_terminal_size((120, 24)).columns - 1)
        lines = [self._fit(line, width) for line in self._lines()]
        self._out.write("\n".join(lines) + "\n")
        self._out.flush()
        self._panel_lines = len(lines)

    def _loop(self) -> None:
        tick = 0
        while not self.stop.wait(1.0):
            with self.lock:
                self._sample()
                self._draw(force=True)
                tick += 1
                if not self.tty and tick % 10 == 0:
                    self._out.write(
                        f"[debug] progress {self.percent}% stage={self.stage} "
                        f"rss={self.values.get('rss', 0) / 1024:.1f}G "
                        f"swap={self.values.get('swap_used', 0) / 1024:.1f}G "
                        f"cpu={self.values.get('cpu', 0):.1f}%\n"
                    )
                    self._out.flush()

    def update(self, percent: int | None = None, stage: str | None = None,
               detail: str | None = None) -> None:
        with self.lock:
            if percent is not None:
                self.percent = max(self.percent, percent)
            if stage is not None:
                self.stage = stage
            if detail is not None:
                self.detail = detail
            self._draw()

    def debug(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"{stamp} [debug] {message}"
        with self.lock:
            self._erase_panel()
            self._out.write(line + "\n")
            self._out.flush()
            if self.log_file is not None:
                self.log_file.write(line + "\n")
                self.log_file.flush()
            self._draw(force=True)

    def finish(self, message: str = "完成") -> None:
        with self.lock:
            self.stop.set()
            if message in ("构建完成", "DRY RUN"):
                self.percent = 100
            self.stage = message
            self._sample()
            self._draw(force=True)
            if not self.tty:
                elapsed = int(time.monotonic() - self.start)
                self._out.write(f"[debug] {message} ({elapsed}s)\n")
                self._out.flush()
            if self.log_file is not None:
                self.log_file.close()
                self.log_file = None
        self.thread.join(timeout=2)


_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def _strip_ansi(text: str) -> str:
    return _ANSI.sub("", text)


@contextlib.contextmanager
def _capture_output(ui: LiveBuildUI):
    pending: list[str] = []
    try:
        sink_fd = sys.stdout.fileno()
    except Exception:
        sink_fd = 1

    class Writer:
        encoding = "utf-8"
        errors = "replace"

        def write(self, text: str) -> int:
            text = text.replace("\r", "\n")
            pending.append(text)
            while True:
                joined = "".join(pending)
                if "\n" not in joined:
                    break
                line, rest = joined.split("\n", 1)
                pending[:] = [rest]
                line = _strip_ansi(line).strip()
                if line:
                    ui.debug(line)
            return len(text)

        def flush(self) -> None:
            line = _strip_ansi("".join(pending)).strip()
            pending.clear()
            if line:
                ui.debug(line)

        def isatty(self) -> bool:
            return False

        def fileno(self) -> int:
            return sink_fd

    writer = Writer()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = writer
    sys.stderr = writer
    try:
        yield
    finally:
        writer.flush()
        sys.stdout = old_out
        sys.stderr = old_err


def _model_files() -> list[dict]:
    url = (
        f"https://www.modelscope.cn/api/v1/models/{MODEL_REPO}"
        "/repo/files?Revision=master&Root="
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "CoreAI-build/0.1"}
    )
    with _opener().open(request, timeout=30) as response:
        payload = json.loads(response.read())
    files = payload.get("Data", {}).get("Files", [])
    result = []
    for item in files:
        path = item.get("Path")
        size = int(item.get("Size") or 0)
        digest = item.get("Sha256")
        if not path or not digest:
            continue
        result.append({"path": path, "size": size, "sha256": digest})
    return result


def ensure_model(ui: LiveBuildUI) -> None:
    ui.update(stage="检查模型", detail=MODEL_REPO, percent=8)
    files = _model_files()
    total = sum(item["size"] for item in files)
    if total <= 0:
        raise RuntimeError("ModelScope returned no files")
    done = 0
    ui.debug(f"模型来源 {MODEL_REPO}，文件 {len(files)} 个，共 {total / 1e9:.2f} GB")
    for item in files:
        path = MODEL_DIR / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.stat().st_size == item["size"]:
            if _sha256(path) == item["sha256"]:
                done += item["size"]
                ui.debug(f"已存在并校验 {item['path']} ({item['size']} bytes)")
                continue
        part = path.with_suffix(path.suffix + ".part")
        if part.exists():
            part.unlink()
        url = (
            f"https://www.modelscope.cn/models/{MODEL_REPO}"
            f"/resolve/master/{item['path']}"
        )
        ui.update(
            stage="下载模型",
            detail=item["path"],
            percent=8 + int(27 * done / total),
        )
        digest = hashlib.sha256()
        received = 0
        request = urllib.request.Request(
            url, headers={"User-Agent": "CoreAI-build/0.1"}
        )
        with _opener().open(request, timeout=120) as response, part.open("wb") as out:
            while True:
                chunk = response.read(8 * 1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                received += len(chunk)
                ui.update(
                    percent=8 + int(27 * (done + received) / total),
                    detail=f"{item['path']} {received / 1e6:.0f}/{item['size'] / 1e6:.0f} MB",
                )
        if received != item["size"]:
            raise RuntimeError(f"incomplete download: {item['path']}")
        if digest.hexdigest() != item["sha256"]:
            raise RuntimeError(f"sha256 mismatch: {item['path']}")
        part.replace(path)
        done += received
        ui.debug(f"下载并校验完成 {item['path']} ({received} bytes)")
    ui.update(percent=35, stage="模型就绪", detail=str(MODEL_DIR))


def _copy_layer_weights(hf, model) -> None:
    with __import__("torch").no_grad():
        model.embed_tokens.weight.copy_(hf.embed_tokens.weight)
        for local, source in zip(model.model.layers, hf.layers):
            mapped = {}
            for key, target in local.state_dict().items():
                value = source.state_dict()[key]
                if tuple(value.shape) != tuple(target.shape):
                    value = value.reshape(target.shape)
                mapped[key] = value
            local.load_state_dict(mapped, strict=True)
        model.model.norm.load_state_dict(hf.norm.state_dict(), strict=True)


def _build_module(
    config, ctx: int, rope_inputs: bool = False, split_cache: bool = False
):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from coreai_models.models.ios.qwen3 import Qwen3Model
    from coreai_models.primitives.ios.cache import KVCacheHandler, causal_mask
    from coreai_models.primitives.ios.rope import RoPECache
    from coreai_models._hf import resolve_rope_theta

    half = ctx // 2

    class SplitCache:
        def __init__(self, layers: int, kv_dim: int) -> None:
            self.kv = KVCacheHandler(layers, kv_dim)

        def register_kv_cache(self, key_a, value_a, key_b, value_b):
            self.key_a = key_a
            self.value_a = value_a
            self.kv.register_kv_cache(key_b, value_b)

        def update_and_fetch(self, layer_idx, offset, key, value, num_tokens):
            key_b, value_b = self.kv.update_and_fetch(
                layer_idx, offset, key, value, num_tokens
            )
            key_a = self.key_a[layer_idx]
            value_a = self.value_a[layer_idx]
            return (
                torch.cat([key_a, key_b], dim=-1),
                torch.cat([value_a, value_b], dim=-1),
            )

    class Qwen3Embedding(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            cfg = __import__("copy").deepcopy(config)
            cfg.num_hidden_layers = config.num_hidden_layers
            cfg.max_position_embeddings = ctx
            self.model = Qwen3Model(cfg)
            self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
            head_dim = getattr(config, "head_dim", None) or (
                config.hidden_size // config.num_attention_heads
            )
            kv_dim = config.num_key_value_heads * head_dim
            self.kv = (
                SplitCache(config.num_hidden_layers, kv_dim)
                if split_cache
                else KVCacheHandler(config.num_hidden_layers, kv_dim)
            )
            if not rope_inputs:
                self.rope = RoPECache(head_dim, ctx, resolve_rope_theta(config))

        if split_cache:
            def forward(
                self,
                input_ids,
                cos,
                sin,
                in_step,
                causal_mask_t,
                key_cache_a,
                value_cache_a,
                key_cache_b,
                value_cache_b,
            ):
                self.kv.register_kv_cache(
                    key_cache_a, value_cache_a, key_cache_b, value_cache_b
                )
                hidden = self.embed_tokens(input_ids).unsqueeze(2)
                out = self.model(hidden, cos, sin, in_step, causal_mask_t, self.kv)
                pooled = out[:, -1, 0, :]
                return F.normalize(pooled, p=2, dim=-1, eps=1e-12)
        elif rope_inputs:
            def forward(self, input_ids, cos, sin, in_step, causal_mask_t, key_cache, value_cache):
                self.kv.register_kv_cache(key_cache, value_cache)
                hidden = self.embed_tokens(input_ids).unsqueeze(2)
                out = self.model(hidden, cos, sin, in_step, causal_mask_t, self.kv)
                pooled = out[:, -1, 0, :]
                return F.normalize(pooled, p=2, dim=-1, eps=1e-12)
        else:
            def forward(self, input_ids, position_ids, in_step, causal_mask_t, key_cache, value_cache):
                self.kv.register_kv_cache(key_cache, value_cache)
                hidden = self.embed_tokens(input_ids).unsqueeze(2)
                cos, sin = self.rope.gather_cos_sin(position_ids)
                out = self.model(hidden, cos, sin, in_step, causal_mask_t, self.kv)
                pooled = out[:, -1, 0, :]
                return F.normalize(pooled, p=2, dim=-1, eps=1e-12)

    module = Qwen3Embedding()
    return module


def _register_rope_gather_without_constraints(converter) -> None:
    import numpy as np
    from coreai._compiler.dialects import coreai
    from coreai._compiler.ir import OpResultList, Value
    from coreai_torch._utils import generate_composite_decl
    from coreai_models.export import mlir_ops

    globals()["Value"] = Value
    globals()["OpResultList"] = OpResultList

    def lower_rope_gather(values_map, node, location):  # type: ignore[no-untyped-def]
        pos_ids, cos, sin = mlir_ops._get_operands(values_map, node, [0, 1, 2])
        composite_decl = generate_composite_decl(
            pos_ids.context,
            "rope_cached_cos_sin_gather",
            ["pos_ids", "cos_cache", "sin_cache"],
            ["gathered_cos", "gathered_sin"],
            {},
        )

        @coreai.graph(no_inline=True, composite_decl=composite_decl)
        def rope_gather(
            pos_ids: Value, cos_cache: Value, sin_cache: Value
        ) -> OpResultList:
            pos_ids = coreai.cast(pos_ids, dtype=np.int32)
            pos_ids = coreai.expand_dims(pos_ids, [2])
            gathered_cos = coreai.gather_nd(cos_cache, pos_ids)
            gathered_sin = coreai.gather_nd(sin_cache, pos_ids)
            return gathered_cos, gathered_sin

        gathered_cos, gathered_sin = rope_gather(pos_ids, cos, sin)
        return [gathered_cos, gathered_sin]

    converter.register_torch_lowering(
        "coreai::rope_gather_cached_cos_sin.default", allow_override=True
    )(lower_rope_gather)


def build_embedding(
    ui: LiveBuildUI,
    ctx: int,
    query_len: int | None = None,
    rope_no_constraints: bool = False,
    rope_inputs: bool = False,
    split_cache: bool = False,
    keep_functionalization: bool = False,
) -> Path:
    import torch
    from transformers import AutoModel, AutoTokenizer, Qwen3Config
    from coreai_torch import TorchConverter
    from coreai_models.export.mlir_ops import (
        register_custom_torch_lowering,
        remove_functionalization,
    )
    from coreai_models.primitives.ios.cache import causal_mask
    from coreai_models._hf import resolve_rope_theta

    query_len = ctx if query_len is None else query_len
    suffix = "" if query_len == ctx else f"-q{query_len}"
    if rope_no_constraints:
        suffix += "-nocopy"
    if rope_inputs:
        suffix += "-ropein"
    if split_cache:
        suffix += "-split"
    if keep_functionalization:
        suffix += "-nofunc"
    output_name = f"qwen3-embedding-0.6b-static-fp16-ctx{ctx}{suffix}"
    bundle = MODELS_DIR / output_name
    asset = bundle / f"{output_name}.aimodel"
    if bundle.exists():
        raise RuntimeError(f"输出已存在，拒绝覆盖: {bundle}")

    ui.update(percent=40, stage="读取配置", detail="Qwen3Config")
    config = Qwen3Config.from_pretrained(MODEL_DIR, local_files_only=True)
    ui.debug(
        f"配置: layers={config.num_hidden_layers} hidden={config.hidden_size} "
        f"vocab={config.vocab_size} ctx={ctx}"
    )

    ui.update(percent=43, stage="读取 tokenizer", detail="left padding")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ui.debug(
        f"tokenizer: vocab={len(tokenizer)} pad={tokenizer.pad_token!r} "
        f"pad_id={tokenizer.pad_token_id}"
    )

    ui.update(percent=48, stage="加载 HF 权重", detail="FP16")
    hf = AutoModel.from_pretrained(
        MODEL_DIR, dtype=torch.float16, local_files_only=True
    ).eval()
    ui.debug("HF Qwen3Model 权重已加载")
    if split_cache and not rope_inputs:
        raise RuntimeError("--split-cache 目前需要同时使用 --rope-inputs")
    module = _build_module(
        config, ctx, rope_inputs=rope_inputs, split_cache=split_cache
    )
    ui.update(percent=54, stage="复制层权重", detail="28 layers")
    _copy_layer_weights(hf, module)
    module = module.to(torch.float16).eval()
    del hf
    ui.debug("28 层、final norm、token embedding 已复制到导出模块")

    torch.set_grad_enabled(False)
    torch.set_num_threads(2)
    hidden = config.hidden_size
    head_dim = getattr(config, "head_dim", None) or (
        hidden // config.num_attention_heads
    )
    kv_dim = config.num_key_value_heads * head_dim
    state_sample = {
        "in_step": torch.zeros(1, dtype=torch.int32),
        "causal_mask_t": causal_mask(ctx, query_len, 0, dtype=torch.float16),
        "key_cache": torch.zeros(
            (config.num_hidden_layers, 1, kv_dim, 1, ctx), dtype=torch.float16
        ),
        "value_cache": torch.zeros(
            (config.num_hidden_layers, 1, kv_dim, 1, ctx), dtype=torch.float16
        ),
    }
    if split_cache:
        half = ctx // 2
        split_shape = (config.num_hidden_layers, 1, kv_dim, 1, half)
        sample = {
            "input_ids": torch.zeros((1, query_len), dtype=torch.int32),
            "cos": torch.zeros((1, query_len, head_dim), dtype=torch.float16),
            "sin": torch.zeros((1, query_len, head_dim), dtype=torch.float16),
            "in_step": torch.zeros(1, dtype=torch.int32),
            "causal_mask_t": causal_mask(ctx, query_len, 0, dtype=torch.float16),
            "key_cache_a": torch.zeros(split_shape, dtype=torch.float16),
            "value_cache_a": torch.zeros(split_shape, dtype=torch.float16),
            "key_cache_b": torch.zeros(split_shape, dtype=torch.float16),
            "value_cache_b": torch.zeros(split_shape, dtype=torch.float16),
        }
        export_input_names = [
            "input_ids",
            "cos",
            "sin",
            "in_step",
            "causal_mask",
            "key_cache_a",
            "value_cache_a",
        ]
        export_state_names = ["key_cache_b", "value_cache_b"]
    elif rope_inputs:
        sample = {
            "input_ids": torch.zeros((1, query_len), dtype=torch.int32),
            "cos": torch.zeros((1, query_len, head_dim), dtype=torch.float16),
            "sin": torch.zeros((1, query_len, head_dim), dtype=torch.float16),
            **state_sample,
        }
        export_input_names = ["input_ids", "cos", "sin", "in_step", "causal_mask"]
        export_state_names = ["key_cache", "value_cache"]
    else:
        sample = {
            "input_ids": torch.zeros((1, query_len), dtype=torch.int32),
            "position_ids": torch.arange(query_len, dtype=torch.int32).unsqueeze(0),
            **state_sample,
        }
        export_input_names = ["input_ids", "position_ids", "in_step", "causal_mask"]
        export_state_names = ["key_cache", "value_cache"]
    cache_sample = sample.get("key_cache", sample.get("key_cache_b"))
    ui.update(percent=58, stage="构造样本", detail="token/rope/mask/KV")
    ui.debug(
        "样本: input_ids=[1,%d] mask=%s KV=%s query_len=%d rope_inputs=%s split_cache=%s"
        % (
            query_len,
            tuple(sample["causal_mask_t"].shape),
            tuple(cache_sample.shape),
            query_len,
            rope_inputs,
            split_cache,
        )
    )

    decomp = torch.export.default_decompositions()
    for op in (torch.ops.aten.silu.default, torch.ops.aten.silu.out):
        try:
            decomp.pop(op)
        except KeyError:
            pass
    ui.update(percent=62, stage="torch.export", detail="trace embedding graph")
    with torch.no_grad():
        program = torch.export.export(module, args=(), kwargs=sample)
        program = program.run_decompositions(decomp)
        if not keep_functionalization:
            remove_functionalization(program)
    ui.debug("torch.export 完成，图已去 functionalization")
    ui.update(percent=72, stage="Core AI 转换", detail="TorchConverter")
    converter = TorchConverter()
    register_custom_torch_lowering(converter)
    if rope_no_constraints:
        ui.debug("RoPE gather: 跳过 copy_with_constraints（实验）")
        _register_rope_gather_without_constraints(converter)
    converter.add_exported_program(
        program,
        input_names=export_input_names,
        state_names=export_state_names,
        output_names=["embedding"],
        entrypoint_name="embed",
    )
    coreai_program = converter.to_coreai()
    ui.debug("Core AI 转换完成")

    ui.update(percent=86, stage="保存资产", detail=str(asset))
    bundle.mkdir(parents=True, exist_ok=True)
    coreai_program.save_asset(asset)
    bytes_total = sum(p.stat().st_size for p in asset.rglob("*") if p.is_file())
    ui.debug(f"资产已保存: {asset} ({bytes_total} bytes)")

    ui.update(percent=92, stage="保存 tokenizer", detail="bundle/tokenizer")
    tokenizer_dir = bundle / "tokenizer"
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"):
        source = MODEL_DIR / name
        if source.is_file():
            shutil.copy2(source, tokenizer_dir / name)
    ui.debug(f"tokenizer 已复制到 {tokenizer_dir}")

    metadata = {
        "metadata_version": "0.2",
        "kind": "embedding",
        "name": output_name,
        "assets": {"main": f"{output_name}.aimodel"},
        "embedding": {
            "dimension": hidden,
            "max_context_length": ctx,
            "query_chunk_size": query_len,
            "prefill": "chunked" if query_len < ctx else "full",
            "rope": "input" if rope_inputs else "cached_gather",
            "rope_theta": float(resolve_rope_theta(config)) if rope_inputs else None,
            "head_dim": head_dim,
            "cache_layout": "split" if split_cache else "flat",
            "cache_half": ctx // 2 if split_cache else None,
            "pooling": "last_token",
            "normalize": True,
            "padding_side": "left",
            "attention_mask": "causal+padding",
            "instruction_aware": True,
        },
        "language": {
            "tokenizer": "Qwen/Qwen3-Embedding-0.6B",
            "max_context_length": ctx,
            "embedded_tokenizer": True,
        },
        "source": {
            "model_definition": "torch",
            "hf_model_id": "Qwen/Qwen3-Embedding-0.6B",
        },
        "compression": None,
    }
    (bundle / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    ui.debug(f"metadata 已写入 {bundle / 'metadata.json'}")
    ui.update(percent=98, stage="校验", detail="bundle 文件")
    ui.debug(f"构建完成: {bundle}")
    return bundle


def run_build(
    target: str,
    *,
    ctx: int = DEFAULT_CTX,
    query_len: int | None = None,
    rope_no_constraints: bool = False,
    rope_inputs: bool = False,
    split_cache: bool = False,
    keep_functionalization: bool = False,
    dry_run: bool = False,
    thinking: bool = False,
    log_file: str | None = None,
) -> int:
    ui = LiveBuildUI(log_file)
    try:
        if target not in (TARGET, "qwen3-embedding", "embedding-0.6b"):
            raise RuntimeError(
                f"未知目标 {target!r}；当前支持 {TARGET}"
            )
        if thinking:
            raise RuntimeError(
                "Qwen3-Embedding 没有 thinking 模式；thinking 属于 Qwen3-0.6B 聊天模型。"
            )
        if ctx < 128 or ctx > 32768:
            raise RuntimeError("--ctx 必须在 128..32768")
        if query_len is not None and not 1 <= query_len <= ctx:
            raise RuntimeError("--query-len 必须在 1..ctx；32768 建议 256")
        ui.update(percent=2, stage="预检", detail=target)
        ui.debug(
            f"target={target} ctx={ctx} query_len={query_len or ctx} "
            f"rope_no_constraints={rope_no_constraints} rope_inputs={rope_inputs} "
            f"split_cache={split_cache} keep_functionalization={keep_functionalization} "
            f"model_dir={MODEL_DIR}"
        )
        ui.debug(f"输出目录={MODELS_DIR}")
        if not MODEL_DIR.is_dir():
            ui.debug("本地模型不存在，构建时将自动从 ModelScope 下载")
        if dry_run:
            ui.debug(
                f"DRY RUN: would ensure {MODEL_REPO}, export "
                f"{TARGET} FP16 ctx={ctx} query_len={query_len or ctx}, "
                "last-token pooling + L2 normalize"
            )
            ui.update(percent=100, stage="DRY RUN", detail="未加载权重")
            ui.finish("DRY RUN")
            return 0
        ensure_model(ui)
        with _capture_output(ui):
            result = build_embedding(
                ui,
                ctx,
                query_len,
                rope_no_constraints=rope_no_constraints,
                rope_inputs=rope_inputs,
                split_cache=split_cache,
                keep_functionalization=keep_functionalization,
            )
        ui.debug(f"结果: {result}")
        ui.finish("构建完成")
        return 0
    except Exception as exc:
        ui.debug(f"[error] {type(exc).__name__}: {exc}")
        for line in traceback.format_exc().splitlines()[-8:]:
            ui.debug(line)
        ui.finish("失败")
        return 1


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="构建 Qwen3-Embedding-0.6B 静态 FP16 bundle")
    parser.add_argument("target", nargs="?", default=TARGET)
    parser.add_argument("--ctx", type=int, default=DEFAULT_CTX)
    parser.add_argument(
        "--query-len",
        type=int,
        default=None,
        help="每张静态图的 query 长度；32768 上下文建议 256",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument(
        "--rope-no-constraints",
        action="store_true",
        help="实验：RoPE gather 不使用 copy_with_constraints",
    )
    parser.add_argument(
        "--rope-inputs",
        action="store_true",
        help="实验：cos/sin 作为图输入，绕过 RoPE gather/copy",
    )
    parser.add_argument(
        "--keep-functionalization",
        action="store_true",
        help="实验：跳过 remove_functionalization，保留 mutable cache op",
    )
    parser.add_argument(
        "--split-cache",
        action="store_true",
        help="实验：KV cache 拆成两个半长 cache，规避 ANE 32768 slice update",
    )
    parser.add_argument("--log", default=None)
    args = parser.parse_args(argv)
    return run_build(
        args.target,
        ctx=args.ctx,
        query_len=args.query_len,
        rope_no_constraints=args.rope_no_constraints,
        rope_inputs=args.rope_inputs,
        split_cache=args.split_cache,
        keep_functionalization=args.keep_functionalization,
        dry_run=args.dry_run,
        thinking=args.thinking,
        log_file=args.log,
    )


if __name__ == "__main__":
    sys.exit(main())
