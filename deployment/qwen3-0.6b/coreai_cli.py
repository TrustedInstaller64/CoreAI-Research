#!/usr/bin/env python3
"""Minimal Ollama-like CLI for the local Core AI llm-server.

This client talks directly to the OpenAI-compatible server on 127.0.0.1:8766.
It uses only the Python standard library.

Examples:
  ./coreai run qwen3-0.6b "用一句话介绍你自己"
  ./coreai run qwen3-0.6b
  ./coreai run "用一句话介绍你自己"
  ./coreai list
  ./coreai ps
  ./coreai stop
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DEFAULT_BINARY = ROOT / "cache/swift-build/out/Products/Release/llm-server"
DEFAULT_BASE_URL = "http://127.0.0.1:8766"
DEFAULT_SERVER_LOG = ROOT / "logs/cli-server.log"
DEFAULT_PID_FILE = ROOT / "logs/cli-server.pid"

LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}
LEVEL_NAMES = {10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR"}
HOST_ENV = "COREAI_HOST"
DEFAULT_MODEL_ENV = "COREAI_MODEL"


@dataclass(frozen=True)
class ModelInfo:
    name: str
    path: Path
    bundle: str
    ctx: int
    size_bytes: int
    source: str | None
    status: str
    kind: str = "llm"


def base_url() -> str:
    return os.environ.get(HOST_ENV, DEFAULT_BASE_URL)


def _model_roots() -> list[Path]:
    roots: list[Path] = []
    local = ROOT / "models"
    if local.is_dir():
        roots.append(local)
    for child in sorted(ROOT.parent.iterdir()):
        if child == ROOT or not child.is_dir():
            continue
        models = child / "models"
        if models.is_dir():
            roots.append(models)
    return roots


def discover_models(logger: Logger | None = None) -> list[ModelInfo]:
    found: dict[str, ModelInfo] = {}
    for root in _model_roots():
        for metadata in sorted(root.glob("*/metadata.json")):
            try:
                data = json.loads(metadata.read_text(encoding="utf-8"))
                kind = str(data.get("kind") or "llm")
                if kind not in ("llm", "embedding"):
                    continue
                language = data.get("language") or {}
                if "max_context_length" not in language:
                    continue
                bundle = data.get("name") or metadata.parent.name
                source = (data.get("source") or {}).get("hf_model_id")
                base = None
                if source and "/" in source and not Path(source).is_absolute():
                    base = source.split("/")[-1].lower()
                if not base:
                    base = bundle.lower()
                    marker = base.find("-static")
                    if marker > 0:
                        base = base[:marker]
                    if "-ctx" in base:
                        base = base.split("-ctx", 1)[0]
                ctx = int(language.get("max_context_length") or 0)
                name = base if ctx == 256 else f"{base}-ctx{ctx}"
                if kind == "embedding":
                    status = "embedding"
                elif ctx > 4096 or "exp" in bundle.lower():
                    status = "experimental"
                elif ctx == 256 and base == "qwen3-0.6b":
                    status = "ready"
                elif ctx == 256:
                    status = "untested"
                else:
                    status = "unverified"
                status_file = metadata.parent / "runtime-status.json"
                if status_file.is_file():
                    try:
                        override = json.loads(
                            status_file.read_text(encoding="utf-8")
                        ).get("status")
                        if override:
                            status = str(override)
                    except Exception as exc:
                        if logger is not None:
                            logger.debug(f"跳过状态文件 {status_file}: {exc}")
                size = sum(
                    path.stat().st_size
                    for path in metadata.parent.rglob("*")
                    if path.is_file()
                )
                info = ModelInfo(
                    name=name,
                    path=metadata.parent,
                    bundle=bundle,
                    ctx=ctx,
                    size_bytes=size,
                    source=source,
                    status=status,
                    kind=kind,
                )
                previous = found.get(name)
                if previous is None or (
                    info.ctx == 256 and previous.ctx != 256
                ):
                    found[name] = info
            except Exception as exc:
                if logger is not None:
                    logger.debug(f"跳过模型 {metadata}: {exc}")
    return sorted(found.values(), key=lambda item: (item.name, -item.ctx))


def default_model(models: list[ModelInfo] | None = None) -> ModelInfo:
    models = [
        model for model in (models or discover_models()) if model.kind == "llm"
    ]
    if not models:
        raise CLIError(f"没有找到可用的聊天模型 bundle（扫描 {ROOT.parent}/*/models）")
    requested = os.environ.get(DEFAULT_MODEL_ENV)
    if requested:
        for model in models:
            if requested.lower() in (model.name.lower(), model.bundle.lower()):
                return model
    for model in models:
        if model.name == "qwen3-0.6b" and model.status == "ready":
            return model
    for model in models:
        if model.status == "ready":
            return model
    return models[0]


def resolve_model(name: str | None, *, kind: str = "llm") -> ModelInfo:
    all_models = discover_models()
    models = [
        model
        for model in all_models
        if kind == "any" or model.kind == kind
    ]
    if not models:
        raise CLIError(f"没有找到可用的模型 bundle（扫描 {ROOT.parent}/*/models）")
    if not name or name.lower() in ("default", "latest"):
        return default_model(all_models)
    key = name.strip().lower()
    if ":" in key:
        base, tag = key.split(":", 1)
        key = base if tag in ("latest", "256") else f"{base}-ctx{tag}"
    for model in models:
        if key in (model.name.lower(), model.bundle.lower()):
            return model
    suffix = [model for model in models if model.name.lower().endswith(key)]
    if len(suffix) == 1:
        return suffix[0]
    if kind == "llm":
        embedding = [
            model
            for model in all_models
            if model.kind == "embedding"
            and key in (model.name.lower(), model.bundle.lower())
        ]
        if embedding:
            raise CLIError(
                f"{name} 是 embedding 模型，不能作为聊天模型启动；"
                "请用对应的 embed 流程。"
            )
    if "1.7b" in key:
        raise CLIError(
            "没有完整的 Qwen3-1.7B llm-server bundle。当前 1.7B 只有 "
            "deployment/qwen3-1.7b/strata_blocks/ 下的分块实验资产，"
            "不能直接作为聊天模型启动。"
        )
    names = ", ".join(model.name for model in models)
    raise CLIError(f"未找到模型 {name}；可用: {names}")


def _warn_model_status(model: ModelInfo, logger: Logger) -> None:
    if model.status in ("runtime-failed", "experimental"):
        logger.warning(
            f"{model.name} 状态为 {model.status}；可能无法正常生成。"
        )


def _looks_like_model(name: str) -> bool:
    low = name.lower()
    if "/" in name or low.startswith(("qwen", "llama", "gemma", "mistral", "coreai")):
        return True
    return (
        ":" in low
        or (low.endswith("b") and any(ch.isdigit() for ch in low))
    )


class Logger:
    """Small leveled logger: stderr + optional append-only file."""

    def __init__(self, level: str = "info", path: str | None = None) -> None:
        self.threshold = LEVELS[level]
        self.file = None
        if path:
            p = Path(path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self.file = open(p, "a", encoding="utf-8")

    def _emit(self, level: int, message: str) -> None:
        if level < self.threshold:
            return
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"{stamp} [{LEVEL_NAMES[level]}] {message}"
        print(line, file=sys.stderr, flush=True)
        if self.file is not None:
            self.file.write(line + "\n")
            self.file.flush()

    def debug(self, message: str) -> None:
        self._emit(LEVELS["debug"], message)

    def info(self, message: str) -> None:
        self._emit(LEVELS["info"], message)

    def warning(self, message: str) -> None:
        self._emit(LEVELS["warning"], message)

    def error(self, message: str) -> None:
        self._emit(LEVELS["error"], message)

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
            self.file = None


class CLIError(Exception):
    pass


class HTTPStatusError(CLIError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


def _split_base(base_url: str) -> tuple[str, int]:
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", ""):
        raise CLIError(f"只支持 http base URL，收到: {base_url}")
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 80
    return host, port


def _request(
    base_url: str,
    method: str,
    path: str,
    body: dict[str, Any] | None,
    logger: Logger,
    *,
    timeout: float,
    stream: bool = False,
    extra_headers: dict[str, str] | None = None,
) -> tuple[HTTPConnection, Any]:
    host, port = _split_base(base_url)
    headers = {"Content-Type": "application/json"}
    if stream:
        headers["Accept"] = "text/event-stream"
    if extra_headers:
        headers.update(extra_headers)
    payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    logger.debug(f"HTTP -> {method} {base_url}{path} body={len(payload) if payload else 0}B")
    conn = HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
    except (ConnectionRefusedError, socket.timeout, OSError) as exc:
        conn.close()
        raise CLIError(f"无法连接模型服务 {base_url}: {exc}") from exc
    logger.debug(f"HTTP <- {response.status} {response.reason} content-type={response.getheader('Content-Type')}")
    if response.status >= 400:
        raw = response.read()
        conn.close()
        message = raw.decode("utf-8", "replace")
        try:
            parsed = json.loads(message)
            message = parsed.get("error", {}).get("message", message)
        except Exception:
            pass
        raise HTTPStatusError(response.status, message)
    return conn, response


def _read_json_response(conn: HTTPConnection, response: Any) -> dict[str, Any]:
    try:
        raw = response.read()
    finally:
        conn.close()
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise CLIError(f"服务返回了无效 JSON: {raw[:200]!r}") from exc


def _get_json(base_url: str, path: str, logger: Logger, timeout: float = 3.0) -> dict[str, Any]:
    conn, response = _request(base_url, "GET", path, None, logger, timeout=timeout)
    return _read_json_response(conn, response)


def get_ready(base_url: str, logger: Logger, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        data = _get_json(base_url, "/ready", logger, timeout=timeout)
    except (CLIError, HTTPException):
        return None
    return data if data.get("status") == "ready" else None


def get_stats(base_url: str, logger: Logger) -> dict[str, Any] | None:
    try:
        return _get_json(base_url, "/v1/stats", logger, timeout=3.0)
    except (CLIError, HTTPException):
        return None


def _tail(path: Path, lines: int = 30) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return ""


class ServerManager:
    def __init__(
        self,
        base_url: str,
        logger: Logger,
        *,
        model_path: Path,
        model_name: str,
        binary: Path = DEFAULT_BINARY,
        server_log: Path = DEFAULT_SERVER_LOG,
        pid_file: Path = DEFAULT_PID_FILE,
        startup_timeout: float = 900.0,
        server_verbose: bool = False,
        clear_cache: bool = False,
        max_tokens: int = 96,
        temperature: float = 0.7,
        thinking: bool = False,
    ) -> None:
        self.base_url = base_url
        self.logger = logger
        self.model_path = model_path
        self.model_name = model_name
        self.binary = binary
        self.server_log = server_log
        self.pid_file = pid_file
        self.startup_timeout = startup_timeout
        self.server_verbose = server_verbose
        self.clear_cache = clear_cache
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.thinking = thinking
        self.process: subprocess.Popen[bytes] | None = None

    def ready(self) -> dict[str, Any] | None:
        return get_ready(self.base_url, self.logger)

    def _port_in_use(self) -> bool:
        host, port = _split_base(self.base_url)
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            return False

    def start(self) -> bool:
        """Start the server. Returns True if this manager started it."""
        ready = self.ready()
        if ready is not None:
            self.logger.info(
                f"已附着现有服务 model={ready.get('model')} ctx={ready.get('max_context_length')} "
                f"busy={ready.get('busy')}"
            )
            return False
        if self._port_in_use():
            raise CLIError(
                f"{self.base_url} 已被占用，但 /ready 不是 ready；"
                "请先检查现有进程，或换一个端口。"
            )
        if not self.binary.is_file():
            raise CLIError(f"找不到 llm-server: {self.binary}")
        if not (self.binary.stat().st_mode & 0o111):
            raise CLIError(f"llm-server 不可执行: {self.binary}")
        if not (self.model_path / "metadata.json").is_file():
            raise CLIError(f"模型目录无效，缺少 metadata.json: {self.model_path}")

        self.server_log.parent.mkdir(parents=True, exist_ok=True)
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        if self.pid_file.exists():
            self.logger.warning(f"发现已有 PID 文件 {self.pid_file}，先尝试停止旧服务")
            self.stop()

        cmd = [
            str(self.binary),
            "--model", str(self.model_path),
            "--variant", "static-shape",
            "--port", str(_split_base(self.base_url)[1]),
            "--server-model-name", self.model_name,
            "--max-tokens", str(self.max_tokens),
            "--temperature", str(self.temperature),
            "--max-queue-depth", "1",
        ]
        if self.thinking:
            cmd += ["--default-reasoning-effort", "medium"]
        else:
            cmd.append("--no-thinking")
        if self.clear_cache:
            cmd.append("--clear-coreai-cache")
        if self.server_verbose:
            cmd.append("--verbose")
        self.logger.info(f"启动 llm-server: {self.model_path.name}")
        self.logger.debug("命令: " + " ".join(cmd))
        log_handle = open(self.server_log, "ab")
        try:
            self.process = subprocess.Popen(
                cmd,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
            )
        finally:
            log_handle.close()
        assert self.process is not None
        self.pid_file.write_text(str(self.process.pid), encoding="utf-8")
        self.logger.info(
            f"服务进程 pid={self.process.pid}，等待 /ready（最长 {int(self.startup_timeout)} 秒）"
        )
        start = time.monotonic()
        try:
            last_note = start
            while True:
                if self.process.poll() is not None:
                    tail = _tail(self.server_log)
                    raise CLIError(
                        f"llm-server 提前退出，exit={self.process.returncode}。日志尾部:\n{tail}"
                    )
                ready = self.ready()
                if ready is not None:
                    elapsed = time.monotonic() - start
                    self.logger.info(
                        f"服务已就绪（{elapsed:.1f}s） model={ready.get('model')} "
                        f"ctx={ready.get('max_context_length')} cache="
                        f"{ready.get('cache', {}).get('used_tokens')}/"
                        f"{ready.get('cache', {}).get('max_tokens')}"
                    )
                    return True
                now = time.monotonic()
                if now - start >= self.startup_timeout:
                    raise CLIError(
                        f"等待 /ready 超时（{int(self.startup_timeout)}s）。"
                        f"日志: {self.server_log}"
                    )
                if now - last_note >= 15:
                    rss = self._rss_kb()
                    self.logger.info(
                        f"仍在加载 {now - start:.0f}s，pid={self.process.pid}"
                        + (f"，rss={rss / 1024:.0f} MiB" if rss else "")
                    )
                    last_note = now
                time.sleep(2)
        except Exception:
            try:
                self.stop()
            except CLIError:
                pass
            raise

    def _rss_kb(self) -> int | None:
        if self.process is None:
            return None
        try:
            out = subprocess.run(
                ["ps", "-p", str(self.process.pid), "-o", "rss="],
                capture_output=True, text=True, timeout=2,
            ).stdout.strip()
            return int(out) if out else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    def stop(self) -> None:
        if not self.pid_file.exists():
            self.logger.warning("没有本 CLI 启动的 PID 文件；未停止任何进程")
            return
        try:
            pid = int(self.pid_file.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            self.logger.warning(f"PID 文件无效: {self.pid_file}")
            self.pid_file.unlink(missing_ok=True)
            return
        expected = str(self.binary.resolve())
        try:
            comm = subprocess.run(
                ["ps", "-p", str(pid), "-o", "comm="],
                capture_output=True, text=True, timeout=3,
            ).stdout.strip()
        except subprocess.SubprocessError:
            comm = ""
        if not comm:
            self.logger.info(f"PID {pid} 已不存在，清理 PID 文件")
            self.pid_file.unlink(missing_ok=True)
            return
        if comm != expected:
            raise CLIError(
                f"拒绝停止 PID {pid}: 可执行路径不匹配\n  实际: {comm}\n  期望: {expected}"
            )
        self.logger.info(f"停止 llm-server pid={pid}")
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        for _ in range(50):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
        else:
            self.logger.warning(f"pid={pid} 未在 10 秒内退出，发送 SIGKILL")
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self.pid_file.unlink(missing_ok=True)
        self.process = None


def _stats_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> tuple[int | None, int | None]:
    if not before or not after:
        return None, None
    try:
        return (
            int(after.get("total_prompt_tokens", 0)) - int(before.get("total_prompt_tokens", 0)),
            int(after.get("total_gen_tokens", 0)) - int(before.get("total_gen_tokens", 0)),
        )
    except (TypeError, ValueError):
        return None, None


def _stream_chat(
    base_url: str,
    body: dict[str, Any],
    logger: Logger,
    *,
    show_reasoning: bool,
    session_id: str,
) -> tuple[str, str, str | None, bool]:
    conn, response = _request(
        base_url, "POST", "/v1/chat/completions", body, logger,
        timeout=300.0, stream=True, extra_headers={"X-Session-ID": session_id},
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason: str | None = None
    saw_done = False
    chunks = 0
    printed_content = False
    try:
        while True:
            line = response.readline()
            if not line:
                break
            text = line.decode("utf-8", "replace").rstrip("\r\n")
            if not text:
                continue
            if not text.startswith("data:"):
                logger.debug(f"SSE 忽略非 data 行: {text[:80]}")
                continue
            data = text[5:].strip()
            if data == "[DONE]":
                saw_done = True
                logger.debug("SSE [DONE]")
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                logger.warning(f"SSE JSON 解析失败: {data[:120]}")
                continue
            chunks += 1
            for choice in obj.get("choices", []):
                delta = choice.get("delta") or {}
                piece = delta.get("content")
                if piece:
                    content_parts.append(piece)
                    print(piece, end="", flush=True)
                    printed_content = True
                thinking = delta.get("reasoning_content")
                if thinking:
                    reasoning_parts.append(thinking)
                    if show_reasoning:
                        print(thinking, end="", file=sys.stderr, flush=True)
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    finally:
        conn.close()
    if printed_content:
        print(flush=True)
    if not saw_done:
        logger.warning("SSE 流结束但未收到 [DONE]；可能被取消或异常中断")
    logger.debug(f"SSE chunks={chunks} finish={finish_reason}")
    return "".join(content_parts), "".join(reasoning_parts), finish_reason, saw_done


def _non_stream_chat(
    base_url: str,
    body: dict[str, Any],
    logger: Logger,
    *,
    show_reasoning: bool,
    session_id: str,
) -> tuple[str, str, str | None, dict[str, Any] | None]:
    conn, response = _request(
        base_url, "POST", "/v1/chat/completions", body, logger,
        timeout=300.0, stream=False, extra_headers={"X-Session-ID": session_id},
    )
    data = _read_json_response(conn, response)
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning = message.get("reasoning_content") or ""
    if show_reasoning and reasoning:
        print(reasoning, end="", file=sys.stderr, flush=True)
    print(content, flush=True)
    return content, reasoning, choice.get("finish_reason"), data.get("usage")


def _build_body(
    model: str,
    messages: list[dict[str, str]],
    *,
    stream: bool,
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    reasoning_effort: str,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    return body


def _candidate_messages(
    system: str | None,
    history: list[dict[str, str]],
    user_text: str,
    history_turns: int,
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    # Keep at most N user/assistant pairs; still subject to server context limits.
    trimmed = history[-(history_turns * 2):]
    messages.extend(trimmed)
    messages.append({"role": "user", "content": user_text})
    return messages


def _chat_once_with_retry(
    *,
    base_url: str,
    model: str,
    system: str | None,
    history: list[dict[str, str]],
    user_text: str,
    history_turns: int,
    stream: bool,
    max_tokens: int,
    temperature: float | None,
    top_p: float | None,
    reasoning_effort: str,
    logger: Logger,
    show_reasoning: bool,
    session_id: str,
) -> tuple[str, str, str | None, list[dict[str, str]], dict[str, Any] | None, bool]:
    """Run one turn, dropping the oldest pair once on a context-length 400."""
    dropped = False
    while True:
        messages = _candidate_messages(system, history, user_text, history_turns)
        body = _build_body(
            model, messages, stream=stream, max_tokens=max_tokens,
            temperature=temperature, top_p=top_p, reasoning_effort=reasoning_effort,
        )
        stats_before = get_stats(base_url, logger) if stream else None
        try:
            if stream:
                content, reasoning, finish, saw_done = _stream_chat(
                    base_url, body, logger,
                    show_reasoning=show_reasoning, session_id=session_id,
                )
                usage = None
                stats_after = get_stats(base_url, logger)
                prompt_delta, gen_delta = _stats_delta(stats_before, stats_after)
                if prompt_delta is not None:
                    usage = {
                        "prompt_tokens": prompt_delta,
                        "completion_tokens": gen_delta,
                        "total_tokens": (prompt_delta + (gen_delta or 0)),
                        "source": "stats_delta",
                    }
                return content, reasoning, finish, messages, usage, saw_done
            content, reasoning, finish, usage = _non_stream_chat(
                base_url, body, logger,
                show_reasoning=show_reasoning, session_id=session_id,
            )
            return content, reasoning, finish, messages, usage, True
        except HTTPStatusError as exc:
            if exc.status == 400 and "exceeds context length" in str(exc).lower() and history and not dropped:
                logger.warning("上下文不足，丢弃最旧的一轮对话后重试一次")
                history[:] = history[2:] if len(history) >= 2 else []
                dropped = True
                continue
            raise


def _print_usage_and_warnings(
    *,
    ready: dict[str, Any] | None,
    usage: dict[str, Any] | None,
    finish: str | None,
    max_tokens: int,
    logger: Logger,
) -> None:
    ctx = int((ready or {}).get("max_context_length") or 0)
    if usage:
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        source = usage.get("source", "usage")
        logger.info(f"tokens: prompt={prompt} completion={completion} source={source}")
        if ctx and prompt is not None and completion is not None:
            used = prompt + completion
            logger.info(f"上下文使用约 {used}/{ctx} tokens")
            if used >= int(ctx * 0.95):
                logger.warning("已接近上下文上限；建议输入 /clear 或缩短历史")
    if finish == "length":
        logger.warning(f"达到本次生成上限（max_tokens={max_tokens}）")
    elif finish == "stop" and usage and ctx and usage.get("completion_tokens") is not None:
        # The server may report "stop" when the engine truncated at the context limit.
        total = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        if total >= ctx - 2 and int(usage.get("completion_tokens") or 0) < max_tokens:
            logger.warning("可能触发了上下文截断；服务端在 256 边界上可能仍报告 finish_reason=stop")


def _ensure_server(
    manager: ServerManager,
    *,
    logger: Logger,
) -> tuple[dict[str, Any], bool]:
    ready = manager.ready()
    if ready is not None:
        running = ready.get("model")
        if running and running != manager.model_name:
            raise CLIError(
                f"服务正在运行 {running}，请求的是 {manager.model_name}；"
                "先运行 `coreai stop` 再切换模型。"
            )
        if manager.clear_cache:
            logger.warning(
                "服务已在运行，--clear-cache 不会生效；"
                "先 `coreai stop` 再重新启动。"
            )
        return ready, False
    print(
        f"正在启动 {manager.model_name}（首次特化可能需要几分钟）...",
        file=sys.stderr,
        flush=True,
    )
    started = manager.start()
    ready = manager.ready()
    if ready is None:
        if started:
            try:
                manager.stop()
            except CLIError:
                pass
        raise CLIError("服务启动后仍未就绪")
    return ready, started


def _print_banner(
    ready: dict[str, Any], model: ModelInfo, logger: Logger
) -> None:
    cache = ready.get("cache") or {}
    print(
        f"{model.name} | ctx {ready.get('max_context_length')} | "
        f"cache {cache.get('used_tokens')}/{cache.get('max_tokens')}",
        flush=True,
    )
    print("输入 /bye 退出，/help 查看命令。", flush=True)


def _read_prompt(prompt: str = "You>>> ") -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None
    except KeyboardInterrupt:
        print()
        return None


def _interactive(model: ModelInfo, args: argparse.Namespace, logger: Logger) -> int:
    _warn_model_status(model, logger)
    manager = ServerManager(
        base_url(), logger,
        model_path=model.path, model_name=model.name,
        startup_timeout=float(os.environ.get("COREAI_STARTUP_TIMEOUT", "900")),
        clear_cache=args.clear_cache,
        thinking=args.thinking,
    )
    ready, started = _ensure_server(manager, logger=logger)
    _print_banner(ready, model, logger)
    history: list[dict[str, str]] = []
    system = args.system
    session_id = str(uuid.uuid4())
    logger.debug(f"session_id={session_id}")
    while True:
        text = _read_prompt()
        if text is None:
            break
        text = text.strip()
        if not text:
            continue
        if text in ("/exit", "/quit", "/bye"):
            break
        if text == "/clear":
            history.clear()
            logger.info("已清空对话历史（未重置服务端缓存）")
            continue
        if text == "/stats":
            stats = get_stats(base_url(), logger)
            if stats is None:
                logger.warning("无法读取 /v1/stats")
            else:
                print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
            continue
        if text == "/model":
            print(f"{model.name} | ctx {model.ctx} | {model.path}", flush=True)
            continue
        if text == "/help":
            print(
                "/bye    退出\n"
                "/clear  清空客户端历史\n"
                "/stats  显示服务端统计\n"
                "/system <text> 设置系统提示\n"
                "/model  显示当前模型",
                flush=True,
            )
            continue
        if text.startswith("/system "):
            system = text[len("/system "):].strip() or None
            logger.info("已更新系统提示（仅影响后续请求）")
            continue

        try:
            content, reasoning, finish, messages, usage, saw_done = _chat_once_with_retry(
                base_url=base_url(),
                model=ready.get("model") or model.name,
                system=system,
                history=history,
                user_text=text,
                history_turns=6,
                stream=True,
                max_tokens=args.max_tokens,
                temperature=0.7,
                top_p=None,
                reasoning_effort="none",
                logger=logger,
                show_reasoning=False,
                session_id=session_id,
            )
        except HTTPStatusError as exc:
            if exc.status == 429:
                logger.warning("服务队列已满（queue_full）；稍后重试，避免并发请求")
            else:
                logger.error(str(exc))
            print()
            continue
        except CLIError as exc:
            logger.error(str(exc))
            print()
            continue
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": content})
        _print_usage_and_warnings(
            ready=ready, usage=usage, finish=finish,
            max_tokens=args.max_tokens, logger=logger,
        )
        if not saw_done:
            logger.warning("本次流未正常结束；历史仍已加入，若不希望保留请 /clear")
    if started:
        print("模型服务保留在后台；coreai stop 停止。", file=sys.stderr, flush=True)
    return 0


def cmd_chat(args: argparse.Namespace, logger: Logger) -> int:
    return _interactive(resolve_model(args.model), args, logger)


def _run_target(args: argparse.Namespace) -> tuple[ModelInfo, str | None]:
    tokens = ([args.target] if args.target else []) + list(args.prompt)
    if not tokens:
        return default_model(), None
    first = tokens[0]
    try:
        model = resolve_model(first)
        prompt = " ".join(tokens[1:]).strip() or None
        return model, prompt
    except CLIError:
        if _looks_like_model(first):
            raise
        return default_model(), " ".join(tokens).strip() or None


def _one_shot(
    model: ModelInfo, prompt: str, args: argparse.Namespace, logger: Logger
) -> int:
    _warn_model_status(model, logger)
    manager = ServerManager(
        base_url(), logger,
        model_path=model.path, model_name=model.name,
        startup_timeout=float(os.environ.get("COREAI_STARTUP_TIMEOUT", "900")),
        clear_cache=args.clear_cache,
        thinking=args.thinking,
    )
    ready, started = _ensure_server(manager, logger=logger)
    content, reasoning, finish, messages, usage, saw_done = _chat_once_with_retry(
        base_url=base_url(),
        model=ready.get("model") or model.name,
        system=args.system,
        history=[],
        user_text=prompt,
        history_turns=1,
        stream=True,
        max_tokens=args.max_tokens,
        temperature=0.7,
        top_p=None,
        reasoning_effort="none",
        logger=logger,
        show_reasoning=False,
        session_id=str(uuid.uuid4()),
    )
    _print_usage_and_warnings(
        ready=ready, usage=usage, finish=finish,
        max_tokens=args.max_tokens, logger=logger,
    )
    if not saw_done:
        logger.warning("本次流未正常结束")
    if started:
        print("模型服务保留在后台；coreai stop 停止。", file=sys.stderr, flush=True)
    return 0


def cmd_run(args: argparse.Namespace, logger: Logger) -> int:
    model, prompt = _run_target(args)
    if prompt is None:
        if sys.stdin.isatty():
            return _interactive(model, args, logger)
        prompt = sys.stdin.read()
        if not prompt.strip():
            raise CLIError("prompt 为空")
    return _one_shot(model, prompt, args, logger)


def cmd_serve(args: argparse.Namespace, logger: Logger) -> int:
    model = resolve_model(args.model)
    _warn_model_status(model, logger)
    manager = ServerManager(
        base_url(), logger,
        model_path=model.path, model_name=model.name,
        startup_timeout=float(os.environ.get("COREAI_STARTUP_TIMEOUT", "900")),
        clear_cache=args.clear_cache,
        thinking=args.thinking,
    )
    ready = manager.ready()
    if ready is not None:
        if ready.get("model") != model.name:
            raise CLIError(
                f"服务正在运行 {ready.get('model')}，请求的是 {model.name}；"
                "先运行 `coreai stop`。"
            )
        print(f"{model.name} 已在运行。", flush=True)
        return 0
    if not manager.start():
        print(f"{model.name} 已在运行。", flush=True)
        return 0
    print(f"{model.name} 服务已启动；Ctrl+C 停止。", flush=True)
    try:
        assert manager.process is not None
        manager.process.wait()
        return 0
    except KeyboardInterrupt:
        manager.stop()
        return 0


def _pid_from_file() -> int | None:
    try:
        pid = int(DEFAULT_PID_FILE.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (OSError, ValueError):
        return None


def cmd_ps(args: argparse.Namespace, logger: Logger) -> int:
    ready = get_ready(base_url(), logger)
    if ready is None:
        print("No model is running.", flush=True)
        return 0
    cache = ready.get("cache") or {}
    pid = _pid_from_file()
    print(
        f"{'NAME':<26}{'STATUS':<10}{'CTX':>6}  {'CACHE':>11}  {'PID':>7}",
        flush=True,
    )
    print(
        f"{str(ready.get('model')):<26}{str(ready.get('status', 'ready')):<10}"
        f"{str(ready.get('max_context_length')):>6}  "
        f"{str(cache.get('used_tokens')) + '/' + str(cache.get('max_tokens')):>11}  "
        f"{(str(pid) if pid else '-'):>7}",
        flush=True,
    )
    return 0


def cmd_stop(args: argparse.Namespace, logger: Logger) -> int:
    models = discover_models()
    model = (
        resolve_model(args.model)
        if args.model
        else (default_model(models) if models else None)
    )
    if args.model and model is not None:
        ready = get_ready(base_url(), logger)
        if ready is not None and ready.get("model") not in (None, model.name):
            raise CLIError(
                f"服务正在运行 {ready.get('model')}，不是 {model.name}；"
                "直接运行 `coreai stop` 停止当前服务。"
            )
    manager = ServerManager(
        base_url(), logger,
        model_path=model.path if model else ROOT / "models",
        model_name=model.name if model else "",
    )
    had_pid = DEFAULT_PID_FILE.exists()
    manager.stop()
    print(
        "已停止模型服务。" if had_pid else "没有正在运行的 CLI 服务。",
        flush=True,
    )
    return 0


def cmd_list(args: argparse.Namespace, logger: Logger) -> int:
    models = discover_models(logger)
    if not models:
        logger.error(f"没有找到可用的模型 bundle（扫描 {ROOT.parent}/*/models）")
        return 1
    current = default_model(models)
    print(f"{'NAME':<32}{'CTX':>6}  {'SIZE':>9}  STATUS", flush=True)
    for model in models:
        marker = " *" if model.path == current.path else "  "
        print(
            f"{model.name + marker:<32}{model.ctx:>6}  "
            f"{model.size_bytes / (1024**3):>7.2f}G  {model.status}",
            flush=True,
        )
    print("  * = 默认模型", flush=True)
    return 0


def cmd_show(args: argparse.Namespace, logger: Logger) -> int:
    model = resolve_model(args.model, kind="any")
    print(f"name:    {model.name}", flush=True)
    print(f"kind:    {model.kind}", flush=True)
    print(f"bundle:  {model.bundle}", flush=True)
    print(f"context: {model.ctx}", flush=True)
    print(f"size:    {model.size_bytes / (1024**3):.2f} GiB", flush=True)
    print(f"status:  {model.status}", flush=True)
    print(f"source:  {model.source or 'unknown'}", flush=True)
    print(f"path:    {model.path}", flush=True)
    return 0


def cmd_build(args: argparse.Namespace, logger: Logger) -> int:
    try:
        from coreai_build import run_build
    except Exception as exc:
        logger.error(f"无法加载构建模块 coreai_build.py: {exc}")
        return 1
    return run_build(
        args.target,
        ctx=args.ctx,
        dry_run=args.dry_run,
        thinking=args.thinking,
        log_file=getattr(args, "log_file", None),
    )


def _ui_parent() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "-v", "--verbose", action="store_const", const="info", dest="log_level"
    )
    parser.add_argument(
        "--debug", action="store_const", const="debug", dest="log_level"
    )
    parser.add_argument(
        "-q", "--quiet", action="store_const", const="error", dest="log_level"
    )
    parser.set_defaults(log_level="warning")
    parser.add_argument("--log-file", default=None, help="把日志追加到文件")
    return parser


def _add_chat_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--system", default=None, help="system prompt")
    parser.add_argument(
        "--max-tokens", type=int, default=96, help="生成上限，默认 96"
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="启动时清除 Core AI 特化缓存（修复 nilError）",
    )
    parser.add_argument(
        "--thinking",
        action="store_true",
        help="启用聊天模型的 thinking（Qwen3-0.6B chat；embedding 不支持）",
    )


def build_parser() -> argparse.ArgumentParser:
    ui = _ui_parent()
    parser = argparse.ArgumentParser(
        prog="coreai",
        description="Ollama-style CLI for the local Core AI llm-server.",
    )
    parser.add_argument("--version", action="version", version="coreai 0.2")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", parents=[ui], help="聊天或执行一次 prompt")
    p_run.add_argument(
        "target", nargs="?", help="模型名；省略时把第一个参数当 prompt"
    )
    p_run.add_argument("prompt", nargs="*", help=argparse.SUPPRESS)
    _add_chat_options(p_run)
    p_run.set_defaults(func=cmd_run)

    p_chat = sub.add_parser("chat", parents=[ui], help="交互式多轮聊天")
    p_chat.add_argument("model", nargs="?", help="模型名，默认 qwen3-0.6b")
    _add_chat_options(p_chat)
    p_chat.set_defaults(func=cmd_chat)

    p_build = sub.add_parser(
        "build", parents=[ui], help="构建本地 Core AI 模型（含实时 debug/资源面板）"
    )
    p_build.add_argument(
        "target",
        help="构建目标，例如 qwen3-embedding-0.6b",
    )
    p_build.add_argument(
        "--ctx",
        type=int,
        default=1024,
        help="静态上下文/序列长度，默认 1024",
    )
    p_build.add_argument(
        "--thinking",
        action="store_true",
        help="仅聊天模型；Qwen3-Embedding 不支持 thinking",
    )
    p_build.add_argument(
        "--dry-run", action="store_true", help="只显示构建计划，不下载/加载"
    )
    p_build.set_defaults(func=cmd_build)

    p_serve = sub.add_parser("serve", parents=[ui], help="前台启动模型服务")
    p_serve.add_argument("model", nargs="?", help="模型名")
    p_serve.add_argument(
        "--clear-cache", action="store_true", help="清除特化缓存后启动"
    )
    p_serve.add_argument(
        "--thinking", action="store_true", help="启用聊天模型的 thinking"
    )
    p_serve.set_defaults(func=cmd_serve)

    p_ps = sub.add_parser("ps", parents=[ui], help="查看正在运行的模型")
    p_ps.set_defaults(func=cmd_ps)

    p_list = sub.add_parser("list", parents=[ui], help="列出本地模型")
    p_list.set_defaults(func=cmd_list)

    p_show = sub.add_parser("show", parents=[ui], help="显示模型详情")
    p_show.add_argument("model", nargs="?")
    p_show.set_defaults(func=cmd_show)

    p_stop = sub.add_parser("stop", parents=[ui], help="停止模型服务")
    p_stop.add_argument("model", nargs="?")
    p_stop.set_defaults(func=cmd_stop)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 0
    logger = Logger(
        getattr(args, "log_level", "warning"),
        getattr(args, "log_file", None),
    )
    try:
        return int(args.func(args, logger))
    except CLIError as exc:
        logger.error(str(exc))
        return 1
    except KeyboardInterrupt:
        logger.warning("已取消")
        return 130
    finally:
        logger.close()


if __name__ == "__main__":
    raise SystemExit(main())
