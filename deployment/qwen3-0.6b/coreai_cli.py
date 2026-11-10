#!/usr/bin/env python3
"""Minimal Ollama-like CLI for the local Core AI llm-server.

This client talks directly to the OpenAI-compatible server on 127.0.0.1:8766.
It uses only the Python standard library.

Examples:
  ./coreai serve --log-level info
  ./coreai chat --log-level debug
  ./coreai run "用一句话介绍你自己"
  ./coreai chat --auto-start --log-level info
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
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
DEFAULT_BINARY = ROOT / "cache/swift-build/out/Products/Release/llm-server"
DEFAULT_MODEL_PATH = ROOT / "models/qwen3-0.6b-static-fp16-ctx256"
DEFAULT_BASE_URL = "http://127.0.0.1:8766"
DEFAULT_SERVER_LOG = ROOT / "logs/cli-server.log"
DEFAULT_PID_FILE = ROOT / "logs/cli-server.pid"

LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}
LEVEL_NAMES = {10: "DEBUG", 20: "INFO", 30: "WARNING", 40: "ERROR"}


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


def get_models(base_url: str, logger: Logger) -> dict[str, Any] | None:
    try:
        return _get_json(base_url, "/v1/models", logger, timeout=3.0)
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
            "--no-thinking",
            "--max-tokens", str(self.max_tokens),
            "--temperature", str(self.temperature),
            "--max-queue-depth", "1",
        ]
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
    auto_start: bool,
    logger: Logger,
) -> tuple[dict[str, Any], bool]:
    ready = manager.ready()
    if ready is not None:
        return ready, False
    if not auto_start:
        raise CLIError(
            "模型服务未运行。先运行 `./coreai serve`，"
            "或在 chat/run 上加 `--auto-start`。"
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


def _print_banner(ready: dict[str, Any], model_path: Path, logger: Logger) -> None:
    cache = ready.get("cache") or {}
    print("CoreAI CLI", flush=True)
    print(f"  model: {ready.get('model')}", flush=True)
    print(f"  bundle: {model_path}", flush=True)
    print(
        f"  context: {ready.get('max_context_length')} | "
        f"cache: {cache.get('used_tokens')}/{cache.get('max_tokens')} | "
        f"busy: {ready.get('busy')}",
        flush=True,
    )
    print("  输入 /help 查看命令，/exit 退出。", flush=True)


def _read_prompt(prompt: str = "You> ") -> str | None:
    try:
        return input(prompt)
    except EOFError:
        return None
    except KeyboardInterrupt:
        print()
        return None


def cmd_chat(args: argparse.Namespace, logger: Logger) -> int:
    model_path = Path(args.model_path).expanduser().resolve()
    manager = ServerManager(
        args.base_url, logger,
        model_path=model_path, model_name=args.model,
        startup_timeout=args.startup_timeout,
        server_verbose=args.server_verbose,
        clear_cache=args.clear_cache,
        max_tokens=args.server_max_tokens,
        temperature=args.server_temperature,
    )
    started = False
    try:
        ready, started = _ensure_server(manager, auto_start=args.auto_start, logger=logger)
        _print_banner(ready, model_path, logger)
        history: list[dict[str, str]] = []
        system = args.system
        session_id = args.session_id or str(uuid.uuid4())
        logger.debug(f"session_id={session_id}")
        while True:
            text = _read_prompt()
            if text is None:
                break
            text = text.strip()
            if not text:
                continue
            if text in ("/exit", "/quit"):
                break
            if text == "/clear":
                history.clear()
                logger.info("已清空对话历史（未重置服务端缓存）")
                continue
            if text == "/stats":
                stats = get_stats(args.base_url, logger)
                if stats is None:
                    logger.warning("无法读取 /v1/stats")
                else:
                    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
                continue
            if text == "/help":
                print(
                    "/clear  清空客户端历史\n"
                    "/stats  显示服务端统计\n"
                    "/system <text> 设置系统提示\n"
                    "/exit   退出",
                    flush=True,
                )
                continue
            if text.startswith("/system "):
                system = text[len("/system "):].strip() or None
                logger.info("已更新系统提示（仅影响后续请求）")
                continue

            try:
                content, reasoning, finish, messages, usage, saw_done = _chat_once_with_retry(
                    base_url=args.base_url,
                    model=ready.get("model") or args.model,
                    system=system,
                    history=history,
                    user_text=text,
                    history_turns=args.history_turns,
                    stream=not args.no_stream,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    reasoning_effort=args.reasoning_effort,
                    logger=logger,
                    show_reasoning=args.show_reasoning,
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
    finally:
        if started and not args.keep_server:
            try:
                manager.stop()
            except CLIError as exc:
                logger.error(str(exc))
    return 0


def cmd_run(args: argparse.Namespace, logger: Logger) -> int:
    model_path = Path(args.model_path).expanduser().resolve()
    manager = ServerManager(
        args.base_url, logger,
        model_path=model_path, model_name=args.model,
        startup_timeout=args.startup_timeout,
        server_verbose=args.server_verbose,
        clear_cache=args.clear_cache,
        max_tokens=args.server_max_tokens,
        temperature=args.server_temperature,
    )
    started = False
    try:
        ready, started = _ensure_server(manager, auto_start=args.auto_start, logger=logger)
        if args.prompt_file:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8")
        elif args.prompt is not None:
            prompt = args.prompt
        else:
            prompt = sys.stdin.read()
        if not prompt.strip():
            raise CLIError("prompt 为空")
        session_id = args.session_id or str(uuid.uuid4())
        content, reasoning, finish, messages, usage, saw_done = _chat_once_with_retry(
            base_url=args.base_url,
            model=ready.get("model") or args.model,
            system=args.system,
            history=[],
            user_text=prompt,
            history_turns=1,
            stream=not args.no_stream,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            reasoning_effort=args.reasoning_effort,
            logger=logger,
            show_reasoning=args.show_reasoning,
            session_id=session_id,
        )
        _print_usage_and_warnings(
            ready=ready, usage=usage, finish=finish,
            max_tokens=args.max_tokens, logger=logger,
        )
        if not saw_done:
            logger.warning("本次流未正常结束")
        return 0
    finally:
        if started and not args.keep_server:
            try:
                manager.stop()
            except CLIError as exc:
                logger.error(str(exc))


def cmd_serve(args: argparse.Namespace, logger: Logger) -> int:
    model_path = Path(args.model_path).expanduser().resolve()
    manager = ServerManager(
        args.base_url, logger,
        model_path=model_path, model_name=args.model,
        startup_timeout=args.startup_timeout,
        server_verbose=args.server_verbose,
        clear_cache=args.clear_cache,
        max_tokens=args.server_max_tokens,
        temperature=args.server_temperature,
    )
    started = manager.start()
    if not started:
        logger.info("已有服务在运行；serve 不启动第二份模型")
        return 0
    logger.info(f"服务日志: {manager.server_log}")
    print("Ctrl+C 停止服务", flush=True)
    try:
        assert manager.process is not None
        manager.process.wait()
        return 0
    except KeyboardInterrupt:
        logger.info("收到 Ctrl+C")
        manager.stop()
        return 0


def cmd_status(args: argparse.Namespace, logger: Logger) -> int:
    ready = get_ready(args.base_url, logger)
    if ready is None:
        logger.error(f"服务未就绪: {args.base_url}")
        return 1
    logger.info(
        f"status={ready.get('status')} model={ready.get('model')} "
        f"ctx={ready.get('max_context_length')} busy={ready.get('busy')} "
        f"cache={ready.get('cache', {}).get('used_tokens')}/"
        f"{ready.get('cache', {}).get('max_tokens')}"
    )
    models = get_models(args.base_url, logger)
    if models:
        print(json.dumps(models, ensure_ascii=False, indent=2), flush=True)
    stats = get_stats(args.base_url, logger)
    if stats:
        print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


def cmd_stop(args: argparse.Namespace, logger: Logger) -> int:
    manager = ServerManager(
        args.base_url, logger,
        model_path=Path(args.model_path).expanduser().resolve(),
        model_name=args.model,
    )
    try:
        manager.stop()
    except CLIError as exc:
        logger.error(str(exc))
        return 1
    return 0


def cmd_list(args: argparse.Namespace, logger: Logger) -> int:
    models_dir = ROOT / "models"
    rows: list[tuple[str, int, int]] = []
    for metadata in sorted(models_dir.glob("*/metadata.json")):
        try:
            data = json.loads(metadata.read_text(encoding="utf-8"))
            name = data.get("name") or metadata.parent.name
            ctx = int((data.get("language") or {}).get("max_context_length") or 0)
            size = sum(p.stat().st_size for p in metadata.parent.rglob("*") if p.is_file())
            rows.append((name, ctx, size))
        except Exception as exc:
            logger.warning(f"跳过 {metadata}: {exc}")
    if not rows:
        logger.warning(f"没有找到本地模型: {models_dir}")
        return 1
    print(f"{'NAME':<58} {'CTX':>6} {'SIZE':>12}", flush=True)
    for name, ctx, size in rows:
        print(f"{name:<58} {ctx:>6} {size / (1024**3):>9.2f} GiB", flush=True)
    return 0


def _add_common_server_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="模型服务地址，默认 127.0.0.1:8766")
    parser.add_argument("--model", default="qwen3-0.6b", help="服务模型名/请求 model 字段")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="启动服务时使用的模型 bundle")
    parser.add_argument("--startup-timeout", type=float, default=900.0, help="等待 /ready 的秒数，默认 900")
    parser.add_argument("--server-max-tokens", type=int, default=96, help="启动服务时的默认 max-tokens")
    parser.add_argument("--server-temperature", type=float, default=0.7, help="启动服务时的默认 temperature")
    parser.add_argument("--clear-cache", action="store_true", help="启动服务前清除该模型 Core AI 特化缓存（强制重新特化）")
    parser.add_argument("--server-verbose", action="store_true", help="给 llm-server 加 --verbose（日志含 token IDs）")
    parser.add_argument("--log-level", choices=["debug", "info", "warning", "error"], default="info")
    parser.add_argument("--log-file", default=None, help="额外把日志追加到文件")


def _add_chat_args(parser: argparse.ArgumentParser, *, one_shot: bool) -> None:
    _add_common_server_args(parser)
    parser.add_argument("--system", default=None, help="system prompt")
    if one_shot:
        parser.add_argument("prompt", nargs="?", help="一次性 prompt；省略时读 stdin")
        parser.add_argument("--prompt-file", default=None, help="从文件读取 prompt")
    else:
        parser.add_argument("--history-turns", type=int, default=6, help="最多携带的历史轮数，默认 6")
    parser.add_argument("--max-tokens", type=int, default=96, help="本次生成上限，默认 96")
    parser.add_argument("--temperature", type=float, default=0.7, help="采样温度，默认 0.7")
    parser.add_argument("--top-p", type=float, default=None, help="top_p")
    parser.add_argument(
        "--reasoning-effort", choices=["none", "low", "medium", "high"], default="none",
        help="thinking 控制，默认 none",
    )
    parser.add_argument("--show-reasoning", action="store_true", help="把 reasoning_content 打到 stderr")
    parser.add_argument("--no-stream", action="store_true", help="非流式完整回复")
    parser.add_argument("--auto-start", action="store_true", help="服务未运行时自动启动")
    parser.add_argument("--keep-server", action="store_true", help="退出后保留自动启动的服务")
    parser.add_argument("--session-id", default=None, help="X-Session-ID，仅用于统计/前缀复用标签")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coreai",
        description="Ollama-like CLI for the local Core AI llm-server (stdlib only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_chat = sub.add_parser("chat", help="交互式多轮聊天")
    _add_chat_args(p_chat, one_shot=False)
    p_chat.set_defaults(func=cmd_chat)

    p_run = sub.add_parser("run", help="一次性 prompt")
    _add_chat_args(p_run, one_shot=True)
    p_run.set_defaults(func=cmd_run)

    p_serve = sub.add_parser("serve", help="前台启动 llm-server（Ctrl+C 停止）")
    _add_common_server_args(p_serve)
    p_serve.set_defaults(func=cmd_serve)

    p_status = sub.add_parser("status", help="查看服务状态和统计")
    _add_common_server_args(p_status)
    p_status.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="停止本 CLI 启动的 llm-server")
    _add_common_server_args(p_stop)
    p_stop.set_defaults(func=cmd_stop)

    p_list = sub.add_parser("list", help="列出本地模型 bundle")
    _add_common_server_args(p_list)
    p_list.set_defaults(func=cmd_list)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logger = Logger(args.log_level, args.log_file)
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
