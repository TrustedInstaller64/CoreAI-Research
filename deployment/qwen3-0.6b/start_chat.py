#!/usr/bin/env python3
"""Start the local trial; Ctrl+C releases both servers and model memory."""
import argparse
import http.client
import json
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND = ROOT / "cache/swift-build/out/Products/Release/llm-server"
MODEL = ROOT / "models/qwen3-0.6b-static-fp16-ctx256"


def terminate(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--max-tokens", type=int, default=96)
    args = parser.parse_args()
    if not BACKEND.is_file():
        raise SystemExit("Core AI 运行器尚未构建。")
    for port in (8765, 8766):
        with socket.socket() as check:
            try:
                check.bind(("127.0.0.1", port))
            except OSError:
                raise SystemExit(f"端口 {port} 已使用；若聊天已启动，请直接打开 http://127.0.0.1:8765")
    children = []
    logs = []
    signal.signal(signal.SIGTERM, terminate)
    try:
        log = (ROOT / "logs/server.log").open("a", buffering=1)
        logs.append(log)
        backend = subprocess.Popen([
            str(BACKEND), "--model", str(args.model.resolve()), "--variant", "static-shape",
            "--port", "8766", "--server-model-name", "qwen3-0.6b",
            "--no-thinking", "--max-tokens", str(args.max_tokens), "--temperature", "0.7",
            "--max-queue-depth", "1", "--verbose",
        ], stdout=log, stderr=subprocess.STDOUT)
        children.append(backend)
        (ROOT / "logs/server.pid").write_text(str(backend.pid))
        print(f"正在加载 Qwen3-0.6B（PID {backend.pid}），首次特化可能较慢。", flush=True)
        print(f"日志：{ROOT / 'logs/server.log'}", flush=True)
        started = time.monotonic()
        while True:
            if backend.poll() is not None:
                raise RuntimeError(f"模型服务退出，退出码 {backend.returncode}；请查看 server.log。")
            conn = http.client.HTTPConnection("127.0.0.1", 8766, timeout=2)
            try:
                conn.request("GET", "/ready")
                response = conn.getresponse()
                if response.status == 200 and json.loads(response.read()).get("status") == "ready":
                    break
            except (OSError, http.client.HTTPException, ValueError):
                pass
            finally:
                conn.close()
            if time.monotonic() - started > 900:
                raise RuntimeError("模型加载超过 15 分钟，已停止本次启动；请查看 server.log。")
            time.sleep(1)
        web_log = (ROOT / "logs/web.log").open("a", buffering=1)
        logs.append(web_log)
        web = subprocess.Popen([sys.executable, str(ROOT / "web/server.py")], stdout=web_log, stderr=subprocess.STDOUT)
        children.append(web)
        (ROOT / "logs/web.pid").write_text(str(web.pid))
        for _ in range(50):
            if web.poll() is not None:
                raise RuntimeError(f"聊天页服务退出，退出码 {web.returncode}；请查看 web.log。")
            conn = http.client.HTTPConnection("127.0.0.1", 8765, timeout=1)
            try:
                conn.request("GET", "/")
                response = conn.getresponse()
                if response.status == 200:
                    response.read()
                    break
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            time.sleep(0.1)
        else:
            raise RuntimeError("聊天页未能就绪；请查看 web.log。")
        print("本地聊天：http://127.0.0.1:8765", flush=True)
        print("在本窗口按 Ctrl+C，停止服务并释放模型内存。关闭网页不会停止模型。", flush=True)
        if not args.no_browser:
            subprocess.run(["/usr/bin/open", "http://127.0.0.1:8765"], check=False)
        while all(child.poll() is None for child in children):
            time.sleep(1)
        failed = "模型" if backend.poll() is not None else "聊天页"
        code = backend.returncode if backend.poll() is not None else web.returncode
        raise RuntimeError(f"{failed}服务意外退出（{code}），已停止另一个服务；请查看 logs 目录。")
    except KeyboardInterrupt:
        print("正在停止本地聊天…", flush=True)
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1
    finally:
        for child in reversed(children):
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        for log in logs:
            log.close()
        for name in ("server.pid", "web.pid"):
            (ROOT / "logs" / name).unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
