#!/usr/bin/env python3
"""Throwaway, loopback-only chat page for the local Apple CoreAI server."""

import http.client
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 8765
UPSTREAM_HOST, UPSTREAM_PORT = "127.0.0.1", 8766
MAX_BODY = 256 * 1024
STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
GET_ROUTES = {"/health", "/ready", "/v1/models"}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def error(self, status, message):
        self.reply(status, json.dumps({"error": {"message": message}}, ensure_ascii=False).encode())

    def local_request(self):
        hosts = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origins = {f"http://{host}" for host in hosts}
        if self.headers.get("Host") not in hosts:
            self.error(403, "仅接受本机地址。")
            return False
        origin = self.headers.get("Origin")
        if origin and origin not in origins:
            self.error(403, "仅接受本机聊天页的请求。")
            return False
        return True

    def proxy(self, method, path, body=None):
        # A fixed HTTPConnection ignores proxy environment variables and cannot redirect.
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=300 if body else 5)
        try:
            headers = {"Content-Type": "application/json"} if body else {}
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            data = response.read(2 * 1024 * 1024 + 1)
            if len(data) > 2 * 1024 * 1024:
                self.error(502, "模型服务返回内容过大。")
            else:
                self.reply(response.status, data)
        except (TimeoutError, socket.timeout):
            self.error(504, "模型服务响应超时，请稍后重试。")
        except (OSError, http.client.HTTPException):
            self.error(502, "无法连接本机 CoreAI 模型服务（127.0.0.1:8766），请检查服务是否已启动。")
        finally:
            conn.close()

    def do_GET(self):
        if not self.local_request():
            return
        if self.path in STATIC:
            filename, content_type = STATIC[self.path]
            self.reply(200, (ROOT / filename).read_bytes(), content_type)
        elif self.path in GET_ROUTES:
            self.proxy("GET", self.path)
        else:
            self.error(404, "没有这个地址。")

    def do_POST(self):
        if not self.local_request():
            return
        if self.path != "/v1/chat/completions":
            self.error(404, "没有这个地址。")
            return
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            self.error(415, "请发送 JSON。")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                self.error(413, "请求内容过大或为空。")
                return
            payload = json.loads(self.rfile.read(length))
            messages = payload.get("messages")
            if not isinstance(messages, list) or not 1 <= len(messages) <= 32:
                raise ValueError("消息数量无效")
            for message in messages:
                if not isinstance(message, dict) or message.get("role") not in {"user", "assistant"}:
                    raise ValueError("消息角色无效")
                if not isinstance(message.get("content"), str) or not 0 < len(message["content"]) <= 8192:
                    raise ValueError("消息内容无效")
            request = {
                "model": "qwen3-0.6b",
                "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
                "stream": False,
                "max_tokens": 96,
                "reasoning_effort": "none",
            }
        except (ValueError, TypeError, AttributeError):
            self.error(400, "消息格式无效。")
            return
        self.proxy("POST", self.path, json.dumps(request, ensure_ascii=False).encode())

    def log_message(self, format, *args):
        # Never print the prompt or model response.
        print(f"{self.log_date_time_string()} {format % args}", flush=True)


if __name__ == "__main__":
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    print(f"CoreAI 聊天页：http://{HOST}:{PORT}", flush=True)
    print(f"模型服务：http://{UPSTREAM_HOST}:{UPSTREAM_PORT}；Ctrl+C 退出。", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
