#!/usr/bin/env python3
"""One bounded local request, with client timing and server-process CPU/RSS."""
import http.client
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent


def get_json(path):
    conn = http.client.HTTPConnection("127.0.0.1", 8766, timeout=5)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path}: HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def main():
    process = psutil.Process(int((ROOT / "logs/server.pid").read_text()))
    before = get_json("/v1/stats")
    request = {"model": "qwen3-0.6b", "messages": [{"role": "user", "content": "请用中文解释递归，给一个简单例子，控制在100字以内。"}], "max_tokens": 64, "temperature": 0, "reasoning_effort": "none", "stream": True}
    stop = threading.Event()
    samples, chunks = [], []
    cpu0 = process.cpu_times()
    start = time.perf_counter()
    utc_start = datetime.now(timezone.utc).isoformat()
    process.cpu_percent()

    def sample():
        while not stop.is_set():
            samples.append({"seconds": time.perf_counter() - start, "cpu_percent_one_core_100": process.cpu_percent(), "rss_bytes": process.memory_info().rss})
            stop.wait(0.2)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    conn = http.client.HTTPConnection("127.0.0.1", 8766, timeout=180)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(request).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {response.read().decode()}")
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            data = raw[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            chunks.append({"seconds": time.perf_counter() - start, "event": event})
    finally:
        elapsed = time.perf_counter() - start
        stop.set()
        monitor.join()
        conn.close()
    cpu1 = process.cpu_times()
    after = get_json("/v1/stats")
    content_events = [(chunk["seconds"], choice.get("delta", {}).get("content", "")) for chunk in chunks for choice in chunk["event"].get("choices", []) if choice.get("delta", {}).get("content")]
    result = {
        "started_utc": utc_start, "server_pid": process.pid, "request": request,
        "wall_seconds": elapsed,
        "first_visible_content_seconds": content_events[0][0] if content_events else None,
        "server_cpu_seconds": (cpu1.user + cpu1.system) - (cpu0.user + cpu0.system),
        "server_cpu_percent_mean_one_core_100": 100 * ((cpu1.user + cpu1.system) - (cpu0.user + cpu0.system)) / elapsed,
        "server_peak_sampled_rss_bytes": max(sample["rss_bytes"] for sample in samples),
        "response": "".join(text for _, text in content_events),
        "stats_before": before, "stats_after": after, "samples": samples, "chunks": chunks,
        "notes": ["CPU is the server process only; 100 percent is one core.", "RSS sampled at 200 ms, not total unified-memory footprint.", "First visible content includes HTTP and rendering-independent streaming buffering; it is not kernel first-token latency.", "SSE chunks are not assumed one token each. See Instruments token events for steady decode timing."]
    }
    (ROOT / "evidence/request-measurement.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in {"samples", "chunks", "stats_before", "stats_after"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
