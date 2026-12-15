"""Lightweight zero-extra-dependency live HTTP monitor for real-time causal Delta-beta streaming."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict
import http.server
import json
from pathlib import Path
import threading
from typing import Iterable

from .baseline import CausalBaselineTracker
from .estimator import FastAperiodicEstimator
from .stream import EEGChunk

STATIC_HTML = (Path(__file__).resolve().parent / "static" / "index.html").read_text(encoding="utf-8")


class LiveMonitorState:
    def __init__(self, source_label: str, history_len: int = 240) -> None:
        self.source_label = source_label
        self.lock = threading.Lock()
        self.windows_processed = 0
        self.latest: dict | None = None
        self.history: deque[dict] = deque(maxlen=history_len)

    def push(self, snap_dict: dict) -> None:
        with self.lock:
            self.windows_processed += 1
            self.latest = snap_dict
            self.history.append(snap_dict)

    def to_payload(self) -> dict:
        with self.lock:
            return {
                "source": self.source_label,
                "windows_processed": self.windows_processed,
                "latest": self.latest,
                "history": list(self.history),
            }


def serve_live_monitor(
    chunks: Iterable[EEGChunk],
    estimator: FastAperiodicEstimator,
    tracker: CausalBaselineTracker,
    source_label: str = "stream",
    host: str = "127.0.0.1",
    port: int = 8787,
) -> None:
    """Stream chunks on a background worker thread and serve live telemetry over HTTP."""
    state = LiveMonitorState(source_label=source_label)
    stop_event = threading.Event()

    def _worker() -> None:
        for ch in chunks:
            if stop_event.is_set():
                break
            est = estimator.estimate(ch.data_uv, timestamp=ch.timestamp)
            snap = tracker.update(est)
            row = asdict(snap)
            if ch.true_label is not None:
                row["true_label"] = ch.true_label
            state.push(row)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/state"):
                body = json.dumps(state.to_payload()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = STATIC_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = http.server.ThreadingHTTPServer((host, port), Handler)
    print(f"[aperiodic-monitor] Live dashboard serving at http://{host}:{port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.shutdown()
