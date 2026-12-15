"""Interactive zero-extra-dependency HTTP workbench for real-time causal Delta-beta monitoring."""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import asdict
import http.server
import io
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Iterable

import numpy as np
from scipy.signal import welch
from scipy.stats import spearmanr

from .baseline import CausalBaselineTracker
from .estimator import FastAperiodicEstimator
from .stream import EEGChunk, SleepEDFReplaySource, SyntheticDriftSource

STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"

SANDBOX_PRESETS: dict[str, dict[str, Any]] = {
    "wake_alpha": {
        "auto_sweep": False,
        "target_beta": 1.10,
        "alpha_amp": 22.0,
        "alpha_freq": 10.0,
        "tissue_cutoff_hz": 0.0,
        "emg_amp": 3.0,
        "emg_burst": False,
    },
    "drowsy_n1": {
        "auto_sweep": False,
        "target_beta": 1.55,
        "alpha_amp": 6.0,
        "alpha_freq": 9.5,
        "tissue_cutoff_hz": 18.0,
        "emg_amp": 1.5,
        "emg_burst": False,
    },
    "spindle_n2": {
        "auto_sweep": False,
        "target_beta": 2.15,
        "alpha_amp": 24.0,
        "alpha_freq": 13.0,
        "tissue_cutoff_hz": 0.0,
        "emg_amp": 0.5,
        "emg_burst": False,
    },
    "deep_n3": {
        "auto_sweep": False,
        "target_beta": 2.65,
        "alpha_amp": 1.5,
        "alpha_freq": 10.0,
        "tissue_cutoff_hz": 0.0,
        "emg_amp": 0.2,
        "emg_burst": False,
    },
    "rem_like": {
        "auto_sweep": False,
        "target_beta": 1.70,
        "alpha_amp": 2.0,
        "alpha_freq": 10.0,
        "tissue_cutoff_hz": 15.0,
        "emg_amp": 0.5,
        "emg_burst": False,
    },
    "jaw_clench": {
        "auto_sweep": False,
        "target_beta": 1.15,
        "alpha_amp": 6.0,
        "alpha_freq": 10.0,
        "tissue_cutoff_hz": 0.0,
        "emg_amp": 32.0,
        "emg_burst": True,
    },
    "auto_cycle": {
        "auto_sweep": True,
        "alpha_amp": 12.0,
        "alpha_freq": 10.0,
        "tissue_cutoff_hz": 0.0,
        "emg_amp": 1.0,
        "emg_burst": False,
    },
}


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert non-finite floats (NaN/Inf) to None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


class LiveMonitorState:
    """Simple thread-safe state holder (kept backwards-compatible for direct BrainFlow streaming)."""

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
            return _sanitize_json(
                {
                    "backend": "python",
                    "mode": "stream",
                    "available_modes": ["stream"],
                    "source": self.source_label,
                    "windows_processed": self.windows_processed,
                    "latest": self.latest,
                    "history": list(self.history),
                }
            )


class InteractiveWorkbench:
    """
    Thread-safe controller for the interactive Aperiodic Monitor workbench.

    Supports live switching between:
      - 'replay': Real Sleep-EDF whole-night replay with instant causal scrubbing,
                  stage jumps, playback speed, and live Spearman rho tracking.
      - 'sandbox': Real-time synthetic EEG neurophysics simulator with live sliders
                   (1/f beta, alpha/spindle burst, tissue low-pass knee, EMG/spike).
      - 'brainflow': Optional live BrainFlow headset stream when attached.
    """

    def __init__(
        self,
        replay_source: SleepEDFReplaySource | None = None,
        initial_mode: str = "sandbox",
        wake_quantile: float = 0.15,
        ewma_alpha: float = 0.30,
        warmup_windows: int = 5,
        step_sleep_sec: float = 0.25,
    ) -> None:
        self.lock = threading.Lock()
        self.replay_source = replay_source
        self.available_modes = (["replay"] if replay_source is not None else []) + ["sandbox"]
        self.mode = initial_mode if initial_mode in self.available_modes else self.available_modes[0]

        self.playing = True
        self.speed = 4.0  # epochs/windows per second (controls tick pace)
        self.base_tick_sec = max(0.04, float(step_sleep_sec))

        # Shared algorithm config
        self.exclude_peaks = True
        self.wake_quantile = float(wake_quantile)
        self.ewma_alpha = float(ewma_alpha)
        self.warmup_windows = int(warmup_windows)

        # Sandbox live physics state
        self.auto_sweep = True
        self.target_beta = 1.15
        self.alpha_amp = 12.0
        self.alpha_freq = 10.0
        self.tissue_cutoff_hz = 0.0
        self.emg_amp = 1.0
        self.emg_burst = False
        self._pending_spike = False
        self._sandbox_step = 0
        self._rng = np.random.RandomState(42)
        self._sandbox_est = FastAperiodicEstimator(sfreq=200.0, welch_sec=2.0)

        # Replay precomputed Welch cache for instant (<15 ms) causal scrubbing & parameter retuning
        self._replay_est: FastAperiodicEstimator | None = None
        self._replay_freqs: np.ndarray | None = None
        self._replay_psds: np.ndarray | None = None
        self._replay_ptps: np.ndarray | None = None
        self._replay_idx = 0

        if self.replay_source is not None:
            self._precompute_replay_cache()

        # Active tracker & buffers
        self.tracker = CausalBaselineTracker(
            wake_quantile=self.wake_quantile,
            warmup_windows=self.warmup_windows,
            ewma_alpha=self.ewma_alpha,
        )
        self.windows_processed = 0
        self.latest: dict | None = None
        self.spectrum: dict | None = None
        self.waveform: list[float] = []
        self.waveform_sec: float = 2.5
        self.latency_ms: float = 0.0
        self.history: list[dict] = []

        # Prime through first full sleep cycle (~3.5 h) so sleep waves & Spearman rho are immediately visible
        if self.mode == "replay" and self.replay_source is not None:
            self._causal_scrub_locked(min(420, len(self.replay_source) - 1))
        else:
            for _ in range(8):
                self._step_sandbox_locked()

    def _precompute_replay_cache(self) -> None:
        assert self.replay_source is not None
        src = self.replay_source
        self._replay_est = FastAperiodicEstimator(sfreq=src.sfreq, welch_sec=min(4.0, src.epoch_sec))
        n = len(src.X_uv)
        nperseg = min(int(round(self._replay_est.welch_sec * src.sfreq)), src.X_uv.shape[-1])
        nperseg = max(32, nperseg)
        psds = []
        ptps = np.empty(n, dtype=np.float64)
        freqs_ref = None
        for i in range(n):
            arr = np.asarray(src.X_uv[i], dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            arr = arr - np.mean(arr, axis=-1, keepdims=True)
            ptps[i] = float(np.median(np.ptp(arr, axis=-1)))
            f, p_ch = welch(arr, fs=src.sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
            if freqs_ref is None:
                freqs_ref = f
            psds.append(np.median(p_ch, axis=0))
        self._replay_freqs = freqs_ref
        self._replay_psds = np.asarray(psds, dtype=np.float64)
        self._replay_ptps = ptps

    def _make_tracker(self) -> CausalBaselineTracker:
        return CausalBaselineTracker(
            wake_quantile=self.wake_quantile,
            warmup_windows=self.warmup_windows,
            ewma_alpha=self.ewma_alpha,
        )

    def _make_history_row(self, snap_dict: dict, true_label: str | None, true_stage_id: int | None) -> dict:
        return {
            "timestamp": snap_dict["timestamp"],
            "beta": snap_dict["beta"],
            "beta_baseline": snap_dict["beta_baseline"],
            "delta_beta": snap_dict["delta_beta"],
            "delta_beta_smooth": snap_dict["delta_beta_smooth"],
            "subband_gradient": snap_dict["subband_gradient"],
            "r2": snap_dict["r2"],
            "emg_ratio": snap_dict["emg_ratio"],
            "artifact_flag": snap_dict["artifact_flag"],
            "state_label": snap_dict["state_label"],
            "true_label": true_label,
            "true_stage_id": true_stage_id,
        }

    def _replay_waveform_snippet(self, idx: int) -> tuple[list[float], float]:
        assert self.replay_source is not None
        arr = np.asarray(self.replay_source.X_uv[idx], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        seg = arr[0, -int(round(2.5 * self.replay_source.sfreq)) :]
        seg = seg - np.mean(seg)
        stride = max(1, int(np.ceil(len(seg) / 220)))
        return [round(float(v), 2) for v in seg[::stride]], round(len(seg) / self.replay_source.sfreq, 3)

    def _eval_replay_epoch_locked(self, idx: int, include_details: bool = True) -> None:
        assert self.replay_source is not None
        assert self._replay_est is not None
        assert self._replay_freqs is not None and self._replay_psds is not None and self._replay_ptps is not None

        t0 = time.perf_counter()
        ts = idx * self.replay_source.epoch_sec
        est, details = self._replay_est._fit_from_psd(
            self._replay_freqs,
            self._replay_psds[idx],
            ptp=float(self._replay_ptps[idx]),
            timestamp=ts,
            exclude_peaks=self.exclude_peaks,
        )
        snap = self.tracker.update(est)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        st_id = int(self.replay_source.y[idx]) if self.replay_source.y is not None else None
        st_lbl = (
            SleepEDFReplaySource.STAGE_NAMES[st_id]
            if (st_id is not None and 0 <= st_id < len(SleepEDFReplaySource.STAGE_NAMES))
            else None
        )
        row = asdict(snap)
        row["true_label"] = st_lbl
        row["true_stage_id"] = st_id

        self.windows_processed += 1
        self.latest = row
        self.history.append(self._make_history_row(row, st_lbl, st_id))
        self._replay_idx = idx
        if include_details:
            self.spectrum = details
            self.waveform, self.waveform_sec = self._replay_waveform_snippet(idx)
            self.latency_ms = round(elapsed_ms, 3)

    def _causal_scrub_locked(self, target_idx: int) -> None:
        """Strictly causal scrub: replays 0..target_idx cleanly in ~10 ms."""
        assert self.replay_source is not None
        n = len(self.replay_source)
        target = int(np.clip(target_idx, 0, n - 1))
        self.tracker = self._make_tracker()
        self.history = []
        self.windows_processed = 0
        for i in range(target + 1):
            self._eval_replay_epoch_locked(i, include_details=(i == target))

    def _step_replay_locked(self) -> None:
        assert self.replay_source is not None
        nxt = self._replay_idx + 1
        if nxt >= len(self.replay_source):
            self._causal_scrub_locked(0)
        else:
            self._eval_replay_epoch_locked(nxt, include_details=True)

    def _step_sandbox_locked(self) -> None:
        idx = self._sandbox_step
        self._sandbox_step += 1

        if self.auto_sweep:
            # Smooth cyclic Wake -> N1 -> N2 -> N3 -> REM -> Wake profile (~80 windows/cycle)
            phase = (idx % 80) / 80.0
            anchors = np.array([1.05, 1.12, 1.55, 2.15, 2.65, 2.25, 1.70, 1.10])
            beta = float(np.interp(phase * (len(anchors) - 1), np.arange(len(anchors)), anchors))
            self.target_beta = round(beta, 2)
            alpha_a = self.alpha_amp if beta < 1.40 else min(self.alpha_amp, 2.5)
            cutoff = 16.0 if (1.55 <= beta <= 1.85 and phase > 0.65) else self.tissue_cutoff_hz
        else:
            beta = float(self.target_beta)
            alpha_a = float(self.alpha_amp)
            cutoff = float(self.tissue_cutoff_hz)

        spike_uv = 850.0 if (self._pending_spike or self.emg_burst) else 0.0
        self._pending_spike = False
        win = SyntheticDriftSource._synth_window(
            beta=beta,
            sfreq=200.0,
            n_channels=2,
            n_samples=1200,  # 6.0 s @ 200 Hz -> 5 overlapping 2s Welch segments for crisp live PSD
            rng=self._rng,
            alpha_amp=alpha_a,
            alpha_freq=self.alpha_freq,
            tissue_cutoff_hz=cutoff,
            emg_amp=self.emg_amp,
            spike_uv=spike_uv,
        )
        est, details = self._sandbox_est.estimate_with_details(
            win,
            timestamp=idx * 4.0,
            exclude_peaks=self.exclude_peaks,
        )
        snap = self.tracker.update(est)
        row = asdict(snap)
        row["true_label"] = None
        row["true_stage_id"] = None
        row["sim_true_beta"] = round(beta, 3)

        self.windows_processed += 1
        self.latest = row
        self.spectrum = details
        self.waveform = details.pop("waveform", [])
        self.waveform_sec = details.pop("waveform_sec", 2.5)
        self.latency_ms = details.pop("latency_ms", 0.0)
        self.history.append(self._make_history_row(row, None, None))
        if len(self.history) > 240:
            self.history = self.history[-240:]

    def tick(self) -> float:
        """Advance one step if playing; returns recommended sleep interval in seconds."""
        with self.lock:
            if not self.playing:
                return 0.12
            if self.mode == "replay" and self.replay_source is not None:
                # At higher speeds, batch multiple epochs per tick cleanly while keeping UI crisp
                n_steps = 1 if self.speed <= 6.0 else int(min(12, round(self.speed / 4.0)))
                for s in range(n_steps):
                    nxt = self._replay_idx + 1
                    if nxt >= len(self.replay_source):
                        self._causal_scrub_locked(0)
                        break
                    self._eval_replay_epoch_locked(nxt, include_details=(s == n_steps - 1))
                return max(0.05, n_steps / max(0.5, self.speed))
            self._step_sandbox_locked()
            return max(0.08, 1.0 / max(0.5, min(self.speed, 10.0)))

    def _find_stage_epoch_locked(self, stage_name: str) -> int | None:
        if self.replay_source is None or self.replay_source.y is None:
            return None
        names = SleepEDFReplaySource.STAGE_NAMES
        if stage_name not in names:
            return None
        sid = names.index(stage_name)
        y = self.replay_source.y
        # Prefer first sustained bout (3 consecutive epochs) so users see a clean exemplar
        run = 0
        for i, val in enumerate(y):
            if int(val) == sid:
                run += 1
                if run >= 3:
                    return i
            else:
                run = 0
        matches = np.where(y == sid)[0]
        return int(matches[0]) if len(matches) else None

    def apply_control(self, cmd: dict[str, Any]) -> dict:
        with self.lock:
            recompute_replay = False

            if "mode" in cmd and cmd["mode"] in self.available_modes and cmd["mode"] != self.mode:
                self.mode = cmd["mode"]
                self.tracker = self._make_tracker()
                self.history = []
                self.windows_processed = 0
                if self.mode == "replay" and self.replay_source is not None:
                    self._causal_scrub_locked(min(15, len(self.replay_source) - 1))
                else:
                    self._sandbox_step = 0
                    for _ in range(8):
                        self._step_sandbox_locked()

            if "playing" in cmd:
                self.playing = bool(cmd["playing"])
            if "speed" in cmd:
                self.speed = float(np.clip(float(cmd["speed"]), 0.5, 60.0))

            if "exclude_peaks" in cmd:
                val = bool(cmd["exclude_peaks"])
                if val != self.exclude_peaks:
                    self.exclude_peaks = val
                    recompute_replay = True
            if "wake_quantile" in cmd:
                val = float(np.clip(float(cmd["wake_quantile"]), 0.05, 0.45))
                if abs(val - self.wake_quantile) > 1e-6:
                    self.wake_quantile = val
                    self.tracker.wake_quantile = val
                    recompute_replay = True
            if "ewma_alpha" in cmd:
                val = float(np.clip(float(cmd["ewma_alpha"]), 0.05, 1.0))
                if abs(val - self.ewma_alpha) > 1e-6:
                    self.ewma_alpha = val
                    self.tracker.ewma_alpha = val
                    recompute_replay = True

            # Sandbox presets & sliders
            preset_key = cmd.get("preset")
            if isinstance(preset_key, str) and preset_key in SANDBOX_PRESETS:
                for k, v in SANDBOX_PRESETS[preset_key].items():
                    setattr(self, k, v)
                if preset_key == "jaw_clench":
                    self._pending_spike = True

            for key, lo, hi in (
                ("target_beta", 0.4, 3.2),
                ("alpha_amp", 0.0, 45.0),
                ("alpha_freq", 7.5, 15.5),
                ("tissue_cutoff_hz", 0.0, 40.0),
                ("emg_amp", 0.0, 40.0),
            ):
                if key in cmd:
                    setattr(self, key, float(np.clip(float(cmd[key]), lo, hi)))
                    if key == "target_beta":
                        self.auto_sweep = False

            if "auto_sweep" in cmd:
                self.auto_sweep = bool(cmd["auto_sweep"])
            if "emg_burst" in cmd:
                self.emg_burst = bool(cmd["emg_burst"])
            if cmd.get("inject_spike"):
                self._pending_spike = True

            if cmd.get("reset_baseline"):
                if self.mode == "replay" and self.replay_source is not None:
                    self._causal_scrub_locked(0)
                else:
                    self.tracker = self._make_tracker()
                    self.history = []
                    self.windows_processed = 0
                    self._sandbox_step = 0
                    self._step_sandbox_locked()
            elif self.mode == "replay" and self.replay_source is not None:
                if "jump_stage" in cmd:
                    idx = self._find_stage_epoch_locked(str(cmd["jump_stage"]))
                    if idx is not None:
                        self._causal_scrub_locked(idx)
                elif "seek_epoch" in cmd:
                    self._causal_scrub_locked(int(cmd["seek_epoch"]))
                elif recompute_replay:
                    self._causal_scrub_locked(self._replay_idx)
                elif cmd.get("step_once"):
                    self._step_replay_locked()
            else:
                if cmd.get("step_once") or (not self.playing and any(k in cmd for k in ("preset", "target_beta", "alpha_amp", "alpha_freq", "tissue_cutoff_hz", "emg_amp", "exclude_peaks", "inject_spike"))):
                    self._step_sandbox_locked()

        return self.to_payload()

    def _compute_live_spearman_locked(self) -> tuple[float | None, int]:
        if self.mode != "replay":
            return None, 0
        ys, dbs = [], []
        for h in self.history:
            sid = h.get("true_stage_id")
            db = h.get("delta_beta_smooth")
            if sid is not None and 0 <= sid <= 3 and db is not None and math.isfinite(db):
                ys.append(sid)
                dbs.append(db)
        if len(ys) < 15 or len(set(ys)) < 2:
            return None, len(ys)
        rho, _ = spearmanr(ys, dbs)
        return (round(float(rho), 4) if math.isfinite(rho) else None), len(ys)

    def to_payload(self) -> dict:
        with self.lock:
            rho, rho_n = self._compute_live_spearman_locked()
            if self.mode == "replay" and self.replay_source is not None:
                src_label = f"Sleep-EDF Replay — Subject {self.replay_source.subject_id} ({len(self.replay_source)} × 30s epochs)"
            else:
                src_label = "Interactive Neurophysics Sandbox (200 Hz live synthesis)"
            return _sanitize_json(
                {
                    "backend": "python",
                    "mode": self.mode,
                    "available_modes": self.available_modes,
                    "source": src_label,
                    "playing": self.playing,
                    "speed": self.speed,
                    "windows_processed": self.windows_processed,
                    "replay_index": self._replay_idx if self.replay_source is not None else 0,
                    "replay_total": len(self.replay_source) if self.replay_source is not None else 0,
                    "replay_subject_id": self.replay_source.subject_id if self.replay_source is not None else None,
                    "live_spearman_rho": rho,
                    "live_spearman_n": rho_n,
                    "latency_ms": self.latency_ms,
                    "config": {
                        "exclude_peaks": self.exclude_peaks,
                        "wake_quantile": self.wake_quantile,
                        "ewma_alpha": self.ewma_alpha,
                        "auto_sweep": self.auto_sweep,
                        "target_beta": self.target_beta,
                        "alpha_amp": self.alpha_amp,
                        "alpha_freq": self.alpha_freq,
                        "tissue_cutoff_hz": self.tissue_cutoff_hz,
                        "emg_amp": self.emg_amp,
                        "emg_burst": self.emg_burst,
                    },
                    "latest": self.latest,
                    "spectrum": self.spectrum,
                    "waveform": self.waveform,
                    "waveform_sec": self.waveform_sec,
                    "history": list(self.history),
                }
            )

    def export_csv(self) -> str:
        with self.lock:
            rows = list(self.history)
        buf = io.StringIO()
        fields = [
            "timestamp",
            "beta",
            "beta_baseline",
            "delta_beta",
            "delta_beta_smooth",
            "subband_gradient",
            "r2",
            "emg_ratio",
            "artifact_flag",
            "state_label",
            "true_label",
            "true_stage_id",
        ]
        writer = csv.DictWriter(buf, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})
        return buf.getvalue()


def _load_static_html() -> bytes:
    return STATIC_HTML_PATH.read_text(encoding="utf-8").encode("utf-8")


def serve_interactive_workbench(
    workbench: InteractiveWorkbench,
    host: str = "127.0.0.1",
    port: int = 8787,
) -> None:
    """Run the interactive HTTP workbench server (supports live sliders, replay scrubbing, CSV export)."""
    stop_event = threading.Event()

    def _worker() -> None:
        while not stop_event.is_set():
            sleep_s = workbench.tick()
            stop_event.wait(sleep_s)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/state"):
                self._send_json(workbench.to_payload())
            elif self.path.startswith("/api/export.csv"):
                csv_bytes = workbench.export_csv().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="aperiodic_monitor_session.csv"')
                self.send_header("Content-Length", str(len(csv_bytes)))
                self.end_headers()
                self.wfile.write(csv_bytes)
            else:
                body = _load_static_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            if self.path.startswith("/api/control"):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    cmd = json.loads(raw.decode("utf-8"))
                    if not isinstance(cmd, dict):
                        raise ValueError("Expected JSON object")
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return
                payload = workbench.apply_control(cmd)
                self._send_json(payload)
            else:
                self._send_json({"error": "Not found"}, status=404)

    server = http.server.ThreadingHTTPServer((host, port), Handler)
    print(f"[aperiodic-monitor] Interactive workbench serving at http://{host}:{port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.shutdown()


def serve_live_monitor(
    chunks: Iterable[EEGChunk],
    estimator: FastAperiodicEstimator,
    tracker: CausalBaselineTracker,
    source_label: str = "stream",
    host: str = "127.0.0.1",
    port: int = 8787,
) -> None:
    """Stream arbitrary EEGChunk iterables (e.g., BrainFlow hardware) to the live dashboard."""
    state = LiveMonitorState(source_label=source_label)
    extra: dict[str, Any] = {"spectrum": None, "waveform": [], "waveform_sec": 2.5, "latency_ms": 0.0}
    stop_event = threading.Event()

    def _worker() -> None:
        for ch in chunks:
            if stop_event.is_set():
                break
            est, details = estimator.estimate_with_details(ch.data_uv, timestamp=ch.timestamp)
            snap = tracker.update(est)
            row = asdict(snap)
            if ch.true_label is not None:
                row["true_label"] = ch.true_label
            if ch.true_stage_id is not None:
                row["true_stage_id"] = ch.true_stage_id
            with state.lock:
                extra["waveform"] = details.pop("waveform", [])
                extra["waveform_sec"] = details.pop("waveform_sec", 2.5)
                extra["latency_ms"] = details.pop("latency_ms", 0.0)
                extra["spectrum"] = details
            state.push(row)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/api/state"):
                payload = state.to_payload()
                with state.lock:
                    payload.update(_sanitize_json(extra))
                body = json.dumps(payload, allow_nan=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                body = _load_static_html()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

    server = http.server.ThreadingHTTPServer((host, port), Handler)
    print(f"[aperiodic-monitor] Live stream dashboard serving at http://{host}:{port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        server.shutdown()
