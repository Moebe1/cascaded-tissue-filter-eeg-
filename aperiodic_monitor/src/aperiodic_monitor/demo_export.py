"""Export a self-contained, zero-install interactive HTML demo (GitHub Pages ready)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
from scipy.signal import welch

from .server import STATIC_HTML_PATH
from .stream import SleepEDFReplaySource

INJECTION_MARKER = "/* __DEMO_DATA_INJECTION__ */"


def build_embedded_replay_payload(
    npz_path: str | Path,
    sfreq: float = 100.0,
    epoch_sec: float = 30.0,
    welch_sec: float = 2.0,
    wave_len: int = 100,
) -> dict:
    """
    Compress a real Sleep-EDF .npz night into a compact JSON-embeddable payload
    (~450 KB total) containing 0.5 Hz Welch log-PSDs, ground-truth AASM labels,
    peak-to-peak amplitudes, and 2.5 s EEG waveform excerpts for every epoch.
    """
    src = SleepEDFReplaySource(npz_path, sfreq=sfreq, epoch_sec=epoch_sec)
    n = len(src.X_uv)
    nperseg = min(int(round(welch_sec * sfreq)), src.X_uv.shape[-1])
    nperseg = max(32, nperseg)

    freqs_vis = None
    vis_mask = None
    psd_list = []
    ptps = []
    waves = np.empty((n, wave_len), dtype=np.int16)
    snip_n = min(src.X_uv.shape[-1], int(round(2.5 * sfreq)))

    for i in range(n):
        arr = np.asarray(src.X_uv[i], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        arr = arr - np.mean(arr, axis=-1, keepdims=True)
        ptps.append(round(float(np.median(np.ptp(arr, axis=-1))), 2))

        f, p_ch = welch(arr, fs=sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        psd = np.median(p_ch, axis=0)
        if vis_mask is None:
            vis_mask = (f >= 1.0) & (f <= min(45.5, sfreq * 0.49))
            freqs_vis = [round(float(v), 3) for v in f[vis_mask]]
        log_p = np.log10(np.maximum(psd[vis_mask], 1e-20))
        q_p = np.clip(np.round(log_p * 1000.0), -32000, 32000).astype(np.int16)
        psd_list.append(q_p)

        # Downsample last 2.5s of Ch0 into wave_len points, quantized to 0.1 uV
        seg = arr[0, -snip_n:]
        idx_lin = np.linspace(0, len(seg) - 1, wave_len)
        w_interp = np.interp(idx_lin, np.arange(len(seg)), seg)
        waves[i] = np.clip(np.round(w_interp * 10.0), -32000, 32000).astype(np.int16)

    psd_mat = np.stack(psd_list, axis=0)  # (n, n_freqs) int16
    psd_b64 = base64.b64encode(psd_mat.tobytes()).decode("ascii")
    wave_b64 = base64.b64encode(waves.tobytes()).decode("ascii")

    return {
        "subject_id": int(src.subject_id),
        "epoch_sec": float(epoch_sec),
        "n_epochs": int(n),
        "freqs": freqs_vis,
        "ptps": ptps,
        "y": [int(v) for v in src.y] if src.y is not None else None,
        "psd_b64": psd_b64,
        "wave_len": int(wave_len),
        "wave_b64": wave_b64,
    }


def export_standalone_demo(
    out_html: str | Path,
    npz_path: str | Path | None = None,
    sfreq: float = 100.0,
    epoch_sec: float = 30.0,
) -> Path:
    """
    Write a single self-contained HTML file that runs the full interactive
    Aperiodic Monitor workbench directly in any modern browser with zero backend.
    """
    template = STATIC_HTML_PATH.read_text(encoding="utf-8")
    if INJECTION_MARKER not in template:
        raise RuntimeError(f"Expected marker {INJECTION_MARKER!r} not found in {STATIC_HTML_PATH}")

    if npz_path is not None:
        payload = build_embedded_replay_payload(npz_path, sfreq=sfreq, epoch_sec=epoch_sec)
        inject_js = "window.__APERIODIC_DEMO_DATA__ = " + json.dumps(payload, separators=(",", ":")) + ";"
    else:
        inject_js = "window.__APERIODIC_DEMO_DATA__ = {};"

    html = template.replace(INJECTION_MARKER, inject_js, 1)
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return out_path
