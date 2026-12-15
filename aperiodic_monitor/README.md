# `aperiodic-monitor`

A lightweight, `pip`-installable Python library and live browser monitor for **real-time, strictly causal EEG aperiodic slope ($\Delta\beta$) and sub-band gradient tracking**, compatible with any **BrainFlow** consumer headband (Muse 2 / Muse S, OpenBCI Cyton / Ganglion, Neurosity Crown).

> **Disclaimer:** Research and prototyping tool only — not a medical or clinical diagnostic device.

## Why This Exists

- **Sub-millisecond estimation (`< 1 ms / window`):** Uses a peak-excluded log–log Welch estimator (`1.5–45 Hz`, excluding the `7–16 Hz` alpha/spindle band) requiring only `numpy` and `scipy` — no heavy neural networks or slow iterative curve fitting on the live path.
- **Strictly causal waking baseline (`CausalBaselineTracker`):** Self-calibrates each user's waking baseline $\beta_0$ using a rolling artifact-gated lower quantile (`q = 0.15`) of clean past windows (zero future lookahead, immune to noisy recording starts).
- **Sub-band gradient ($\beta_{20–45} - \beta_{1.5–8}$):** Tracks high-vs-low spectral curvature alongside $\Delta\beta$ to help distinguish EMG-heavy wakefulness, slow-wave sleep, and REM-like desynchronization.
- **Zero-hardware simulation & replay:** Includes both a synthetic drowsiness simulator and a Sleep-EDF `.npz` replay backend alongside `BrainFlowSource`.

## Installation

```bash
# Core library + CLI + live HTML dashboard (NumPy + SciPy only)
pip install -e ./aperiodic_monitor

# With BrainFlow consumer headband support (Muse, OpenBCI, Crown)
pip install -e "./aperiodic_monitor[brainflow]"
```

## Quick Start

### 1. Terminal synthetic drowsiness sweep (no hardware required)
```bash
aperiodic-monitor demo --windows 60 --print-every 10
```

### 2. Replay a real Sleep-EDF night causally
```bash
aperiodic-monitor replay --npz sprint_outputs/demo_night_eeg_d8820cb5.npz
```

### 3. Live real-time browser dashboard (`http://127.0.0.1:8787/`)
```bash
# Synthetic live stream
aperiodic-monitor serve --source synthetic --port 8787

# Real Sleep-EDF night replay
aperiodic-monitor serve --source replay --npz sprint_outputs/demo_night_eeg_d8820cb5.npz --step-sleep 0.25

# Live BrainFlow headband (e.g., Muse 2 or OpenBCI Cyton)
aperiodic-monitor serve --source brainflow --board muse_2 --mac-address XX:XX:XX:XX:XX:XX
```

### 4. Python API
```python
from aperiodic_monitor import BrainFlowSource, CausalBaselineTracker, FastAperiodicEstimator

tracker = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
with BrainFlowSource(board="synthetic", window_sec=4.0, step_sec=1.0, max_windows=30) as src:
    estimator = FastAperiodicEstimator(sfreq=src.sfreq, welch_sec=4.0)
    for chunk in src.stream():
        snap = tracker.update(estimator.estimate(chunk.data_uv, timestamp=chunk.timestamp))
        print(f"t={snap.timestamp:5.1f}s | beta={snap.beta:.2f} | Δbeta={snap.delta_beta_smooth:+.2f} | {snap.state_label}")
```
