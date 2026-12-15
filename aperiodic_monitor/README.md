# `aperiodic-monitor`

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser-10b981?style=flat)](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)

A lightweight, `pip`-installable Python library and interactive browser workbench for **real-time, strictly causal EEG aperiodic slope ($\Delta\beta$) and sub-band gradient tracking**, compatible with any **BrainFlow** consumer headband (Muse 2 / Muse S, OpenBCI Cyton / Ganglion, Neurosity Crown).

> **Try it now with zero installation:** [**https://moebe1.github.io/cascaded-tissue-filter-eeg-/**](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)  
> **Estimator parity with `specparam`:** On the `972`-epoch held-out Sleep-EDF night (`Subject 25`), `FastAperiodicEstimator` (`< 0.3 ms/epoch`) tracks offline `specparam` with **Pearson $r = 0.9833$**, **Spearman $\rho = 0.9885$**, mean bias `+0.0355`, and **MAE `0.0912`**.  
> **Hardware & cold-start status:** `BrainFlowSource` wraps BrainFlow's standard `BoardShim` API and has been validated on BrainFlow's `synthetic` board and real Sleep-EDF replay data (`972` epochs); live Bluetooth/serial sessions with physical Muse, OpenBCI, or Crown headsets have not yet been bench-tested. `CausalBaselineTracker` assumes recording begins in (or includes) alert wakefulness: starting an unsupervised stream when a user is already drowsy/sedated anchors $\beta_0$ to a steepened state until waking windows occur.  
> **Disclaimer:** Research and prototyping tool only — not a medical or clinical diagnostic device.

## Interactive Demo Capabilities

- **Zero-install browser demo (`docs/index.html`):** Open directly in any browser (or enable GitHub Pages on `/docs`) with **no backend or installation required** — embeds a pure-JavaScript radix-2 Welch DSP engine + a real 972-epoch Sleep-EDF night (`Subject 25`, 8.1 hours).
- **Real Sleep-EDF Whole-Night Replay:** Live playback (`1×` to `60×`), click-to-scrub causal timeline, stage jump buttons (`W`, `N1`, `N2`, `N3`, `REM`), ground-truth AASM hypnogram overlay, and live running NREM Spearman $\rho$ (`+0.795`).
- **Interactive Neurophysics Sandbox:** Real-time sliders for aperiodic slope $\beta$, `7–16 Hz` alpha/spindle burst amplitude, tissue low-pass knee $f_c$, high-frequency EMG noise, and `850 µV` spike artifact injection — alongside a live **7–16 Hz peak-exclusion toggle** so anyone can watch naive log–log OLS tilt under oscillatory peaks.
- **Custom CSV EEG Upload:** Drop any local single- or multi-column CSV EEG recording directly into the browser (runs 100% client-side) to inspect its live waveform, log–log PSD, and causal $\Delta\beta$ trajectory, and export an annotated CSV.
- **Sub-millisecond core (`< 0.5 ms / window`) & EMG-protected gating:** Pure `numpy` + `scipy` core with strictly causal rolling waking-quantile calibration (`q = 0.15`, zero future lookahead) and automatic artifact gating (`R² < 0.45`, `ptp > 500 µV`, or high-frequency EMG ratio `30–45 Hz / 1.5–45 Hz > 0.35`) so brief spikes and jaw clenches cannot ratchet the waking baseline downward.

## Installation

```bash
# Core library + CLI + interactive HTML workbench (NumPy + SciPy only)
pip install -e ./aperiodic_monitor

# With BrainFlow consumer headband support (Muse, OpenBCI, Crown)
pip install -e "./aperiodic_monitor[brainflow]"
```

## Quick Start

### 1. Launch the interactive browser workbench (`http://127.0.0.1:8787/`)
```bash
# Interactive mode (auto-loads Sleep-EDF Subject 25 replay if present + Neurophysics Sandbox + CSV upload)
aperiodic-monitor serve --port 8787

# Explicit Sleep-EDF replay night
aperiodic-monitor serve --source replay --npz sprint_outputs/demo_night_eeg_d8820cb5.npz --port 8787

# Live BrainFlow headband (e.g., Muse 2 or OpenBCI Cyton)
aperiodic-monitor serve --source brainflow --board muse_2 --mac-address XX:XX:XX:XX:XX:XX
```

### 2. Export a shareable zero-install standalone HTML demo (GitHub Pages ready)
```bash
aperiodic-monitor export-demo --npz sprint_outputs/demo_night_eeg_d8820cb5.npz --out docs/index.html
```

### 3. Terminal replay & synthetic sweep
```bash
# Causal replay benchmark on real 972-epoch Sleep-EDF night (~0.27 ms/epoch)
aperiodic-monitor replay --npz sprint_outputs/demo_night_eeg_d8820cb5.npz

# Zero-hardware synthetic drowsiness sweep
aperiodic-monitor demo --windows 60 --print-every 10
```

### 4. Python API
```python
from aperiodic_monitor import BrainFlowSource, CausalBaselineTracker, FastAperiodicEstimator

tracker = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
with BrainFlowSource(board="synthetic", window_sec=4.0, step_sec=1.0, max_windows=30) as src:
    estimator = FastAperiodicEstimator(sfreq=src.sfreq, welch_sec=min(4.0, src.window_sec))
    for chunk in src.stream():
        snap = tracker.update(estimator.estimate(chunk.data_uv, timestamp=chunk.timestamp))
        print(f"t={snap.timestamp:5.1f}s | beta={snap.beta:.2f} | Δbeta={snap.delta_beta_smooth:+.2f} | {snap.state_label}")
```
