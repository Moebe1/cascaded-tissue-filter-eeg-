# `aperiodic-monitor`

[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Try_in_Browser-10b981?style=flat)](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)

A lightweight, `pip`-installable Python library and interactive browser workbench for **real-time, strictly causal EEG aperiodic slope ($\Delta\beta$) and sub-band gradient tracking**, compatible with any **BrainFlow** consumer headband (Muse 2 / Muse S, OpenBCI Cyton / Ganglion, Neurosity Crown).

> **Try it now with zero installation:** [**https://moebe1.github.io/cascaded-tissue-filter-eeg-/**](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)  
> **Estimator parity with `specparam`:** On the `972`-epoch held-out Sleep-EDF night (`Subject 25`), `FastAperiodicEstimator` (`< 0.3 ms/epoch`) tracks offline `specparam` with **Pearson $r = 0.9816$**, **Spearman $\rho = 0.9871$**, mean bias `+0.0407`, and **MAE `0.0916`** at the `v0.2.0` default `welch_sec=2.0` (`r = 0.9833`, $\rho = 0.9885$, MAE `0.0912` at `welch_sec=4.0`).  
> **Hardware & cold-start status:** `BrainFlowSource` wraps BrainFlow's standard `BoardShim` API and has been validated on BrainFlow's `synthetic` board, real Sleep-EDF replay data (`972` epochs), and 10.3 hours of continuous waking driving EEG (`Cao et al., 2019`); live Bluetooth/serial sessions with physical Muse, OpenBCI, or Crown headsets have not yet been bench-tested. `CausalBaselineTracker` assumes recording begins in (or includes) alert wakefulness: starting an unsupervised stream when a user is already drowsy/sedated anchors $\beta_0$ to a steepened state until waking windows occur.  
> **Disclaimer:** Research and prototyping tool only — not a medical or clinical diagnostic device.

## Interactive Demo Capabilities

- **Zero-install browser demo (`docs/index.html`):** Open directly in any browser (or enable GitHub Pages on `/docs`) with **no backend or installation required** — embeds a pure-JavaScript radix-2 Welch DSP engine + a real 972-epoch Sleep-EDF night (`Subject 25`, 8.1 hours).
- **Real Sleep-EDF Whole-Night Replay:** Live playback (`1×` to `60×`), click-to-scrub causal timeline, stage jump buttons (`W`, `N1`, `N2`, `N3`, `REM`), ground-truth AASM hypnogram overlay, and live running NREM Spearman $\rho$ (`+0.795`).
- **Interactive Signal Lab:** Real-time sliders for aperiodic slope $\beta$, `7–16 Hz` alpha/spindle burst amplitude, generic low-pass filter cutoff $f_c$, high-frequency EMG noise, and `850 µV` spike artifact injection — alongside a live **7–16 Hz peak-exclusion toggle** so anyone can watch naive log–log OLS tilt under oscillatory peaks.
- **Custom CSV EEG Upload:** Drop any local single- or multi-column CSV EEG recording directly into the browser (runs 100% client-side) to inspect its live waveform, log–log PSD, and causal $\Delta\beta$ trajectory, and export an annotated CSV.
- **Sub-millisecond core (`< 0.5 ms / window`) & EMG-protected gating:** Pure `numpy` + `scipy` core (`welch_sec=2.0` default for overlapping sub-segment averaging on 4s live windows) with strictly causal expanding waking-quantile calibration (`q = 0.15`, `max_history=None`, optional `lock_baseline_after`, zero future lookahead) and automatic artifact gating (`R² < 0.45`, `ptp > 500 µV`, or high-frequency EMG ratio `30–45 Hz / 1.5–45 Hz > 0.35`) so brief spikes and jaw clenches cannot ratchet the waking baseline downward.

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

# Overnight sleep / sedation (default expanding quantile, sleep state zones)
tracker = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)

# Or sustained waking vigilance (lock baseline after 3-min alert calibration, waking zones):
# tracker = CausalBaselineTracker(wake_quantile=0.15, lock_baseline_after=180, operating_mode="vigilance")

with BrainFlowSource(board="synthetic", window_sec=4.0, step_sec=1.0, max_windows=30) as src:
    estimator = FastAperiodicEstimator(sfreq=src.sfreq, welch_sec=2.0)
    for chunk in src.stream():
        snap = tracker.update(estimator.estimate(chunk.data_uv, timestamp=chunk.timestamp))
        print(f"t={snap.timestamp:5.1f}s | beta={snap.beta:.2f} | Δbeta={snap.delta_beta_smooth:+.2f} | {snap.state_label}")
```

## Waking Vigilance Stress Test (Sleep vs. Monotonous Driving)

While `Delta-beta` is a strong, large-effect marker across whole-night sleep (`N3 - W` mean `+1.405` across `69/69` Sleep-EDF subjects; causal NREM Spearman $\rho = +0.795$ on `Subject 25`), waking drowsiness produces a much smaller broadband $1/f$ shift (`+0.05` to `+0.20`). We benchmarked `aperiodic-monitor` on two public CC-BY 4.0 sustained-attention driving datasets ([`benchmarks/sadt_vigilance_benchmark.json`](benchmarks/sadt_vigilance_benchmark.json)):

- **Balanced Alert vs. Drowsy (`Cui et al., 2021`, `doi:10.6084/m9.figshare.14273687.v3`, $N=11$, `2,022` 3s epochs @ `128 Hz`, `welch_sec=1.5`):** Peak-excluded $\beta$ steepened in **10/11 subjects** (`All 30 ch`: `1.156 → 1.358`, $\Delta\beta = +0.202 \pm 0.215$, exact Wilcoxon $p = 0.0068$), lifting pooled cross-subject AUC from `0.687` (raw $\beta$) to **`0.702`** (subject-anchored $\Delta\beta$), matching classic oscillatory $\log_{10}((\theta+\alpha)/\beta)$ (`0.694`).
- **Continuous 60-Min Causal Streaming (`Cao et al., 2019`, `doi:10.6084/m9.figshare.7666055.v3`, pre-specified first $N=10$ unique subjects `s01–s14`, `10.30` hrs, `3,127` lane-departure trials, `0.28–0.94 ms/window`):**
  - On **Parieto-Occipital (`Pz/O1/Oz/O2`)**, causal $\Delta\beta$ tracked 90s behavioral local reaction time in **10/10 subjects** ($\rho = +0.202 \pm 0.136$, exact Wilcoxon $p = 0.0020$; Q1/Q4 AUC `0.646`, pooled AUC lifted `0.558 → 0.629`), and **Midline (`Fz/Cz/Pz`)** reached $p = 0.0371$ (`7/10` positive).
  - **Honest scope limit:** On continuous waking driving, **frontal-only (`Fp1/Fp2/Fz`) was null across the 10-subject cohort** ($p = 0.625$), and **classic oscillatory $\log_{10}((\theta+\alpha)/\beta)$ outperformed peak-excluded $1/f$ across every montage** (`Parieto-Occip` AUC `0.764` vs. `0.646`; `All 30 ch` $\rho = +0.264$ vs. $+0.089$, paired Wilcoxon $p = 0.0371$) because waking microsleeps are dominated by `8–12 Hz` alpha and `4–8 Hz` theta bursts excluded by the `7–16 Hz` mask.
  - **What this fixed in `v0.2.0`:** Running 60-minute drives uncovered three issues fixed in `v0.2.0`: (1) `welch_sec` now defaults to `2.0 s` (3 overlapping segments on 4s live windows instead of a single unaveraged periodogram that inflated false `R² < 0.45` rejects), (2) `max_history` now defaults to `None` (no 20-minute rolling eviction of the initial waking baseline) with optional `lock_baseline_after` for prolonged waking tasks, and (3) `operating_mode="vigilance"` provides waking-scaled heuristic thresholds separate from overnight sleep (`operating_mode="sleep"`).
