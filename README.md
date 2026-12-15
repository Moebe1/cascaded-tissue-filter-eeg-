# EEG Aperiodic Spectral Audit & Real-Time Causal Monitor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18646631.svg)](https://doi.org/10.5281/zenodo.18646631)
[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Launch_Workbench-10b981?style=flat)](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat)](LICENSE)

**Dr. Syed Mohsin Parwez** · Independent Researcher · ORCID: [0009-0004-6318-0309](https://orcid.org/0009-0004-6318-0309)

> **Try the Live Browser Workbench (Zero Installation):** [**https://moebe1.github.io/cascaded-tissue-filter-eeg-/**](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)  
> Replay an 8.1-hour human sleep night (`972` real Sleep-EDF epochs, causal NREM Spearman $\rho = +0.795$), experiment with live $1/f^\beta$ & `7–16 Hz` peak-exclusion sliders, or analyze your own CSV EEG recording locally in the browser.

---

## Overview

Scalp EEG power spectra exhibit a broadband aperiodic component $P(f) \propto f^{-\beta}$ shaped by cortical synaptic excitation–inhibition dynamics (Gao et al., 2017; Lendner et al., 2020), neuronal membrane RC low-pass filtering ($\tau_m \approx 10\text{–}30\text{ ms}$; McCormick et al., 1985), and cranial spatial volume conduction (Nunez & Srinivasan, 2006).

This repository brings together three reproducible deliverables:

1. **6-Run Empirical Spectral & ML Decoding Audit ([`paper_audit/MANUSCRIPT_NOTE.md`](paper_audit/MANUSCRIPT_NOTE.md)):** Evaluates `105,132` unique EEG epochs (`BNCI2014001` motor imagery $N=9$ and full `Sleep-EDF Cassette` $N=78$, ages `25–101`) across three decoder families (`frozen CBraMod`, `EEGNet`, single-epoch `SleepCNN`), with independent subject-level inference and 15-test Holm–Bonferroni multiple-testing control.
2. **Real-Time Causal EEG Monitor (`pip`-installable, [`aperiodic_monitor/`](aperiodic_monitor/README.md)):** A lightweight `numpy` + `scipy` Python library and interactive HTML workbench (`< 0.5 ms/window`, BrainFlow-compatible) tracking causal waking-baseline-referenced $\Delta\beta$ and high-minus-low sub-band slope curvature with zero future lookahead.
3. **Zero-Install Web Demo ([`docs/index.html`](docs/index.html) → [Live Site](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)):** A standalone browser port with an embedded radix-2 Welch DSP engine so anyone can explore real Sleep-EDF replay, live physics sliders, and local CSV analysis without installing Python.

---

## Key Empirical Findings (105,132 Epochs)

### 1. Spectral Signatures Across Sleep, Aging, and Cohorts (`0` Failed Fits)

![Biophysical Signatures Across 105,132 Epochs](paper_audit/figures/fig1_biophysical_signatures.png)

- **Within-Subject Sleep Steepening (`Sleep-EDF`, $N=78$, `99,948` epochs):** `0` failed `specparam` fits; broadband $\beta$ steepened from Wake to N3 in **`69/69` subjects** who reached Stage N3 (mean $\Delta\beta_{\text{N3}-\text{W}} = +1.405 \pm 0.315$, $t(68) = 37.03$, $p = 8.4 \times 10^{-47}$; descriptive pooled NREM rank correlation $\rho_\beta = +0.798$, causal $\rho_{\Delta\beta} = +0.757$).
- **Lifespan Flattening (`Ages 25–101`, $N=78$):** Static waking $\hat{\beta}_{\text{wake}}$ flattened significantly with chronological age (**$\rho = -0.4067$, $p = 2.20 \times 10^{-4}$**; Young `<65` mean `0.834` vs. Elderly `≥65` mean `0.520`).
- **Montage-, EMG-, and State-Dependent Sub-Band Gradient (No Universal Constant Band):** High-minus-low sub-band gradient varied sharply across cohorts and states—from **`-1.322`** (`Sleep-EDF` Wake, frontal EMG) and **`-0.933`** (`N3`) to **`+0.459`** (`REM`), **`+2.273`** (`BNCI2014001` 22-ch motor imagery), and **`+4.82 ± 0.76`** (prior resting `LEMON` IRASA, $N=195$)—demonstrating that no single fixed tissue-filter band generalizes across recording montages and arousal states.

### 2. Six-Run Downstream ML Audit (15-Test Holm–Bonferroni Controlled)

![Six-Run Cross-Subject ML Audit Forest Plot](paper_audit/figures/fig2_ml_audit_forest.png)

| Run | Intervention Family | Dataset ($N$) & Backbone | Key Comparison | $\Delta$ Score (Wins) | Paired $p_t$ | 15-Test $p_{\text{Holm}}$ | Outcome |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | Late FiLM / Whiten | `BNCI2014001` ($N=9$), Frozen `CBraMod` | `FiLM_Full` vs `Base` | `+0.0033` (`7/9`) | `0.4900` | `1.000` | Null (frozen FM near `0.25` chance) |
| **#2** | Late FiLM | `BNCI2014001` ($N=9$), `EEGNet` | `FiLM` vs `Base` (`0.570`) | **`-0.0708` (`0/9`)** | `0.0047` | `0.061` | Strong nominal harm (`0/9` subjects; `CBraMod_FT` halted after S01 canary) |
| **#3** | Subspace Erasure | `BNCI2014001` ($N=9$), `EEGNet` | `BioGRL` / `ApErase` | `-0.0049` / `-0.0106` | `0.6504` / `0.0381` | `1.000` / `0.381` | Null / n.s. after Holm (held-out $\beta$ $R^2 = -9.90$) |
| **#4** | Late FiLM (+Clock) | `Sleep-EDF` ($N=30$), `SleepCNN` / `CBraMod` | `FiLM_Rel` vs `Base` | `+0.0221` (`20/30`) | `0.0136` | `0.150` | Confounded by `night_progress` (`CBraMod` $p=0.5334$) |
| **#5** | Clock Ablation | `Sleep-EDF` ($N=78$), `SleepCNN` | `PureSpec` (no clock) vs `Base` | `-0.0091` (`30/78`) | `0.2550` (`p_W=0.038`) | `1.000` | No gain without clock (`RelFull` vs `PureSpec`: `+0.0193`, $p_W=0.0014$) |
| **#6** | Input Inverse Filter (0 params) | `Sleep-EDF` Young `<65` → Elderly `≥65` ($N=36$), `SleepCNN` (5 seeds) | `SubjEq_TestOnly` / `TrainTest` vs `Raw` | **`-0.0648`** / **`-0.0494`** (`0/5` seeds) | `3.9e-5` / `5.8e-8` ($N=36$) | **`0.0005`** / **`8.7e-7`** | **Harmful after Holm** (`TestOnly` ≈ `ShuffledCtrl`, $p=0.9206$) |

*Scope notes:* Across all 15 primary ML comparisons, **zero positive interventions** survive 15-test Holm–Bonferroni correction; only Run #6's static equalization arms remain significant (both harmful, paired $t$-tests across $N=36$ held-out elderly subjects, 5-seed averaged). Stripping single-epoch $1/f$ slope at inference (`EpochWhiten_Ctrl`, evaluated **test-only** on raw-trained `SleepCNN` weights, not retrained from scratch) dropped Macro-F1 from `0.5794 → 0.2393`, showing inference-time sensitivity of raw-trained sleep CNNs to broadband spectral tilt.

See [`paper_audit/MANUSCRIPT_NOTE.md`](paper_audit/MANUSCRIPT_NOTE.md) for the full write-up and [`sprint_outputs/README.md`](sprint_outputs/README.md) for the per-run postmortem and raw CSV/JSON logs.

---

## Quick Start: `aperiodic-monitor`

### Install & Launch Local Workbench
```bash
# Core library + CLI + interactive workbench (NumPy + SciPy only)
pip install -e ./aperiodic_monitor

# Optional: add BrainFlow for live Muse 2/S, OpenBCI Cyton/Ganglion, or Neurosity Crown
pip install -e "./aperiodic_monitor[brainflow]"

# Launch interactive browser workbench at http://127.0.0.1:8787/
aperiodic-monitor serve --port 8787

# Run terminal synthetic drowsiness sweep
aperiodic-monitor demo --windows 60 --print-every 10

# Export standalone zero-install HTML demo
aperiodic-monitor export-demo --out docs/index.html
```

### Live BrainFlow Streaming (Python API)
```python
from aperiodic_monitor import BrainFlowSource, CausalBaselineTracker, FastAperiodicEstimator

tracker = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
with BrainFlowSource(board="muse_2", window_sec=4.0, step_sec=1.0) as src:
    estimator = FastAperiodicEstimator(sfreq=src.sfreq, welch_sec=4.0)
    for chunk in src.stream():
        snap = tracker.update(estimator.estimate(chunk.data_uv, timestamp=chunk.timestamp))
        print(f"t={snap.timestamp:5.1f}s | beta={snap.beta:.2f} | Δbeta={snap.delta_beta_smooth:+.2f} | {snap.state_label}")
```
*Hardware validation note:* `BrainFlowSource` wraps BrainFlow's standard `BoardShim` API and has been validated on BrainFlow's `synthetic` board and real Sleep-EDF replay recordings (`972` epochs); live Bluetooth/serial sessions with physical Muse, OpenBCI, or Crown headsets have not yet been bench-tested.

### Reproduce Audit Figures & Tests
```bash
# Recompute verified paired + Holm-Bonferroni stats & regenerate 300-DPI Figs. 1–2
python paper_audit/generate_audit_figures.py

# Run aperiodic_monitor unit & integration tests
PYTHONPATH=aperiodic_monitor/src python -m unittest discover -s aperiodic_monitor/tests -v
```

---

## Repository Structure

```text
cascaded-tissue-filter-eeg-/
├── README.md                          # Project overview (this file)
├── CITATION.cff                       # Citation metadata (Zenodo Concept DOI)
├── LICENSE                            # MIT License
├── docs/                              # Hosted GitHub Pages zero-install web demo
│   ├── index.html                     # Self-contained interactive EEG workbench
│   └── .nojekyll
├── paper_audit/                       # Publication-ready empirical audit
│   ├── MANUSCRIPT_NOTE.md             # Workshop / preprint short manuscript
│   ├── generate_audit_figures.py      # Reproducible stats, Holm correction & 300-DPI figures
│   ├── audit_stats_verified.json      # Verified paired statistics, 95% CIs & p_Holm
│   └── figures/                       # Fig. 1 (spectral signatures) & Fig. 2 (6-run ML forest plot)
├── aperiodic_monitor/                 # pip-installable real-time causal EEG package
│   ├── pyproject.toml
│   ├── README.md
│   ├── src/aperiodic_monitor/         # Estimator, causal tracker, BrainFlow, workbench server
│   └── tests/                         # Unit & integration tests (10/10 passing)
├── sprint_outputs/                    # Complete 6-run postmortem, CSVs, JSONs, plots
├── analysis_lemon_full.py             # Legacy LEMON resting-state EEG validation pipeline (N=195, 383 recordings)
└── run*_*.ipynb / run_sprint_colab.py # Reproducible experiment notebooks & Colab runner
```

---

## Citation

If you use this software, audit, or interactive workbench, please cite:

```bibtex
@software{parwez2026aperiodic,
  title={EEG Aperiodic Spectral Audit and Real-Time Causal Monitor},
  author={Parwez, Syed Mohsin},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.18646631},
  url={https://github.com/Moebe1/cascaded-tissue-filter-eeg-}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
