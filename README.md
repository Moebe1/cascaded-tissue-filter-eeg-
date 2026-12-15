# Cascaded Tissue Filter & EEG Aperiodic Spectrum: Empirical Audit & Real-Time Monitor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18646631.svg)](https://doi.org/10.5281/zenodo.18646631)
[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Launch_Workbench-10b981?style=flat)](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat)](LICENSE)

**Dr. Syed Mohsin Parwez** · Independent Researcher · ORCID: [0009-0004-6318-0309](https://orcid.org/0009-0004-6318-0309)

> **Try the Live Browser Workbench (Zero Installation):** [**https://moebe1.github.io/cascaded-tissue-filter-eeg-/**](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)  
> Replay an 8.1-hour human sleep night (`972` real Sleep-EDF epochs, causal NREM Spearman $\rho = +0.795$), experiment with live $1/f^\beta$ & `7–16 Hz` peak-exclusion sliders, or drop in your own CSV EEG recording directly in the browser.

---

## Overview

Scalp EEG power spectra follow an approximate broadband power law $P(f) \propto f^{-\beta}$ shaped by cortical synaptic excitation–inhibition dynamics (Gao et al., 2017; Lendner et al., 2020) passed through cascaded biophysical low-pass tissue stages—principally the neuronal membrane RC filter ($\tau_m \approx 20\text{ ms}$, $f_{c1} \approx 8\text{ Hz}$; McCormick et al., 1985) and cranial volume-conduction attenuation ($f_{c2} \approx 15\text{ Hz}$; Nunez & Srinivasan, 2006).

This repository brings together three tightly connected deliverables:

1. **Biophysical Validation & 6-Run ML Empirical Audit ([`paper_audit/MANUSCRIPT_NOTE.md`](paper_audit/MANUSCRIPT_NOTE.md)):** A reproducible analysis across **`105,132` unique EEG epochs** (`BNCI2014001` motor imagery $N=9$ and full `Sleep-EDF Cassette` $N=78$, ages `25–101`) testing both the biophysical spectral predictions and whether external aperiodic conditioning, subspace erasure, or zero-parameter inverse tissue equalization improves cross-subject deep EEG decoding.
2. **Real-Time Causal EEG Monitor (`pip`-installable, [`aperiodic_monitor/`](aperiodic_monitor/README.md)):** A lightweight `numpy` + `scipy` Python library and interactive HTML workbench (`< 0.5 ms/window`, BrainFlow Muse / OpenBCI / Crown compatible) tracking causal waking-baseline-referenced $\Delta\beta$ and high-minus-low sub-band gradient with zero future lookahead.
3. **Zero-Install Web Demo ([`docs/index.html`](docs/index.html) → [Live Site](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)):** A standalone browser port with an embedded radix-2 Welch DSP engine so anyone can explore the physics and causal tracker without installing Python.

---

## Key Empirical Findings (105,132 Epochs)

### 1. Biophysical Signatures Replicated Cleanly (`0` Failed Fits)

![Biophysical Signatures Across 105,132 Epochs](paper_audit/figures/fig1_biophysical_signatures.png)

- **Positive Motor-Imagery Sub-Band Gradient (`BNCI2014001`, $N=9$, `5,184` trials):** `0` failed `specparam` fits, median $R^2 = 0.9733$, broadband $\beta = 1.467$, and median high-minus-low sub-band gradient ($\beta_{20–45} - \beta_{1.5–8}$) = **`+2.273`**, landing directly inside the analytical two-pole membrane-and-skull prediction band (`+1.91` to `+3.40`; [`cascade_transition_analysis.py`](cascade_transition_analysis.py)).
- **Monotonic Sleep Steepening & State-Dependent Gradient Sign Flips (`Sleep-EDF`, $N=78$, `99,948` epochs):** `0` failed fits, NREM depth Spearman **$\rho_\beta = +0.7979$** (causal wake-anchored **$\rho_{\Delta\beta} = +0.7574$**), and a clean state-dependent sign inversion in sub-band gradient (`W: -1.322 → N1: +0.368 → N2: -0.113 → N3: -0.933 → REM: +0.459`).
- **Lifespan Flattening (`Ages 25–101`):** Static waking $\beta_{\text{wake}}$ flattened significantly across chronological age (**$\rho = -0.4067$, $p = 2.20 \times 10^{-4}$**; Young `<65` mean `0.834` vs. Elderly `≥65` mean `0.520`).

### 2. Six-Run Downstream ML Audit: External Interventions Failed

![Six-Run Cross-Subject ML Audit Forest Plot](paper_audit/figures/fig2_ml_audit_forest.png)

| Run | Intervention Family | Dataset ($N$) & Backbone | Key Comparison | $\Delta$ Score (Wins) | Paired $t$ ($p$) | Verdict |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **#1** | Late FiLM / Whiten | `BNCI2014001` ($N=9$), Frozen `CBraMod` | `FiLM_Full` vs `Base` | `+0.0033` (`7/9`) | `+0.723` (`0.4900`) | Null (frozen FM near `0.25` chance) |
| **#2** | Late FiLM | `BNCI2014001` ($N=9$), `EEGNet` | `FiLM` vs `Base` (`0.570`) | **`-0.0708` (`0/9`)** | `-3.877` (`0.0047`) | Falsified (subject-identity trap) |
| **#3** | Subspace Erasure | `BNCI2014001` ($N=9$), `EEGNet` | `BioGRL` / `ApErase` | `-0.0049` / `-0.0106` | `0.6504` / `0.0381` | Falsified (z-score+BN already invariant; held-out $\beta$ $R^2 = -9.90$) |
| **#4** | Late FiLM (+Clock) | `Sleep-EDF` ($N=30$), `SleepCNN` / `CBraMod` | `FiLM_Rel` vs `Base` | **`+0.0221` (`20/30`)** | `+2.626` (`0.0136`) | Confounded by `night_progress` (`CBraMod` n.s., $p=0.5334$) |
| **#5** | Clock Ablation | `Sleep-EDF` ($N=78$), `SleepCNN` | `PureSpec` (no clock) vs `Base` | `-0.0091` (`30/78`) | `-1.147` (`0.2550`) | **Clock confound exposed** (`RelFull` vs `PureSpec`: `+0.0193`, $p=0.0061$) |
| **#6** | Input Inverse Filter (0 params) | `Sleep-EDF` Young `<65` → Elderly `≥65` ($N=36$), `SleepCNN` (5 seeds) | `SubjEq_TestOnly` / `TrainTest` vs `Raw` | **`-0.0648`** / **`-0.0494`** (`0/5` seeds) | `-4.706` / `-6.861` (`<0.0001`, $N=36$) | Falsified (`TestOnly` ≈ `ShuffledCtrl`, $p=0.9206$) |

*Note (Run #6):* Paired $t$-tests ($df = 35$) are across the $N=36$ held-out elderly subjects (5-seed averaged). Stripping single-epoch $1/f$ slope at test time (`EpochWhiten_Ctrl`, evaluated test-only on raw-trained `SleepCNN` weights) collapsed inference from **`0.5794 → 0.2393`**, confirming that standard raw-waveform CNNs already exploit broadband $1/f$ tilt directly.

See [`paper_audit/MANUSCRIPT_NOTE.md`](paper_audit/MANUSCRIPT_NOTE.md) for the full write-up and [`sprint_outputs/README.md`](sprint_outputs/README.md) for the detailed per-run postmortem and raw CSV/JSON logs.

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
*Hardware validation note:* `BrainFlowSource` wraps BrainFlow's standard `BoardShim` API and has been validated on BrainFlow's `synthetic` board and real Sleep-EDF replay recordings; live Bluetooth/serial sessions with physical Muse, OpenBCI, or Crown headsets have not yet been bench-tested.

### Reproduce Audit Figures & Analytical Cascade
```bash
# Recompute verified paired statistics & regenerate 300-DPI Figs. 1–2
python paper_audit/generate_audit_figures.py

# Run analytical two-pole membrane-and-skull transition sweep
python cascade_transition_analysis.py

# Run aperiodic_monitor unit & integration tests
PYTHONPATH=aperiodic_monitor/src python -m unittest discover -s aperiodic_monitor/tests -v
```

---

## Repository Structure

```text
cascaded-tissue-filter-eeg-/
├── README.md                          # Project overview (this file)
├── CITATION.cff                       # Citation metadata (Zenodo DOI)
├── LICENSE                            # MIT License
├── docs/                              # Hosted GitHub Pages zero-install web demo
│   ├── index.html                     # Self-contained interactive EEG workbench
│   └── .nojekyll
├── paper_audit/                       # Publication-ready negative-result audit
│   ├── MANUSCRIPT_NOTE.md             # Workshop / preprint short manuscript
│   ├── generate_audit_figures.py      # Reproducible stats & 300-DPI figure generator
│   ├── audit_stats_verified.json      # Verified paired statistics & 95% CIs
│   └── figures/                       # Fig. 1 (biophysics) & Fig. 2 (6-run ML forest plot)
├── aperiodic_monitor/                 # pip-installable real-time causal EEG package
│   ├── pyproject.toml
│   ├── README.md
│   ├── src/aperiodic_monitor/         # Estimator, causal tracker, BrainFlow, workbench server
│   └── tests/                         # Unit & integration tests (10/10 passing)
├── sprint_outputs/                    # Complete 6-run postmortem, CSVs, JSONs, plots
├── cascade_transition_analysis.py     # Analytical two-pole tissue-filter transition sweep
├── analysis_lemon_full.py             # Legacy LEMON resting-state EEG validation pipeline (N=195, 383 recordings)
└── run*_*.ipynb / run_sprint_colab.py # Reproducible experiment notebooks & Colab runner
```

---

## Citation

If you use this software, dataset audit, or interactive workbench, please cite:

```bibtex
@software{parwez2026cascaded,
  title={Cascaded Tissue Filter and EEG Aperiodic Spectrum: Empirical Audit and Real-Time Causal Monitor},
  author={Parwez, Syed Mohsin},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.18646631},
  url={https://github.com/Moebe1/cascaded-tissue-filter-eeg-}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
