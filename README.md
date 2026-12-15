# EEG Aperiodic Spectral Audit & Real-Time Causal Monitor

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18646631.svg)](https://doi.org/10.5281/zenodo.18646631)
[![Live Interactive Demo](https://img.shields.io/badge/Live_Demo-Launch_Workbench-10b981?style=flat)](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)
[![License: MIT](https://img.shields.io/badge/License-MIT-38bdf8?style=flat)](LICENSE)

**Syed Mohsin Parwez** · Independent Researcher · ORCID: [0009-0004-6318-0309](https://orcid.org/0009-0004-6318-0309)

*Note on repository name:* The URL slug (`cascaded-tissue-filter-eeg-`) is historical from `v1.0.0` (kept stable to preserve existing links and Zenodo DOI resolution); the fixed tissue-filter hypothesis was empirically audited and retired in `v2.1.0`.

> **Try the Live Browser Workbench (Zero Installation):** [**https://moebe1.github.io/cascaded-tissue-filter-eeg-/**](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)  
> Replay an 8.1-hour human sleep night (`972` real Sleep-EDF epochs, causal NREM Spearman $\rho = +0.795$), experiment with live $1/f^\beta$ & `7–16 Hz` peak-exclusion sliders, or analyze your own CSV EEG recording locally in the browser.

---

## Overview

Scalp EEG power spectra exhibit a broadband aperiodic component $P(f) \propto f^{-\beta}$ shaped by cortical synaptic excitation–inhibition dynamics (Gao et al., 2017; Lendner et al., 2020), neuronal membrane RC low-pass filtering ($\tau_m \approx 10\text{–}30\text{ ms}$; McCormick et al., 1985), and cranial spatial volume conduction (Nunez & Srinivasan, 2006).

This repository provides the **external-intervention follow-up** to two recent 2026 preprints—[Bindra & Panwar (2026)](https://arxiv.org/abs/2606.08583) (diagnostic test-time $1/f$ flattening showing `> 0.42` sleep–wake drops and minimal motor-imagery reliance, leaving training/preprocessing interventions open) and [Sigdel (2026)](https://arxiv.org/abs/2607.11950) (an internal renormalization-group $1/f^\beta$ transformer prior that matched a vanilla transformer at `77.3%` vs. `77.0%`, $p = 0.294$ on $N=5$ Sleep-EDF)—bringing together three reproducible deliverables:

1. **6-Run Empirical Spectral & ML Decoding Audit ([`paper_audit/MANUSCRIPT_NOTE.md`](paper_audit/MANUSCRIPT_NOTE.md)):** Evaluates `105,132` unique EEG epochs (`BNCI2014001` motor imagery $N=9$ and full `Sleep-EDF Cassette` $N=78$, ages `25–101`) across FiLM conditioning, adversarial/orthogonal erasure, and bounded static inverse equalization on three decoder families (`frozen CBraMod`, `EEGNet`, single-epoch `SleepCNN`), with independent subject-level inference and complete **23-test Holm–Bonferroni** multiple-testing control.
2. **Real-Time Causal EEG Monitor (`pip`-installable `v0.2.0`, [`aperiodic_monitor/`](aperiodic_monitor/README.md)):** A lightweight `numpy` + `scipy` Python library and interactive HTML workbench (`< 0.5 ms/window`, BrainFlow-compatible) tracking causal waking-baseline-referenced $\Delta\beta$ and high-minus-low sub-band slope curvature with zero future lookahead, validated on whole-night Sleep-EDF replay and stress-tested on 10.3 hours of continuous waking driving EEG ([Cao et al., 2019](https://doi.org/10.6084/m9.figshare.7666055.v3); [Cui et al., 2021](https://doi.org/10.6084/m9.figshare.14273687.v3)).
3. **Zero-Install Web Demo ([`docs/index.html`](docs/index.html) → [Live Site](https://moebe1.github.io/cascaded-tissue-filter-eeg-/)):** A standalone browser port with an embedded radix-2 Welch DSP engine so anyone can explore real Sleep-EDF replay, live physics sliders, and local CSV analysis without installing Python.

---

## Key Empirical Findings (105,132 Epochs)

### 1. Spectral Signatures Across Sleep, Aging, and Tasks (Committed Cohorts Only)

![Biophysical Signatures Across 105,132 Epochs](paper_audit/figures/fig1_biophysical_signatures.png)

- **Within-Subject Sleep Steepening (`Sleep-EDF`, $N=78$, `99,948` epochs, `1.5–45 Hz`):** `specparam` converged with `0` solver exceptions (median $R^2 = 0.970$, Wake median $R^2 = 0.866$); broadband $\beta$ steepened from Wake to N3 in **`69/69` subjects** who reached Stage N3 (mean $\Delta\beta_{\text{N3}-\text{W}} = +1.405 \pm 0.315$, $t(68) = 37.03$, $p = 8.4 \times 10^{-47}$; descriptive pooled NREM rank correlation $\rho_\beta = +0.798$, causal $\rho_{\Delta\beta} = +0.757$).
- **Lifespan Flattening (`Ages 25–101`, $N=78$):** Static waking $\hat{\beta}_{\text{wake}}$ flattened significantly with chronological age (**$\rho = -0.4067$, $p = 2.20 \times 10^{-4}$**; Young `<65` mean `0.834` vs. Elderly `≥65` mean `0.520`).
- **State- and Task-Dependent Sub-Band Gradient Sign Flips:** High-minus-low sub-band gradient inverted sign sharply across arousal states and tasks—from **`-1.322`** (`Sleep-EDF` Wake, `20–45` minus `1.5–8 Hz`, 2 ch) and **`-0.933`** (`N3`) to **`+0.459`** (`REM`) and **`+2.273`** (`BNCI2014001` motor imagery, `20–40` minus `2–8 Hz`, 22 ch, `0` solver exceptions, median $R^2 = 0.973$).

### 2. Six-Run Downstream ML Audit (Complete 23-Test Holm–Bonferroni Family)

![Six-Run Cross-Subject ML Audit Forest Plot](paper_audit/figures/fig2_ml_audit_forest.png)

| Run | Dataset ($N$) & Backbone | Contrast | $\Delta$ Score (Wins) | Paired $p_t$ | 23-Test $p_{\text{Holm}}$ | Outcome |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | `BNCI2014001` ($N=9$), Frozen `CBraMod` | `FiLM_Full` vs `Base` / vs `Permuted` | `+0.0033` (`7/9`) / `+0.0178` (`8/9`) | `0.4900` / `0.0200` | `1.000` / `0.340` | Null vs. `Base`; nominal vs. `Permuted` n.s. after Holm |
| **#2** | `BNCI2014001` ($N=9$), `EEGNet` | `FiLM` vs `Base` (`0.570`) | **`-0.0708` (`0/9`)** | `0.0047` | `0.094` | Strong nominal harm (`0/9` subjects; `CBraMod_FT` halted after S01 canary) |
| **#3** | `BNCI2014001` ($N=9$), `EEGNet` | `BioGRL` / `ApErase` | `-0.0049` / `-0.0106` | `0.6504` / `0.0381` | `1.000` / `0.609` | Null / n.s. after Holm (held-out $\beta$ $R^2 = -9.90$) |
| **#4** | `Sleep-EDF` ($N=30$), `SleepCNN` | `FiLM_Rel`\* vs `Base` / vs `Permuted` | `+0.0221` / **`+0.0306`** | `0.0136` / `0.0018` | `0.246` / **`0.037`** | Included label-trimmed `night_progress`; failed to replicate at $N=78$ |
| **#5** | `Sleep-EDF` ($N=78$), `SleepCNN` | `PureSpec` / `ClockOnly`\* / `RelFull`\* vs `Base` | `-0.0091` / `+0.0039` / `+0.0102` | `0.2550` / `0.4918` / `0.0944` | `1.000` / `1.000` / `1.000` | Run #4 gain did not replicate (`RelFull` vs `Permuted`: `+0.0114`, $p_{\text{Holm}}=1.000$) |
| **#6** | `Sleep-EDF` Young→Elderly ($N=36$), `SleepCNN` (5 seeds) | `SubjEq_TestOnly` / `TrainTest` vs `Raw` | **`-0.0648`** / **`-0.0494`** (`0/5` seeds) | `3.9e-5` / `5.8e-8` ($N=36$) | **`0.0009`** / **`1.3e-6`** | **Harmful after Holm** (`TestOnly` ≈ `ShuffledCtrl`, $p=0.9206$) |

*\*`night_progress` in Runs #4–#5 was computed over nights trimmed to $\pm 30\text{ min}$ around the first and last non-Wake sleep-stage labels (disclosed in [`MANUSCRIPT_NOTE.md`](paper_audit/MANUSCRIPT_NOTE.md)).*  
*Scope notes:* Across all **23** paired comparisons, **zero interventions outperformed raw-waveform baselines** under 23-test Holm–Bonferroni correction. The only positive Holm-significant contrast was Run #4's `FiLM_Rel` vs. `Permuted` at $N=30$ (`+0.0306`, $p_{\text{Holm}} = 0.037$), which included label-trimmed `night_progress` and did not replicate at $N=78$ (`RelFull` vs. `Permuted`: `+0.0114`, $p_{\text{Holm}} = 1.000$), while both Run #6 static-equalization arms remained significantly harmful (`SubjEq_TestOnly p_Holm=0.0009`, `SubjEq_TrainTest p_Holm=1.3e-6`). Stripping single-epoch $1/f$ slope at inference (`EpochWhiten_Ctrl`, evaluated **test-only** on raw-trained `SleepCNN` weights, not retrained from scratch) dropped Macro-F1 from `0.5794 → 0.2393`.

See [`paper_audit/MANUSCRIPT_NOTE.md`](paper_audit/MANUSCRIPT_NOTE.md) for the complete note and [`sprint_outputs/README.md`](sprint_outputs/README.md) for per-run logs and saved CSV/JSON artifacts.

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

# Sleep / sedation (expanding causal waking baseline); for sustained waking vigilance,
# pass lock_baseline_after=180, operating_mode="vigilance"
tracker = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
with BrainFlowSource(board="muse_2", window_sec=4.0, step_sec=1.0) as src:
    estimator = FastAperiodicEstimator(sfreq=src.sfreq, welch_sec=2.0)
    for chunk in src.stream():
        snap = tracker.update(estimator.estimate(chunk.data_uv, timestamp=chunk.timestamp))
        print(f"t={snap.timestamp:5.1f}s | beta={snap.beta:.2f} | Δbeta={snap.delta_beta_smooth:+.2f} | {snap.state_label}")
```
*Parity, waking-vigilance boundary, & hardware notes:* Across the `972`-epoch held-out Sleep-EDF night (`Subject 25`), `FastAperiodicEstimator` matches offline `specparam` with **Pearson $r = 0.9816$**, **Spearman $\rho = 0.9871$**, bias `+0.0407`, and MAE `0.0916` at the `v0.2.0` default `welch_sec=2.0` (`r = 0.9833`, $\rho = 0.9885$, MAE `0.0912` at `welch_sec=4.0`), while gating spikes (`> 500 µV`), poor fits (`R² < 0.45`), and high-frequency EMG bursts (`> 35%` power in `30–45 Hz`) before updating the expanding causal waking quantile (`max_history=None`). On public sustained-attention driving EEG ([`sadt_vigilance_benchmark.json`](aperiodic_monitor/benchmarks/sadt_vigilance_benchmark.json)), peak-excluded $\beta$ still tracks drowsiness reproducibly at posterior/midline leads (`10/10` continuous subjects positive on `Pz/O1/Oz/O2`, $p_W = 0.0020$; `10/11` on Cui 2021, $p_W = 0.0068$), but waking shifts are ~7× smaller than NREM sleep and classic oscillatory $\log_{10}((\theta+\alpha)/\beta)$ remains stronger during continuous driving (`0.764` vs. `0.646` AUC; frontal-only `Fp1/Fp2/Fz` was null, $p = 0.625$). `BrainFlowSource` wraps BrainFlow's standard `BoardShim` API and has been validated on BrainFlow's `synthetic` board, real Sleep-EDF replay, and continuous driving recordings; live physical Muse, OpenBCI, or Crown sessions have not yet been bench-tested.

### Reproduce Audit Figures & Tests
```bash
# Recompute verified paired + 23-test Holm-Bonferroni stats & regenerate 300-DPI Figs. 1–2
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
├── requirements.txt                   # Audit & notebook dependencies
├── docs/                              # Hosted GitHub Pages zero-install web demo
│   ├── index.html                     # Self-contained interactive EEG workbench
│   └── .nojekyll
├── paper_audit/                       # Publication-ready empirical audit
│   ├── MANUSCRIPT_NOTE.md             # Workshop / preprint short manuscript
│   ├── generate_audit_figures.py      # Reproducible stats, 23-test Holm correction & 300-DPI figures
│   ├── audit_stats_verified.json      # Verified paired statistics, 95% CIs & p_Holm
│   └── figures/                       # Fig. 1 (spectral signatures) & Fig. 2 (23-comparison ML forest plot)
├── aperiodic_monitor/                 # pip-installable real-time causal EEG package (v0.2.0)
│   ├── pyproject.toml
│   ├── README.md
│   ├── benchmarks/                    # Verified SADT waking-vigilance benchmark JSON
│   ├── src/aperiodic_monitor/         # Estimator, causal tracker, BrainFlow, workbench server
│   └── tests/                         # Unit & integration tests
├── sprint_outputs/                    # Complete 6-run postmortem, CSVs, JSONs, plots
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

## AI Assistance Disclosure

Large language model coding and editing assistants (Google Antigravity / Gemini and Claude) assisted with experiment orchestration scripts, code refactoring, visualization generation, and prose editing. All scientific decisions, verification against raw CSV/JSON artifacts, statistical interpretations, and final conclusions are the sole responsibility of the author.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
