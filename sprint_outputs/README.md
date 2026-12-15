# Aperiodic Conditioning, Erasure & Tissue Equalization Sprint — Experimental Postmortem (Runs #1–#6)

> **TL;DR:** Across `105,132` unique EEG epochs (`BNCI2014001` $N=9$ motor imagery, `2–40 Hz` + `Sleep-EDF Cassette` $N=78$ whole-night sleep, ages `25–101`, `1.5–45 Hz`), `specparam` converged with `0` solver exceptions (`0.00%`; median $R^2 = 0.973$ MI, $0.970$ Sleep-EDF, Wake $0.866$): sleep depth steepened $\beta$ from Wake to Stage N3 in **`69/69` subjects** with N3 (`+1.405 ± 0.315`, $t(68)=37.03$, $p=8.4 \times 10^{-47}$; descriptive pooled NREM $\rho_\beta = +0.798$, $\rho_{\Delta\beta} = +0.757$), static waking $\hat{\beta}_{\text{wake}}$ flattened with chronological age ($\rho = -0.4067$, $p = 2.20 \times 10^{-4}$), and high-minus-low sub-band gradient inverted sign across states and tasks (`Sleep-EDF` `20–45` minus `1.5–8 Hz`: Wake `-1.322`, N1 `+0.368`, N2 `-0.113`, N3 `-0.933`, REM `+0.459`; `BNCI2014001` `20–40` minus `2–8 Hz`: `+2.273`). **On downstream decoding (`frozen CBraMod`, `EEGNet`, single-epoch `SleepCNN`), across all 23 paired comparisons (including all permuted controls under 23-test Holm–Bonferroni correction), zero interventions outperformed raw-waveform baselines:** Run #4's `FiLM_Rel` vs. `Permuted` at $N=30$ (`+0.0306`, $p_{\text{Holm}}=0.037$) included label-trimmed `night_progress` and failed to replicate at $N=78$ (`PureSpec -0.0091`, `ClockOnly +0.0039`, `RelFull +0.0102` vs. `Base`, all $p_{\text{Holm}}=1.000$), while both Run #6 bounded static-equalization arms degraded zero-shot elderly transfer even after 23-test Holm correction (`TestOnly -0.0648`, $p_{\text{Holm}}=0.0009$; `TrainTest -0.0494`, $p_{\text{Holm}}=1.3 \times 10^{-6}$; `0/5` seeds across $N=36$ elderly subjects). Stripping single-epoch $1/f$ slope at test time (`EpochWhiten_Ctrl`, evaluated test-only on raw-trained `SleepCNN` weights, not retrained from scratch) dropped Macro-F1 from `0.5794 → 0.2393`.

---

## Executive Summary (Runs #1–#6)

| Run | Tag | Dataset ($N$) | Backbone | Hypothesis Tested | Headline Result vs Control | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **#1** | `46d0d6a6` | `BNCI2014001` ($N=9$, 5,184 trials) | Frozen `CBraMod` | Static/dynamic FiLM conditioning & whitening on MI | `C_FiLM_Full 0.2888` vs `Base 0.2855` (`+0.33%`, $p=0.4900$); `B_Whiten 0.2776` | **Null** (frozen FM near `0.25` chance) |
| **#2** | `cc791798` | `BNCI2014001` ($N=9$, 5,184 trials) | `EEGNet` + `CBraMod` FT (S01) | FiLM on high-baseline MI models (`>55%`) | `EEGNet_FiLM 0.4990` vs `Base 0.5698` (**`0/9` wins**, `-7.08%`, $p=0.0047$) | **Falsified** (subject-identity trap) |
| **#3** | `ee6ed735` | `BNCI2014001` ($N=9$, 5,184 trials) | `EEGNet` | Biophysical GRL & orthogonal subspace erasure | `BioGRL 0.5634` ($p=0.6504$); `ApErase 0.5520` vs `Probe 0.5626` ($p=0.0381$); held-out $\beta$ $R^2 = -9.90$ | **Falsified** (z-score+BN already invariant) |
| **#4** | `08244e9f` | `Sleep-EDF Age` ($N=30$, 32,781 epochs) | `SleepCNN` + Frozen `CBraMod` | Causal wake-anchored $\Delta\beta$ FiLM on consciousness states | `SleepCNN_FiLM_Rel 0.6827` vs `Base 0.6606` (`+0.0221`, `20/30`, $p=0.0136$); vs `Permuted 0.6520` ($p=0.0018$) | **Promising, but confounded** (`Rel` included `night_progress`) |
| **#5** | `d8820cb5` | `Sleep-EDF Cassette` ($N=78$, 99,948 epochs) | `SleepCNN` (AMP, 5-fold GroupKFold) | Clock ablation isolating pure $\Delta\beta/\Delta\text{offset}/\Delta\text{grad}$ (`PureSpec`) from `night_progress` | `PureSpec 0.6232` vs `Base 0.6323` (`-0.0091`, `30/78`, $p=0.2550$, W $p=0.0378$); `RelFull 0.6425` vs `PureSpec` (`+0.0193`, $p=0.0061$) | **Run #4 lift did not replicate at $N=78$; standalone `PureSpec` null** |
| **#6** | `52eabb61` | `Sleep-EDF` Young `<65` ($n=42$) → Elderly `≥65` ($n=36$) | `SleepCNN` (5 seeds, **0 extra params**) | Zero-param bounded subject-static inverse equalization $H_{\text{eq}}(f)$ (`±8 dB`) under real age shift | `Eq_TestOnly 0.5147` (`-0.0648`, `0/5` seeds, $p<0.0001$) & `Eq_TrainTest 0.5300` (`-0.0494`, `0/5` seeds, $p<0.0001$) vs `Raw 0.5794`; `EpochWhiten 0.2393` | **Falsified (`Raw` wins `5/5` seeds); `EpochWhiten` proves CNN already uses `1/f` slope** |

---

## 1. Empirical Spectral Findings Across Cohorts

While external spectral interventions did not improve cross-subject decoding on the tested CNN/FM backbones, single-epoch `specparam` fits achieved zero failures across `105,132` epochs and revealed both consistent sleep/aging trajectories and strong cohort-level heterogeneity in sub-band curvature:

1. **Motor Imagery (`BNCI2014001`, $N=9$, `5,184` trials, 22 ch):**
   - `specparam` solver exceptions (`2.0–40.0 Hz`, `max_n_peaks=4`): **`0 / 5,184` (`0.00%`)**
   - Median $R^2 = \mathbf{0.9733}$ | Median broadband exponent $\beta = \mathbf{1.4666}$
   - Median high-minus-low sub-band gradient ($\beta_{20–40\,\text{Hz}} - \beta_{2–8\,\text{Hz}}$) = **`+2.2725`** (contrasting sharply with `Sleep-EDF` Wake `-1.322`, showing montage, EMG, band-edge, and state dependence).
2. **Full Sleep-EDF Cassette Cohort (`N=78` nights, `99,948` 30s epochs, 2 bipolar ch):**
   - `specparam` solver exceptions (`1.5–45.0 Hz`, `max_n_peaks=5`): **`0 / 99,948` (`0.00%`)** | Median $R^2 = \mathbf{0.9698}$ (Wake median `0.866`)
   - **Subject-level within-night `N3 − W` steepening:** positive in **`69/69` subjects** who reached N3 (`+1.405 ± 0.315`, $t(68)=37.03$, $p=8.4 \times 10^{-47}$, Wilcoxon $p=5.2 \times 10^{-13}$); descriptive pooled epoch-level NREM rank correlations **$\rho_\beta = +0.7979$** and causal wake-anchored **$\rho_{\Delta\beta} = +0.7574$** (pooled across temporally autocorrelated epochs; no i.i.d. epoch $p$-value claimed).

| AASM Stage | Epochs ($N=78$) | $\beta$ (Mean $\pm$ SD) | Causal $\Delta\beta$ vs Wake | Sub-band Gradient | Median $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **W** | 33,543 | `1.050 ± 0.479` | `+0.123` | `-1.322` | `0.866` |
| **N1** | 10,875 | `1.527 ± 0.495` | `+0.604` | `+0.368` | `0.965` |
| **N2** | 36,362 | `2.150 ± 0.389` | `+1.221` | `-0.113` | `0.982` |
| **N3** | 6,517 | `2.598 ± 0.381` | `+1.575` | `-0.933` | `0.986` |
| **REM** | 12,651 | `1.735 ± 0.335` | `+0.777` | `+0.459` | `0.972` |

*(Run #4's $N=30$ younger subset showed the same curve across `32,781` epochs with `0` solver exceptions: $\rho_\beta = +0.7958$, $\rho_{\Delta\beta} = +0.7760$, `W: 1.219 → N1: 1.617 → N2: 2.276 → N3: 2.744 | REM: 1.831`.)*

---

## 2. Detailed Run-by-Run Breakdown

### Run #1 — Frozen `CBraMod` 5-Arm LOSO on `BNCI2014001` (`TAG: 46d0d6a6`)
- **Setup:** 9-subject Leave-One-Subject-Out (LOSO) 4-class motor imagery (`MOABB` `BNCI2014001`, 22 channels, `4.0 s`), frozen `braindecode/cbramod-pretrained` embeddings (`[5184, 88, 200]`) with an attention-pooled MLP head and zero-initialized FiLM adapter.
- **Results (Balanced Accuracy, chance = `0.2500`):**
  - `A_Baseline`: **`0.2855 ± 0.0278`**
  - `B_Whiten` (envelope whitening before `CBraMod`): **`0.2776 ± 0.0200`** ($\Delta = -0.0079$, `t = -1.000`, `p = 0.3465`, Wilcoxon `p = 0.3828`) — cosine similarity between raw & whitened embeddings was `0.9525`.
  - `C_FiLM_Dyn`: **`0.2756 ± 0.0208`** ($\Delta = -0.0099$ vs `Base`, `2/9` wins, `t = -2.131`, `p = 0.0657`, exact Wilcoxon `p = 0.0977`)
  - `C_FiLM_Full`: **`0.2888 ± 0.0255`** ($\Delta = +0.0033$ vs `Base`, `7/9` wins, `t = +0.723`, `p = 0.4900`, exact Wilcoxon `p = 0.3594`; vs `D_FiLM_Permuted`: `+0.0178`, `8/9` wins, `p = 0.0200`, `p_Holm = 0.340`)
  - `D_FiLM_Permuted` (null): **`0.2710 ± 0.0206`**
- **Conclusion:** Frozen `CBraMod` hits a `~28.6%` near-chance ceiling on zero-shot cross-subject `BNCI2014001`, giving FiLM almost no task-relevant variance to modulate. Artifacts: [loso_ablation_results_46d0d6a6.csv](loso_ablation_results_46d0d6a6.csv), [physical_drift_sweep_46d0d6a6_s009.csv](physical_drift_sweep_46d0d6a6_s009.csv), [sprint_state.json](sprint_state.json).

![Run 1 Summary](ablation_summary_46d0d6a6.png)

---

### Run #2 — Strong Baseline `EEGNet` + `CBraMod` FT on `BNCI2014001` (`TAG: cc791798`)
- **Setup:** Switched to `EEGNet` trained from scratch per LOSO fold (`Base` vs `10-D` static+dynamic `FiLM`) plus end-to-end `CBraMod` fine-tuning (`S01` canary).
- **Results (`N=9` LOSO, Balanced Accuracy):**
  - `EEGNet_Base`: **`0.5698 ± 0.0875`** (`Kappa = 0.4264`, `F1 = 0.5555`)
  - `EEGNet_FiLM`: **`0.4990 ± 0.0851`** (`Kappa = 0.3320`, `F1 = 0.4777`)
  - **Paired test:** **$\Delta = -0.0708 \pm 0.0548$ (`0/9` subject wins, $t = -3.877, p = 0.0047$, Wilcoxon $p = 0.0039$)**
  - `CBraMod_FT` S01 canary: `Base = 0.382` vs `FiLM = 0.297` (`Δ = -0.085`) — Stage 4 was halted immediately after S01 to stop wasting L4 GPU credits.
- **Conclusion:** Decisive `9-for-9` falsification. On a small-$N$ static-task cohort (`8` training subjects/fold), feeding static aperiodic parameters via FiLM gives the network an `8`-point subject-identity lookup shortcut that fails to generalize to the held-out `9`th subject. Artifact: [eegnet_loso_results_cc791798.csv](eegnet_loso_results_cc791798.csv).

---

### Run #3 — Biophysical Subspace Erasure on `BNCI2014001` (`TAG: ee6ed735`)
- **Hypothesis Tested:** If FiLM Conditioning leaks subject identity via static skull/aperiodic axes, *erasing* those axes (`BioGRL` gradient reversal or closed-form orthogonal projection) should remove cross-subject nuisance variance.
- **Results (`N=9` LOSO, Balanced Accuracy):**
  - `EEGNet_Base`: **`0.5683 ± 0.0900`** (`Kappa = 0.4244`, `F1 = 0.5525`)
  - `EEGNet_BioGRL`: **`0.5634 ± 0.0982`** ($\Delta = -0.0049$ vs `Base`, `2/9` wins, $t = -0.471, p = 0.6504$, Wilcoxon $p = 0.5469$)
  - `EEGNet_Base_Probe` (Ridge linear probe on Base embeddings): **`0.5626 ± 0.0800`**
  - `EEGNet_SubjID_Erasure`: **`0.5528 ± 0.0779`** ($\Delta = -0.0098$ vs `Probe`, `4/9` wins, $t = -1.343, p = 0.2161$)
  - `EEGNet_AperiodicErasure`: **`0.5520 ± 0.0773`** ($\Delta = -0.0106$ vs `Probe`, `1/9` wins, $t = -2.481, p = 0.0381$, exact Wilcoxon $p = 0.0391$)
- **Diagnostic Check:** Linear Ridge $R^2$ predicting held-out $\beta$ from `EEGNet_Base` embeddings averaged **`-9.8971`** (`8/9` subjects negative; `BioGRL = -9.8663`, `ApErase = -8.5439`). Per-trial z-scoring + BatchNorm inside `EEGNet` already stripped linear static $\beta$, so forcing erasure slightly clipped task-useful features. Artifacts: [run3_erasure_results_ee6ed735.csv](run3_erasure_results_ee6ed735.csv), [sprint_state_run3_ee6ed735.json](sprint_state_run3_ee6ed735.json).

![Run 3 Summary](run3_erasure_summary_ee6ed735.png)

---

### Run #4 — Sleep-EDF Consciousness-State Pivot (`N=30`, `TAG: 08244e9f`)
- **Rationale:** Unlike motor imagery, sleep exhibits massive within-night shifts in $\beta$ (`+1.53` from `W → N3`). We tested 5-fold Subject-GroupKFold across `Sleep-EDF Age` (`30` nights, `32,781` epochs) comparing raw absolute `FiLM_Raw` against causal waking-baseline-subtracted `FiLM_Rel` (`8-D`: `global_*`, `subband_grad`, `delta_*`, and `night_progress`).

| Arm (`N=30` Unseen Subjects) | Macro-F1 ($\pm$ SD) | Bal Acc | Cohen's $\kappa$ | Paired vs `Base` | Paired vs `Permuted` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`SleepCNN_FiLM_Rel`** | **`0.6827 ± 0.1158`** | **`0.7244`** | **`0.6875`** | **`+0.0221` (`20/30`, $t=+2.626, p=0.0136$, W $p=0.0262$)** | **`+0.0306` (`22/30`, $t=+3.445, p=0.0018$, W $p=0.0019$)** |
| `SleepCNN_FiLM_Raw` | `0.6624 ± 0.1207` | `0.7047` | `0.6600` | `+0.0018` (`16/30`, $t=+0.220, p=0.8272$) | — |
| `SleepCNN_Base` | `0.6606 ± 0.1263` | `0.7077` | `0.6577` | — | — |
| `SleepCNN_FiLM_Permuted` | `0.6520 ± 0.1149` | `0.6933` | `0.6379` | — | — |
| `CBraMod_FiLM_Rel` (frozen) | `0.6645 ± 0.1016` | `0.6957` | `0.6530` | `+0.0067` (`14/30`, $t=+0.630, p=0.5334$) | `+0.0021` (`14/30`, $p=0.8172$) |
| `CBraMod_FiLM_Permuted` | `0.6624 ± 0.1212` | `0.6827` | `0.6566` | — | — |
| `CBraMod_Base` (frozen) | `0.6578 ± 0.1259` | `0.6808` | `0.6590` | — | — |

- **Critical Caveat Spotted Immediately:** `SleepCNN_FiLM_Rel` won **5/5 folds** over `Base` and beat `FiLM_Raw`, **but `REL_COLS` included `night_progress` (`0 → 1`)**, leaving open whether the `+2.21%` gain came from genuine spectral dynamics ($\Delta\beta, \Delta\text{offset}, \Delta\text{grad}$) or elapsed sleep-cycle clock position. Artifacts: [run4_sleep_results_08244e9f.csv](run4_sleep_results_08244e9f.csv), [sleepcnn_results_08244e9f.csv](sleepcnn_results_08244e9f.csv), [sleep_stage_biophysics_08244e9f.csv](sleep_stage_biophysics_08244e9f.csv).

![Run 4 Summary](run4_sleep_summary_08244e9f.png)

---

### Run #5 — Full `Sleep-EDF Cassette` ($N=78$) 5-Arm Clock Ablation (`TAG: d8820cb5`)
- **Setup:** Scaled `SleepCNN` (5-fold Subject-GroupKFold, AMP) to all **`N=78`** unique `Sleep-EDF Cassette` subjects (`99,948` epochs, `rec=1` preferred, `rec=2` fallback for missing subjects) and split `FiLM_Rel` into **`ClockOnly`** (`night_progress`), **`PureSpec`** (`delta_beta, delta_offset, delta_grad` — zero clock), and **`RelFull`** (`PureSpec + night_progress`).

| Arm (`N=78` Unseen Subjects) | Conditioning Input | Macro-F1 ($\pm$ SD) | Bal Acc | Cohen's $\kappa$ |
| :--- | :--- | :---: | :---: | :---: |
| **`SleepCNN_FiLM_RelFull`** | `delta_beta, delta_offset, delta_grad, night_progress` | **`0.6425 ± 0.1104`** | **`0.6955`** | **`0.6626`** |
| `SleepCNN_FiLM_ClockOnly` | `night_progress` | `0.6361 ± 0.1101` | `0.6871` | `0.6543` |
| `SleepCNN_Base` | Raw EEG only | `0.6323 ± 0.1162` | `0.6797` | `0.6509` |
| `SleepCNN_FiLM_Permuted` | Row-permuted `PureSpec` | `0.6311 ± 0.1214` | `0.6869` | `0.6408` |
| `SleepCNN_FiLM_PureSpec` | `delta_beta, delta_offset, delta_grad` | `0.6232 ± 0.0985` | `0.6804` | `0.6274` |

**Paired Significance Tests Across $N=78$ Unseen Subjects (Macro-F1):**

| Comparison | Mean $\Delta$F1 | Wins | Paired $t$ | $p$ ($t$-test) | $p$ (Wilcoxon) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PureSpec` vs `Base` | `-0.0091` | `30/78` | `-1.147` | `0.2550` | `0.0378` |
| `PureSpec` vs `Permuted` | `-0.0080` | `26/78` | `-0.802` | `0.4247` | `0.0488` |
| `PureSpec` vs `ClockOnly` | `-0.0130` | `28/78` | `-1.603` | `0.1131` | `0.0160` |
| `RelFull` vs `Base` | `+0.0102` | `47/78` | `+1.694` | `0.0944` | `0.0674` |
| **`RelFull` vs `PureSpec`** | **`+0.0193`** | **`53/78`** | **`+2.817`** | **`0.0061`** | **`0.0012`** |
| `ClockOnly` vs `Base` | `+0.0039` | `44/78` | `+0.691` | `0.4918` | `0.3720` |

- **Held-out Fold 0 Demo Subject (`Subject 25`, `972` epochs, all 5 stages):** `Base F1 = 0.3379` $\rightarrow$ `PureSpec F1 = 0.6196` (`Base BalAcc = 0.4016` $\rightarrow$ `0.6155`), showing strong isolated rescue cases alongside lower cross-subject variance (`SD 0.0985` vs `0.1162`) — **yet across all `78` subjects, `PureSpec` underperforms `Base` on average** (`-0.0091`, winning only `30/78` subjects; Fold 1 `+0.050` and Fold 2 `+0.009` inverted to `-0.054`, `-0.022`, `-0.030` on Folds 3–5).
- **Interpretation:** Run #4's nominal `+2.21%` lift (`N=30`) **did not replicate at full-cohort scale (`N=78`)**: neither `PureSpec` (`-0.0091, p=0.2550`), nor `ClockOnly` (`+0.0039, p=0.4918`), nor `RelFull` (`+0.0102, p=0.0944`) beat `Base` significantly, and `RelFull` vs. `Permuted` dropped to `+0.0114` (`p=0.0930`). Furthermore, `night_progress` (`0 → 1`) was normalized over recordings trimmed to $\pm 30\text{ min}$ around the first and last non-Wake sleep-stage labels—so arms containing `night_progress` implicitly leak label-defined sleep-window boundaries and are not label-free at test time. Two practical factors explain why `PureSpec` failed to improve over `Base`:
  1. `Sleep-EDF Cassette` `N=78` spans elderly & fragmented nights (`33.6%` wake epochs overall vs `21.3%` in `N=30`), where `night_progress` (`RelFull` vs `PureSpec`: `+0.0193`, $p=0.0061$) disambiguates early-night vs late-night sleep pressure (`N3` vs `REM`), whereas `ClockOnly` alone does not (`+0.0039, p=0.4918`).
  2. Unlike static motor imagery, `SleepCNN`'s temporal convolutions (`kernel_size=50` at `100 Hz`) already infer single-epoch 1/f spectral tilt directly from the raw waveform (`zscore_per_epoch` preserves relative spectral shape across `0.5–45 Hz`), leaving external causal `specparam` conditioning with little additive signal on average and susceptibility to baseline drift when waking baselines (`baseline_epochs=20`) are noisy.

![Run 5 Summary](run5_sleep_summary_d8820cb5.png)

---

### Run #6 — Zero-Parameter Subject-Static Inverse Tissue Equalization Under `Young → Elderly` Domain Shift (`TAG: 52eabb61`)
- **Hypothesis Tested:** Instead of late-layer FiLM (extra trainable parameters) or per-epoch whitening, directly invert the paper's multiplicative tissue filter at the input via a bounded zero-phase filter $H_{\text{eq}}(f) = (f / 8\,\text{Hz})^{(\hat{\beta}_{\text{wake}} - \beta_{\text{ref}})/2}$ capped at `±8 dB`, shifting each subject's label-free static waking baseline (flattest 10% epochs) onto the young training cohort's median $\beta_{\text{ref}}$ while preserving 100% of within-night $\Delta\beta$.
- **Real Chronological Age Split (`SC-subjects.xls`, ages `25–101`):** `Young Train` ($n=42$, ages `25–60`, med `50`, mean $\hat{\beta}_{\text{wake}} = 0.834$, $\beta_{\text{ref}} = 0.849$) → `Elderly Zero-Shot Test` ($n=36$, ages `66–101`, med `73`, mean $\hat{\beta}_{\text{wake}} = 0.520$).
- **Physical Invariants Verified:** `Age vs β_wake` Spearman **$\rho = -0.4067$ ($p = 2.20 \times 10^{-4}$)**; $H_{\text{eq}}(f)$ collapsed cross-subject `SD(β_wake)` by **`95.4%`** (`0.3405 → 0.0157`) while keeping within-night `Δβ(N3-W)` invariant (`+1.4048 → +1.4049`).

| Arm ($N=36$ Elderly, 5-Seed Mean, 0 Extra Params) | Macro-F1 ($\pm$ SD) | Bal Acc | Cohen's $\kappa$ | Paired vs `Raw_Base` |
| :--- | :---: | :---: | :---: | :--- |
| **`Raw_Base`** | **`0.5794 ± 0.1031`** | **`0.6505`** | **`0.6131`** | — |
| `SubjEq_TrainTest` | `0.5300 ± 0.1006` | `0.6288` | `0.5309` | `-0.0494` (`3/36`, `0/5` seeds, $t=-6.861, p<0.0001$, W $p<0.0001$) |
| `SubjEq_ShuffledCtrl` (wrong subject's $H_{\text{eq}}$) | `0.5164 ± 0.1151` | `0.6089` | `0.5304` | — |
| `SubjEq_TestOnly` (exact same `Raw_Base` weights) | `0.5147 ± 0.1186` | `0.6045` | `0.5296` | `-0.0648` (`10/36`, `0/5` seeds, $t=-4.706, p<0.0001$, W $p=0.0001$) |
| `EpochWhiten_Ctrl` (test-only on `Raw_Base`, per-epoch $\beta \to \beta_{\text{ref}}$) | `0.2393 ± 0.0792` | `0.2930` | `0.1619` | `-0.3401` (`SubjEq_TestOnly vs EpWh: +0.2754, 35/36, 5/5 seeds, p<0.0001`) |

- **Additional Controls:** `SubjEq_TestOnly` was statistically indistinguishable from `SubjEq_ShuffledCtrl` (`Δ = -0.0017`, $t = -0.100, p = 0.9206$), and gain-cap sensitivity on Seed 0 (`Raw = 0.5919`) was invariant across `±6 dB` (`0.5253`), `±8 dB` (`0.5239`), and `±10 dB` (`0.5239`).
- **Takeaway:** This closes the ML-preprocessing line definitively — **and uncovers why:**
  1. `EpochWhiten_Ctrl` (`0.2393`, near 5-class `0.20` chance) — **note: evaluated test-only on the `Raw_Base` checkpoint, not retrained from scratch** — shows that a standard raw-trained `SleepCNN` heavily relies on the broadband `1/f` aperiodic slope at inference (an out-of-distribution test-time ablation; a CNN trained from scratch on epoch-whitened EEG was not tested and could partially recover using oscillatory peaks).
  2. Aging flattens waking $\beta$ (`0.834 → 0.520`), and steepening an elderly night back to `0.849` artificially boosts `1.5–8 Hz` delta/theta power across elderly Wake/REM epochs, blurring absolute Wake-vs-NREM spectral boundaries (indicating that age-related slope flattening in Sleep-EDF reflects cortical/EMG aging, not solely static skull low-pass attenuation). Artifacts: [run6_subject_biophysics_52eabb61.csv](run6_subject_biophysics_52eabb61.csv), [run6_domain_shift_subjects_52eabb61.csv](run6_domain_shift_subjects_52eabb61.csv), [run6_domain_shift_seeds_52eabb61.csv](run6_domain_shift_seeds_52eabb61.csv), [sprint_state_run6_52eabb61.json](sprint_state_run6_52eabb61.json).

![Run 6 Summary](run6_domain_shift_summary_52eabb61.png)

---

## 3. Scientific & Engineering Lessons Learned

### Scientific
1. **Biophysical validity $\neq$ downstream FiLM utility:** Broadband $\beta$ and causal $\Delta\beta$ reliably track within-night sleep depth (`69/69` subjects) and lifespan flattening ($\rho = -0.407$), **but** knowing an empirical spectral parameter exists does not automatically make external FiLM injection superior to an end-to-end convolutional encoder that already sees the same `0.5–45 Hz` waveform.
2. **Beware the small-$N$ subject-identity trap & temporal confounds:** Static biophysical features on `N=9` LOSO (`p=0.0047` harm) and an unablated `night_progress` clock (`RelFull` vs `PureSpec`, `p=0.0061`) both showed how easily auxiliary conditioning can look artificially good or hurt badly unless strictly ablated against raw, permuted, and clock-only controls at large $N$.
3. **Standard normalization already provides partial aperiodic invariance:** On `BNCI2014001`, per-trial z-scoring + BatchNorm rendered `EEGNet` embeddings unable to predict held-out subject $\beta$ (`Ridge R² = -9.90`), explaining why adversarial/orthogonal erasure added nothing.

### Engineering & Credit Protection
- **AWS Open Data S3 mirror over `physionet.org` HTTP:** MNE's `physionet.org` download throttled at `~9 min/subject` (`>4 hrs` projected for 30 nights on an L4 GPU). Fetching directly via `https://physionet-open.s3.amazonaws.com` with 12 parallel workers cut `Sleep-EDF` downloads to **`7.6s` (`N=30`)** and **`22.2s` (`N=78`, 156 files)**.
- **Single-WebSocket orchestration & node self-healing:** [run_sprint_colab.py](../run_sprint_colab.py) probes `/api/kernels` after `colab new` (stopping broken `404` nodes before installing packages), streams all stages over a single persistent WebSocket with pre-startup handshake retry, checkpoints per fold, and enforces `colab stop` in `finally:`. Live progress streams to [sprint_dashboard/index.html](../sprint_dashboard/index.html).

---

## 4. Notebooks, Runner & Saved Artifacts

### Notebooks & Runner (Root Directory)
- [aperiodic_conditioned_cbramod_sprint.ipynb](../aperiodic_conditioned_cbramod_sprint.ipynb) — Run #1 (`BNCI2014001`, frozen `CBraMod` 5-arm LOSO) + Run #2 patches
- [run3_biophysical_erasure.ipynb](../run3_biophysical_erasure.ipynb) — Run #3 (`BNCI2014001`, `EEGNet` `BioGRL` & orthogonal erasure)
- [run4_sleep_aperiodic.ipynb](../run4_sleep_aperiodic.ipynb) — Run #4 (`Sleep-EDF Age`, $N=30$, `SleepCNN` + frozen `CBraMod`)
- [run5_sleep_clock_ablation.ipynb](../run5_sleep_clock_ablation.ipynb) — Run #5 (`Sleep-EDF Cassette`, $N=78$, 5-arm clock ablation + Gradio export)
- [run6_inverse_tissue_equalization.ipynb](../run6_inverse_tissue_equalization.ipynb) — Run #6 (`Sleep-EDF`, Young `<65` → Elderly `≥65`, zero-parameter bounded inverse tissue equalization)
- [run_sprint_colab.py](../run_sprint_colab.py) & [sprint_dashboard/index.html](../sprint_dashboard/index.html) — Colab orchestrator & live dashboard

### Output Artifacts (`sprint_outputs/`)
- **Run #1 (`46d0d6a6`):** [loso_ablation_results_46d0d6a6.csv](loso_ablation_results_46d0d6a6.csv), [physical_drift_sweep_46d0d6a6_s009.csv](physical_drift_sweep_46d0d6a6_s009.csv), [ablation_summary_46d0d6a6.png](ablation_summary_46d0d6a6.png), [cbramod_aperiodic_film_adapter_46d0d6a6_s009.pt](cbramod_aperiodic_film_adapter_46d0d6a6_s009.pt), [aperiodic_scaler_46d0d6a6_s009.joblib](aperiodic_scaler_46d0d6a6_s009.joblib), [sprint_state.json](sprint_state.json)
- **Run #2 (`cc791798`):** [eegnet_loso_results_cc791798.csv](eegnet_loso_results_cc791798.csv)
- **Run #3 (`ee6ed735`):** [run3_erasure_results_ee6ed735.csv](run3_erasure_results_ee6ed735.csv), [run3_erasure_summary_ee6ed735.png](run3_erasure_summary_ee6ed735.png), [sprint_state_run3_ee6ed735.json](sprint_state_run3_ee6ed735.json)
- **Run #4 (`08244e9f`):** [run4_sleep_results_08244e9f.csv](run4_sleep_results_08244e9f.csv), [sleepcnn_results_08244e9f.csv](sleepcnn_results_08244e9f.csv), [sleep_stage_biophysics_08244e9f.csv](sleep_stage_biophysics_08244e9f.csv), [run4_sleep_summary_08244e9f.png](run4_sleep_summary_08244e9f.png), [sprint_state_run4_08244e9f.json](sprint_state_run4_08244e9f.json)
- **Run #5 (`d8820cb5`):** [run5_sleep_results_d8820cb5.csv](run5_sleep_results_d8820cb5.csv), [sleep_stage_biophysics_d8820cb5.csv](sleep_stage_biophysics_d8820cb5.csv), [run5_sleep_summary_d8820cb5.png](run5_sleep_summary_d8820cb5.png), [sprint_state_run5_d8820cb5.json](sprint_state_run5_d8820cb5.json), [sleepcnn_purespec_d8820cb5_f0.pt](sleepcnn_purespec_d8820cb5_f0.pt), [sleepcnn_base_d8820cb5_f0.pt](sleepcnn_base_d8820cb5_f0.pt), [purespec_scaler_d8820cb5_f0.joblib](purespec_scaler_d8820cb5_f0.joblib), [demo_night_trajectory_d8820cb5.csv](demo_night_trajectory_d8820cb5.csv), [demo_night_meta_d8820cb5.json](demo_night_meta_d8820cb5.json) (plus local `demo_night_eeg_d8820cb5.npz`, gitignored for size)
- **Run #6 (`52eabb61`):** [run6_subject_biophysics_52eabb61.csv](run6_subject_biophysics_52eabb61.csv), [run6_domain_shift_subjects_52eabb61.csv](run6_domain_shift_subjects_52eabb61.csv), [run6_domain_shift_seeds_52eabb61.csv](run6_domain_shift_seeds_52eabb61.csv), [run6_domain_shift_summary_52eabb61.png](run6_domain_shift_summary_52eabb61.png), [sprint_state_run6_52eabb61.json](sprint_state_run6_52eabb61.json)
