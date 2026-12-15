# When Aperiodic Spectral Features Do (and Do Not) Help EEG Decoders: A 6-Run Empirical Audit Across 105,132 Epochs

**Author:** Syed Mohsin Parwez  
**Code & Reproducible Artifacts:** [`sprint_outputs/`](../sprint_outputs/) · [`generate_audit_figures.py`](generate_audit_figures.py) · [`audit_stats_verified.json`](audit_stats_verified.json)

---

## Abstract

Broadband aperiodic ($1/f^\beta$) activity in scalp electroencephalography (EEG) reflects cortical excitation–inhibition (E:I) synaptic dynamics together with passive biophysical filtering across neuronal membranes and cranial volume conduction. A recurring hypothesis in neural engineering is that explicitly extracting aperiodic parameters ($\beta$, offset, and high-vs-low sub-band slope curvature) to condition, erase, or normalize deep EEG decoders should improve cross-subject generalization. Here we present a 6-run empirical audit spanning **105,132 unique EEG epochs** across motor imagery (`BNCI2014001`, $N=9$, `5,184` trials) and whole-night sleep (`Sleep-EDF Cassette`, $N=78$, ages `25–101`, `99,948` 30-second epochs) on three decoder families (`frozen CBraMod`, `EEGNet`, and single-epoch `SleepCNN`). Three empirical spectral signatures were robust across `105,132` epochs (`0` failed `specparam` fits): (i) broadband $\beta$ steepened from Wake to Stage N3 in **`69/69` subjects** who reached N3 (subject-level mean $\Delta\beta_{\text{N3}-\text{W}} = +1.405 \pm 0.315$, $t(68) = 37.03$, $p = 8.4 \times 10^{-47}$; pooled descriptive NREM rank correlation $\rho_\beta = +0.798$), (ii) static waking $\hat{\beta}_{\text{wake}}$ flattened across chronological age ($N=78$, $\rho = -0.407$, $p = 2.2 \times 10^{-4}$), and (iii) high-minus-low sub-band gradient ($\beta_{20–45} - \beta_{1.5–8}$) varied sharply in both magnitude and sign across recording montages and arousal states (`Sleep-EDF` Wake `-1.32`, N1 `+0.37`, N2 `-0.11`, N3 `-0.93`, REM `+0.46`; `BNCI2014001` motor imagery `+2.27`; prior resting `LEMON` IRASA `+4.82`), showing that no single static tissue-filter band generalizes across cohorts. On downstream decoding, **none of the 15 tested ML comparisons yielded a positive gain surviving 15-test Holm–Bonferroni correction** across late-layer FiLM conditioning, adversarial/orthogonal subspace erasure, or zero-parameter bounded inverse equalization under chronological age shift (`Young < 65 → Elderly ≥ 65`). Conversely, both bounded static equalization arms degraded elderly Macro-F1 even after family-wise correction (`SubjEq_TestOnly`: `-0.0648`, $p_{\text{Holm}} = 5.4 \times 10^{-4}$; `SubjEq_TrainTest`: `-0.0494`, $p_{\text{Holm}} = 8.7 \times 10^{-7}$; paired tests across $N=36$ elderly subjects, `0/5` seeds), and stripping single-epoch $1/f$ slope at inference time (`EpochWhiten_Ctrl`, evaluated test-only on raw-trained weights) dropped Macro-F1 from `0.5794` to `0.2393`. Within the architectures and datasets tested, broadband aperiodic parameters serve better as transparent physiological biomarkers than as external conditioning or static pre-equalization layers for raw-waveform CNNs.

---

## 1. Introduction: Spectral Biophysics vs. Decoding Utility

Scalp EEG power spectral densities exhibit a broadband aperiodic component $P(f) \propto f^{-\beta}$ superimposed with narrowband oscillations (Donoghue et al., 2020). Physiological models link broadband slope $\beta$ to synaptic excitation–inhibition balance and exponential synaptic decay kinetics (Gao et al., 2017; Lendner et al., 2020) alongside passive low-pass filtering by the neuronal membrane RC circuit ($\tau_m \approx 10\text{–}30\text{ ms}$; McCormick et al., 1985). Volume conduction through the skull acts primarily as a **spatial** low-pass filter smearing high spatial wavenumbers rather than a fixed temporal RC cutoff (Nunez & Srinivasan, 2006); consequently, high-minus-low temporal sub-band slope differences are best treated as empirical state- and montage-sensitive diagnostics rather than a fixed universal constant.

In EEG machine learning, inter-subject differences in baseline $1/f$ slope are often viewed either as nuisance domain shift to remove or as physiological context to inject into decoders. However, external spectral conditioning, adversarial erasure, and static inverse equalization are rarely evaluated together across matched controls—specifically row-permuted features, circadian clock-only baselines, wrong-subject donor filters, and chronological age domain shifts—with family-wise multiple-testing adjustment. This note reports a 6-run empirical audit across two benchmark tasks and three representative architectures to test where external aperiodic interventions help or hurt.

---

## 2. Datasets, Spectral Parameterization & Statistical Protocol

- **Motor Imagery (`BNCI2014001`, Runs #1–#3; Tangermann et al., 2012):** 9 healthy subjects, 4 classes, 22 EEG channels, `5,184` trials (`4.0 s`), evaluated via strict 9-fold Leave-One-Subject-Out (LOSO) cross-validation (Balanced Accuracy, chance `0.250`) using frozen `CBraMod` (Wang et al., 2025) and scratch-trained `EEGNet` (Lawhern et al., 2018).
- **Whole-Night Sleep (`Sleep-EDF Cassette`, Runs #4–#6; Kemp et al., 2000):** Full cohort of `78` healthy subjects aged `25–101` years (`SC-subjects.xls`; 1 night/subject, `rec=1` preferred with `rec=2` fallback), two bipolar channels (`EEG Fpz-Cz`, `EEG Pz-Oz`; `0.5–45 Hz`, `100 Hz`), standard $\pm 30\text{ min}$ sleep-window cropping yielding **`99,948` 30-second epochs** across 5 AASM stages (`W, N1, N2, N3, REM`). Evaluated via 5-fold Subject-GroupKFold (Runs #4–#5) and zero-shot chronological age shift (`Young < 65`, $n=42$ → `Elderly ≥ 65`, $n=36$, 5 random seeds; Run #6) using Macro-F1, Balanced Accuracy, and Cohen's $\kappa$.
- **Aperiodic Parameterization:** Welch PSD (`nperseg=400`, 50% overlap, median across channels) fitted with `specparam` (Donoghue et al., 2020; `aperiodic_mode="fixed"`, `1.5–45 Hz`, `max_n_peaks=5`, `min_peak_height=0.1`, `peak_width_limits=[1.0, 12.0]`). High-minus-low sub-band gradient was defined as $\beta_{20–45\,\text{Hz}} - \beta_{1.5–8\,\text{Hz}}$ via log–log ordinary least squares.
- **Statistical Testing & Multiple-Comparison Control:** All inferential hypothesis tests are performed at the **independent subject level** ($N=9$, $N=30$, $N=78$, $N=69$, or $N=36$) using two-sided paired $t$-tests and Wilcoxon signed-rank tests (no epoch-pooled $p$-values are used for significance claims). Across the 15 primary ML audit comparisons in Section 4, we report nominal $p_t$, nominal Wilcoxon $p_W$, and step-down **Holm–Bonferroni family-wise adjusted $p_{\text{Holm}}$** computed in [`generate_audit_figures.py`](generate_audit_figures.py).

---

## 3. Empirical Spectral Findings Across 105,132 Unique Epochs

![Biophysical Signatures Across 105,132 Epochs](figures/fig1_biophysical_signatures.png)

Across both datasets, single-epoch and subject-level `specparam` fits achieved **`0` failures (`0 / 5,184` in MI; `0 / 99,948` in Sleep-EDF)**:

1. **Consistent Within-Subject Sleep Steepening (`Sleep-EDF`, $N=78$, `99,948` Epochs):** Broadband $\beta$ rose monotonically across NREM stages (`W: 1.050 → N1: 1.527 → N2: 2.150 → N3: 2.598`, dropping in `REM: 1.735`, Fig. 1A; descriptive pooled epoch-level NREM Spearman $\rho_\beta = +0.798$, causal wake-anchored $\rho_{\Delta\beta} = +0.757$ across temporally correlated epochs). At the independent subject level, among the `69/78` subjects who entered Stage N3, **all `69/69` subjects (`100%`)** showed positive `N3 − W` steepening (mean $+1.405 \pm 0.315$, one-sample $t(68) = 37.03$, $p_t = 8.4 \times 10^{-47}$, Wilcoxon $p_W = 5.2 \times 10^{-13}$).
2. **Montage-, EMG-, and State-Dependent Sub-Band Gradient (No Universal Constant Band):** Comparing all available cohorts transparently exposes massive heterogeneity in high-minus-low sub-band gradient (Fig. 1B, Table 1):
   - **`Sleep-EDF` Wake (`33,543` epochs, 2 bipolar ch):** **`-1.322`** (strongly negative, driven by tonic high-frequency scalp/frontal EMG flattening the `20–45 Hz` band) and **`N3`**: **`-0.933`** (steep `1.5–8 Hz` delta power); near zero in **`N2`** (`-0.113`); positive in **`N1`** (`+0.368`) and **`REM`** (`+0.459`, where muscular atonia removes scalp EMG while cortical desynchronization flattens low frequencies).
   - **`BNCI2014001` Motor Imagery (`5,184` trials, 22 ch, OLS `20–45` vs. `1.5–8 Hz`):** median broadband $\beta = 1.467$ (median $R^2 = 0.9733$), median sub-band gradient **`+2.273`**.
   - **Prior resting-state cohorts (different montages/methods):** `LEMON` ($N=195$, 383 recordings, IRASA $\gamma - \delta$; `analysis_lemon_full.py`) averaged **`+4.82 ± 0.76`**, whereas resting `TDBRAIN` showed `~+1.15` ($\delta \to \beta$).
   - **Takeaway:** Sub-band gradient does **not** fall into a single universal fixed tissue-filter band across datasets; instead, it reflects an interaction between recording montage, muscle contamination, estimator band edges, and arousal state.
3. **Lifespan Flattening of Static Waking $\hat{\beta}_{\text{wake}}$ (`Ages 25–101`):** Estimating each subject's label-free static waking baseline via `specparam` on the median PSD of their flattest 10% epochs yielded a significant negative rank correlation across the $N=78$ independent subjects (**$\rho = -0.4067$, $p = 2.20 \times 10^{-4}$**; Young `<65` mean `0.834` vs. Elderly `≥65` mean `0.520`, Fig. 1C).

| AASM Stage | Epochs ($N=78$) | $\beta$ (Mean $\pm$ SD) | Causal $\Delta\beta$ vs Wake | Sub-Band Gradient ($\beta_{20–45}-\beta_{1.5–8}$) | Median $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **W** | 33,543 | `1.050 ± 0.479` | `+0.123` | `-1.322` | `0.866` |
| **N1** | 10,875 | `1.527 ± 0.495` | `+0.604` | `+0.368` | `0.965` |
| **N2** | 36,362 | `2.150 ± 0.389` | `+1.221` | `-0.113` | `0.982` |
| **N3** | 6,517 | `2.598 ± 0.381` | `+1.575` | `-0.933` | `0.986` |
| **REM** | 12,651 | `1.735 ± 0.335` | `+0.777` | `+0.459` | `0.972` |

---

## 4. Six-Run Downstream ML Empirical Audit

![Six-Run Cross-Subject ML Audit Forest Plot](figures/fig2_ml_audit_forest.png)

We evaluated three integration families in sequence across escalating sample sizes ($N=9 \to 30 \to 78$) with matched null controls. All 15 primary paired comparisons are summarized in Fig. 2A and [`audit_stats_verified.json`](audit_stats_verified.json); key contrasts are tabulated below with both nominal ($p_t$, $p_W$) and 15-test Holm–Bonferroni adjusted ($p_{\text{Holm}}$) significance:

| Run | Intervention Family | Dataset ($N$) & Backbone | Key Comparison | $\Delta$ Score (Wins) | Paired $t$ ($p_t$) | Wilcoxon $p_W$ | 15-Test $p_{\text{Holm}}$ | Outcome |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **#1** | Late FiLM / Whiten | `BNCI2014001` ($N=9$), Frozen `CBraMod` | `FiLM_Full` vs `Base` | `+0.0033` (`7/9`) | `+0.723` (`0.4900`) | `0.3438` | `1.000` | Null (frozen FM near `0.25` chance) |
| **#2** | Late FiLM | `BNCI2014001` ($N=9$), `EEGNet` | `FiLM` vs `Base` (`0.570`) | **`-0.0708` (`0/9`)** | `-3.877` (`0.0047`) | `0.0039` | `0.061` | Strong nominal harm (`0/9` subjects; `CBraMod_FT` halted after S01 canary `-0.085`) |
| **#3** | Subspace Erasure | `BNCI2014001` ($N=9$), `EEGNet` | `BioGRL` / `ApErase` | `-0.0049` / `-0.0106` | `0.6504` / `0.0381` | `0.5469` / `0.0352` | `1.000` / `0.381` | Null / n.s. after Holm (held-out $\beta$ Ridge $R^2 = -9.90$) |
| **#4** | Late FiLM (+Clock) | `Sleep-EDF` ($N=30$), `SleepCNN` / `CBraMod` | `FiLM_Rel` vs `Base` (`SleepCNN`) | `+0.0221` (`20/30`) | `+2.626` (`0.0136`) | `0.0262` | `0.150` | Nominal lift confounded by `night_progress` (`CBraMod` $p=0.5334$) |
| **#5** | Clock Ablation | `Sleep-EDF` ($N=78$), `SleepCNN` | `PureSpec` (no clock) vs `Base` | `-0.0091` (`30/78`) | `-1.147` (`0.2550`) | `0.0380` | `1.000` | No gain without clock (`RelFull` vs `PureSpec`: `+0.0193`, $p_t=0.0061$, $p_W=0.0014$, $p_{\text{Holm}}=0.074$) |
| **#6** | Input Inverse Filter (0 params) | `Sleep-EDF` Young `<65` → Elderly `≥65` ($N=36$), `SleepCNN` (5 seeds) | `SubjEq_TestOnly` / `TrainTest` vs `Raw` | **`-0.0648`** (`0/5` seeds; `10/36` subj) / **`-0.0494`** (`0/5` seeds; `3/36` subj) | `-4.706` (`3.9e-5`) / `-6.861` (`5.8e-8`) | `6.1e-5` / `3.1e-8` | **`0.0005`** / **`8.7e-7`** | **Harmful after Holm** (`TestOnly` ≈ `ShuffledCtrl`, $p=0.9206$) |

*Statistical notes:*
1. **Family-wise error control:** Across all 15 primary ML audit comparisons, **zero positive interventions** reach significance under 15-test Holm–Bonferroni correction ($p_{\text{Holm}} < 0.05$). Only Run #6's two bounded static-equalization arms (`SubjEq_TestOnly` and `SubjEq_TrainTest`) remain statistically significant after Holm adjustment—both negative.
2. **Parametric vs. non-parametric disagreement in Run #5:** On `PureSpec vs Base` ($N=78$), mean difference (`-0.0091`) is non-significant by paired $t$-test ($p_t = 0.2550$, $p_{\text{Holm}} = 1.000$) while nominal Wilcoxon yields $p_W = 0.0380$ ($p_{W,\text{Holm}} = 0.342$), reflecting outlier skew (`30/78` subject wins alongside a few large individual gains). On `RelFull vs PureSpec`, paired $t$ is nominal ($p_t = 0.0061$, $p_{\text{Holm}} = 0.074$) while Wilcoxon survives 15-test Holm ($p_W = 0.0014$, $p_{W,\text{Holm}} = 0.018$).
3. **Run #6 unit of analysis:** Seed win counts (`0/5` seeds) summarize cohort-level means across 5 random initializations, whereas all paired $t$-tests ($df = 35$) and Wilcoxon tests are computed across the **$N=36$ held-out elderly subjects** using each subject's 5-seed mean Macro-F1.

---

## 5. Mechanistic Interpretation (Scoped to Tested Architectures)

Four observations help explain why external aperiodic interventions failed to improve cross-subject decoding on `EEGNet`, frozen `CBraMod`, and single-epoch `SleepCNN`:

1. **Inference-Time Reliance of Raw-Trained `SleepCNN` on Broadband $1/f$ Slope:** When we equalized each elderly test epoch's slope to $\beta_{\text{ref}}$ at test time (**`EpochWhiten_Ctrl`**, evaluated *test-only* on `Raw_Base` weights in Run #6 without retraining from scratch), elderly Macro-F1 fell from **`0.5794` to `0.2393`** (near `0.20` 5-class chance; Fig. 2B). Because this is an out-of-distribution test-time ablation, it does **not** imply that a CNN trained from scratch on epoch-whitened waveforms would fail to learn narrowband oscillatory cues—but it does show that standard raw-trained waveform CNNs already rely heavily on broadband spectral slope during inference, leaving little unused information for external scalar FiLM adapters.
2. **Small-$N$ Subject-Identity Shortcut (Runs #2–#3):** In `BNCI2014001` (`8` training subjects/fold), within-session $\beta$ is nearly static, so feeding subject-level aperiodic vectors into `EEGNet`'s FiLM layer degraded every unseen test subject (`0/9` wins, `-7.08%`, nominal $p_t = 0.0047$, $p_{\text{Holm}} = 0.061$). Conversely, per-trial z-scoring plus BatchNorm already prevented linear recovery of held-out subject $\beta$ from `EEGNet_Base` embeddings (held-out Ridge $R^2 = -9.90$), explaining why adversarial (`BioGRL`) or orthogonal erasure offered no lift.
3. **Circadian Clock Confound in Auxiliary Conditioning (Runs #4–#5):** Run #4's nominal `+2.21%` lift (`p_t = 0.0136`, $p_{\text{Holm}} = 0.150$) used a feature set containing `night_progress`. Removing `night_progress` at $N=78$ (Run #5) eliminated the gain (`PureSpec` vs. `Base`: `-0.91%`, $p_t = 0.2550$), while adding `night_progress` back (`RelFull` vs. `PureSpec`: `+1.93%`, `53/78` wins, $p_W = 0.0014$) indicated that elapsed sleep-cycle timing—not standalone spectral scalars—drove the Run #4 signal.
4. **Age-Related $\beta$ Flattening Reflects More Than Static Skull Attenuation (Run #6):** Although bounded frequency-domain equalization $H_{\text{eq}}(f)$ (`±8 dB`, $f_0 = 8\text{ Hz}$) reduced static cross-subject $\text{SD}(\hat{\beta}_{\text{wake}})$ by `95.4%` (`0.3405 → 0.0157`) while preserving within-night $\Delta\beta_{\text{N3}-\text{W}}$ (`+1.4048 → +1.4049`), steepening elderly spectra (`0.520 → 0.849`) inflated `1.5–8 Hz` delta/theta power during elderly Wake and REM epochs. As a result, subject-matched equalization performed no differently from applying a randomly shuffled wrong-subject filter (`SubjEq_TestOnly 0.5147` vs. `SubjEq_ShuffledCtrl 0.5164`, $p_t = 0.9206$) across `±6`, `±8`, and `±10 dB` gain caps.

---

## 6. Limitations & Practical Scope

- **Scope of tested architectures & cohorts:** Findings are bounded to single-epoch `SleepCNN` (2 bipolar channels, no multi-epoch `BiLSTM`/Transformer sequence context), scratch `EEGNet` on a small-$N$ (`N=9`) motor-imagery dataset, and frozen `CBraMod` (`CBraMod` end-to-end fine-tuning was stopped after a 1-subject `S01` canary to conserve GPU budget). Results should not be over-generalized to multi-epoch sequence sleep models or large-$N$ ($N \ge 100$) motor-imagery foundation models without direct testing.
- **Test-only whitening caveat:** Run #6's `EpochWhiten_Ctrl` evaluated raw-trained weights on whitened test inputs and was not retrained from scratch.
- **Practical takeaway:** Before claiming downstream decoding improvements from external aperiodic conditioning, erasure, or static slope equalization, evaluations should include **row-permuted**, **clock-only**, and **shuffled-donor** control arms alongside family-wise error control. Meanwhile, broadband $\beta$ and strictly causal waking-baseline-referenced $\Delta\beta$ remain well-replicated, low-compute physiological biomarkers (`69/69` subjects showing `N3 − W` steepening; `< 0.5 ms/window` via peak-excluded OLS in [`aperiodic_monitor/`](../aperiodic_monitor/)).

---

## References

- Donoghue, T., Haller, M., Peterson, E. J., Varma, P., Sebastian, P., Gao, R., Noto, T., Lara, A. H., Wallis, J. D., Knight, R. T., Shestyuk, A., & Voytek, B. (2020). Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience*, 23(12), 1655–1665.
- Gao, R., Peterson, E. J., & Voytek, B. (2017). Inferring synaptic excitation/inhibition balance from field potentials. *NeuroImage*, 158, 70–78.
- Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering*, 47(9), 1185–1194.
- Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
- Lendner, J. D., Helfrich, R. F., Mander, B. A., Romundstad, L., Lin, J. J., Walker, M. P., Larsson, P. G., & Knight, R. T. (2020). An electrophysiological marker of arousal level in humans. *eLife*, 9, e55092.
- McCormick, D. A., Connors, B. W., Lighthall, J. W., & Prince, D. A. (1985). Comparative electrophysiology of pyramidal and sparsely spiny stellate neurons of the neocortex. *Journal of Neurophysiology*, 54(4), 782–806.
- Nunez, P. L., & Srinivasan, R. (2006). *Electric Fields of the Brain: The Neurophysics of EEG* (2nd ed.). Oxford University Press.
- Parwez, S. M. (2026). *EEG Aperiodic Empirical Audit and Real-Time Causal Monitor (Code & Verified Artifacts)*. Zenodo. https://doi.org/10.5281/zenodo.18646631
- Tangermann, M., Müller, K.-R., Aertsen, A., Birbaumer, N., Braun, C., Brunner, C., Leeb, R., Mehring, C., Miller, K. J., Müller-Putz, G. R., Nolte, G., Pfurtscheller, G., Preissl, H., Schalk, G., Schlögl, A., Vidaurre, C., Waldert, S., & Blankertz, B. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55.
- Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding. *International Conference on Learning Representations (ICLR 2025)*.
