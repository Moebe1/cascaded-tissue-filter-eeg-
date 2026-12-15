# When Biophysical Spectral Structure Does (and Does Not) Help Deep EEG Decoders: A 6-Run Empirical Audit Across 105,132 Epochs

**Author:** Syed Mohsin Parwez  
**Code & Reproducible Artifacts:** [`sprint_outputs/`](../sprint_outputs/) · [`generate_audit_figures.py`](generate_audit_figures.py) · [`audit_stats_verified.json`](audit_stats_verified.json)

---

## Abstract

Broadband aperiodic ($1/f^\beta$) activity in scalp electroencephalography (EEG) reflects a combination of cortical excitation–inhibition (E:I) synaptic dynamics and passive biophysical low-pass filtering through neuronal membranes and cranial tissue. A recurring hypothesis in neural engineering is that explicitly extracting aperiodic parameters ($\beta$, offset, and high-vs-low sub-band curvature) to condition, erase, or normalize deep EEG decoders should improve cross-subject generalization. Here we present a disciplined 6-run empirical audit spanning **105,132 unique EEG epochs** across motor imagery (`BNCI2014001`, $N=9$, `5,184` trials) and full-cohort whole-night sleep (`Sleep-EDF Cassette`, $N=78$, ages `25–101`, `99,948` 30-second epochs). Every biophysical spectral signature replicated with **0 failed spectral parameterizations (`0.00%`)**: motor imagery showed a positive cascade sub-band gradient (`+2.273`, inside the two-pole membrane-and-skull prediction band of `+1.91` to `+3.40`; Parwez, 2026[^1]), sleep depth steepened $\beta$ monotonically across NREM stages ($\rho_\beta = +0.798$, $p < 10^{-300}$) accompanied by a striking **state-dependent sign flip in the sub-band gradient** (`W: -1.32 → N1: +0.37 → N2: -0.11 → N3: -0.93 → REM: +0.46`), and static waking $\beta_{\text{wake}}$ flattened significantly across the human lifespan ($\rho = -0.407$, $p = 2.2 \times 10^{-4}$). Yet across **all three downstream ML intervention families**—late-layer FiLM conditioning, adversarial/orthogonal subspace erasure, and zero-parameter bounded frequency-domain inverse equalization under chronological age shift (`Young < 65 → Elderly ≥ 65`)—none outperformed standard raw-waveform convolutional encoders once subject identity and circadian clock progress were controlled (`EEGNet` FiLM: `-7.08%`, $p=0.0047$; `SleepCNN` `PureSpec` without clock: `-0.91%`, $p=0.2550$; zero-parameter inverse equalization `TestOnly`: `-6.48%`, `TrainTest`: `-4.94%`, `0/5` seeds, paired $t$-tests across $N=36$ elderly subjects $p < 0.0001$). Conversely, stripping single-epoch $1/f$ slope at test time collapsed a raw-trained `SleepCNN` to near-chance (`0.5794 → 0.2393`). Together, these results delineate a clear boundary: broadband aperiodic geometry is a robust, physiologically informative biomarker, but end-to-end convolutional EEG decoders already exploit raw spectral tilt directly, making external scalar conditioning or static slope equalization harmful or redundant.

---

## 1. Introduction: Biophysical Structure vs. Decoding Utility

Scalp EEG power spectral densities follow an approximate power law $P(f) \propto f^{-\beta}$ modulated by narrowband oscillations. Under standard biophysical models of volume conduction and synaptic integration, the observed scalp spectrum arises from cortical synaptic currents (whose exponent tracks regional excitation–inhibition balance; Gao et al., 2017; Lendner et al., 2020) passed through cascaded low-pass tissue stages—principally the neuronal membrane RC filter ($\tau_m \approx 20\text{ ms}$, $f_{c1} \approx 8\text{ Hz}$; McCormick et al., 1985) and skull spatial-temporal low-pass attenuation ($f_{c2} \approx 15\text{ Hz}$; Nunez & Srinivasan, 2006). Because two cascaded poles steepen power decay progressively from low (`1.5–8 Hz`) to high (`20–45 Hz`) frequencies, this framework predicts a **positive high-minus-low sub-band gradient** ($\beta_{\text{high}} - \beta_{\text{low}} \in [+1.91, +3.40]$; Parwez, 2026[^1]) in awake resting/task EEG, alongside systematic steepening of $\beta$ during NREM slow-wave sleep and flattening with chronological aging.

In machine learning for EEG, inter-subject variability in baseline $1/f$ slope is frequently treated as nuisance variance—or conversely as an auxiliary conditioning signal that foundation models and convolutional networks might benefit from receiving explicitly. Whether external aperiodic conditioning, subspace erasure, or frequency-domain inverse equalization actually improves out-of-subject decoding, however, is rarely tested against strict null controls (row-permuted features, clock-only ablations, shuffled donor filters, and chronological domain shift). This note reports a 6-run systematic audit designed to close that gap.

---

## 2. Datasets & Spectral Methodology

- **Motor Imagery (`BNCI2014001`, Runs #1–#3; Tangermann et al., 2012):** 9 healthy subjects, 4 classes, 22 EEG channels, `5,184` trials (`4.0 s`), evaluated via strict 9-fold Leave-One-Subject-Out (LOSO) cross-validation (Balanced Accuracy, chance `0.250`) using frozen `CBraMod` (Wang et al., 2025) and scratch-trained `EEGNet` (Lawhern et al., 2018).
- **Whole-Night Sleep (`Sleep-EDF Cassette`, Runs #4–#6; Kemp et al., 2000):** Full cohort of `78` healthy subjects aged `25–101` years (`SC-subjects.xls`; 1 night/subject, `rec=1` preferred with `rec=2` fallback), `EEG Fpz-Cz` & `EEG Pz-Oz` (`0.5–45 Hz`, `100 Hz`), standard $\pm 30\text{ min}$ sleep-window cropping yielding **`99,948` 30-second epochs** across 5 AASM stages (`W, N1, N2, N3, REM`). Evaluated via 5-fold Subject-GroupKFold (Runs #4–#5) and zero-shot chronological age shift (`Young < 65`, $n=42$ → `Elderly ≥ 65`, $n=36$, 5 random seeds; Run #6) using Macro-F1, Balanced Accuracy, and Cohen's $\kappa$.
- **Aperiodic Parameterization:** Welch PSD (`nperseg=400`, 50% overlap, median across channels) fitted with `specparam` (Donoghue et al., 2020; `aperiodic_mode="fixed"`, `1.5–45 Hz`, `max_n_peaks=5`, `min_peak_height=0.1`, `peak_width_limits=[1.0, 12.0]`). Sub-band gradient was defined as $\beta_{20–45\,\text{Hz}} - \beta_{1.5–8\,\text{Hz}}$ via log–log ordinary least squares.
- **Statistical Testing:** All primary comparisons use subject-level paired two-sided $t$-tests and Wilcoxon signed-rank tests across unseen test subjects (`N=9`, `N=30`, `N=78`, or `N=36`).

---

## 3. Biophysical Findings Across 105,132 Unique Epochs

![Biophysical Signatures Across 105,132 Epochs](figures/fig1_biophysical_signatures.png)

Across both cohorts, single-epoch and subject-level `specparam` fits achieved **`0` failures (`0 / 5,184` in MI; `0 / 99,948` in Sleep-EDF)**:

1. **Independent Motor-Imagery Replication of the Cascaded Sub-Band Gradient:** Across `5,184` `BNCI2014001` trials, median broadband $\beta = 1.467$ (median $R^2 = 0.9733$) and median high-minus-low sub-band gradient = **`+2.273`**, landing directly inside the analytical two-pole membrane-and-skull prediction band (`+1.91` to `+3.40`; Parwez, 2026[^1], Fig. 1B).
2. **State-Dependent Sub-Band Gradient Sign Flips Across Sleep (`N=78`, `99,948` Epochs):** While broadband $\beta$ replicated the known NREM steepening trajectory ($\rho_\beta = +0.7979$, causal wake-anchored $\rho_{\Delta\beta} = +0.7574$; `W: 1.050 → N1: 1.527 → N2: 2.150 → N3: 2.598 | REM: 1.735`, Fig. 1A), the **high-minus-low sub-band gradient inverted sign systematically across arousal states** (Table 1, Fig. 1B): strongly negative in `W` (`-1.322`, reflecting tonic high-frequency EMG flattening) and `N3` (`-0.933`, dominated by steep `1.5–8 Hz` delta slow waves), near zero in `N2` (`-0.113`), and positive in `N1` (`+0.368`) and `REM` (`+0.459`, where muscular atonia removes scalp EMG while cortical desynchronization flattens low frequencies).
3. **Lifespan Flattening of Static Waking $\beta_{\text{wake}}$ (`Ages 25–101`):** Estimating each subject's label-free static waking baseline via `specparam` on the median PSD of their flattest 10% epochs yielded a highly significant negative correlation with chronological age (**$\rho = -0.4067$, $p = 2.20 \times 10^{-4}$**; Young `<65` mean `0.834` vs Elderly `≥65` mean `0.520`, Fig. 1C).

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

We tested three distinct integration mechanisms in sequence, escalating dataset size ($N=9 \to 30 \to 78$) and adding strict control arms whenever an initial signal appeared:

| Run | Intervention Family | Dataset ($N$) & Backbone | Key Comparison | $\Delta$ Score (Wins) | Paired $t$ ($p$) | Wilcoxon $p$ | Outcome |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **#1** | Late FiLM / Whiten | `BNCI2014001` ($N=9$), Frozen `CBraMod` | `FiLM_Full` vs `Base` | `+0.0033` (`7/9`) | `+0.723` (`0.4900`) | `0.3594` | Null (frozen FM near `0.25` chance) |
| **#2** | Late FiLM | `BNCI2014001` ($N=9$), `EEGNet` | `FiLM` vs `Base` (`0.570`) | **`-0.0708` (`0/9`)** | `-3.877` (`0.0047`) | `0.0039` | Falsified (subject-identity trap) |
| **#3** | Subspace Erasure | `BNCI2014001` ($N=9$), `EEGNet` | `BioGRL` vs `Base` / `ApErase` vs `Probe` | `-0.0049` / `-0.0106` | `-0.471` (`0.6504`) / `-2.481` (`0.0381`) | `0.5469` / `0.0352` | Falsified (z-score+BN already invariant; held-out $\beta$ $R^2=-9.90$) |
| **#4** | Late FiLM (+Clock) | `Sleep-EDF` ($N=30$), `SleepCNN` / `CBraMod` | `FiLM_Rel` vs `Base` (`SleepCNN`) | **`+0.0221` (`20/30`)** | `+2.626` (`0.0136`) | `0.0262` | Confounded by `night_progress` (`CBraMod` n.s., $p=0.5334$) |
| **#5** | Late FiLM (Clock Ablation) | `Sleep-EDF` ($N=78$), `SleepCNN` | `PureSpec` (no clock) vs `Base` | `-0.0091` (`30/78`) | `-1.147` (`0.2550`) | `0.0380` | **Clock confound exposed** (`RelFull` vs `PureSpec`: `+0.0193`, $p=0.0061$) |
| **#6** | Input Inverse Filter (0 params) | `Sleep-EDF` Young `<65` → Elderly `≥65` ($N=36$), `SleepCNN` (5 seeds) | `SubjEq_TestOnly` / `TrainTest` vs `Raw` | **`-0.0648` (`0/5` seeds; `10/36` subj)** / **`-0.0494` (`0/5` seeds; `3/36` subj)** | `-4.706` / `-6.861` (`<0.0001`, $N=36$) | `0.0001` / `<0.0001` | Falsified (`TestOnly` ≈ `ShuffledCtrl`, $p=0.9206$) |

*Table note (Run #6):* Cohort-level seed win counts (`0/5` seeds) summarize performance across the 5 random initializations, whereas all paired $t$-tests ($df = 35$) and Wilcoxon signed-rank tests are computed across the **$N=36$ held-out elderly subjects** using each subject's 5-seed mean Macro-F1.

---

## 5. Mechanistic Explanation: Why External Aperiodic Interventions Failed

Four mutually consistent mechanisms explain why every external intervention underperformed raw waveform CNNs despite strong underlying biophysics:

1. **The Data Processing Inequality & Raw-CNN Reliance on $1/f$ Slope:** A 1D-CNN operating on raw `0.5–45 Hz` epochs already has lossless access to single-epoch spectral tilt. When we equalized each test epoch's slope to $\beta_{\text{ref}}$ at inference time (**`EpochWhiten_Ctrl`**, evaluated *test-only* on `Raw_Base` weights in Run #6), elderly Macro-F1 collapsed from **`0.5794 → 0.2393`** (near `0.20` chance; Fig. 2B). While a network trained from scratch on whitened inputs could partially re-adapt to narrowband oscillations, this test-time ablation proves that standard raw-trained sleep CNNs already lean heavily on broadband `1/f` geometry.
2. **Small-$N$ Subject-Identity Trap (Runs #2–#3):** In `BNCI2014001` ($8$ training subjects/fold), within-session $\beta$ barely changes, so conditioning on static $\beta$ creates an 8-point subject lookup shortcut that fails on the unseen 9th subject (`0/9` wins, $p=0.0047$). Conversely, per-trial z-scoring plus BatchNorm already strips cross-subject linear $\beta$ from `EEGNet` embeddings (held-out Ridge $R^2 = -9.90$), rendering GRL or orthogonal erasure counterproductive.
3. **Circadian Clock Confound in Auxiliary Conditioning (Runs #4–#5):** In Run #4 ($N=30$), `FiLM_Rel` included `night_progress` alongside $\Delta\beta$. Stripping `night_progress` across the full cohort ($N=78$, Run #5) dropped `PureSpec` below `Base` (`-0.0091`), while `RelFull` beat `PureSpec` significantly (`+0.0193`, `53/78`, $p=0.0061$; `RelFull` vs `Base` `+0.0102`, $p=0.0944$), showing that elapsed sleep-cycle phase—not standalone spectral scalars—accounted for the apparent Run #4 gain.
4. **Aging Flattening Is Partly Neural/EMG, Not Solely Static Skull Attenuation (Run #6):** Although bounded frequency-domain equalization $H_{\text{eq}}(f)$ (`±8 dB`, $f_0=8\text{ Hz}$) collapsed static cross-subject $\text{SD}(\hat{\beta}_{\text{wake}})$ by `95.4%` (`0.3405 → 0.0157`) while preserving within-night $\Delta\beta_{\text{N3}-\text{W}}$ (`+1.4048 → +1.4049`), steepening elderly nights (`0.520 → 0.849`) artificially boosted `1.5–8 Hz` delta/theta power during elderly Wake/REM epochs, degrading zero-shot Macro-F1 identically to a wrong-subject donor filter (`SubjEq_TestOnly 0.5147` vs `SubjEq_ShuffledCtrl 0.5164`, $p=0.9206$) across `±6`, `±8`, and `±10 dB` gain caps.

---

## 6. Practical Recommendations & Limitations

- **For EEG ML practitioners:** Avoid bolting external `specparam` FiLM adapters, static slope equalizers, or redundant aperiodic erasure onto z-scored waveform CNNs. Always include **row-permuted**, **clock-only**, and **shuffled-donor** control arms before attributing cross-subject lifts to biophysical auxiliary features.
- **For neurophysiology & real-time monitoring:** Broadband aperiodic exponent ($\beta$), causal waking-baseline shift ($\Delta\beta$), and state-dependent sub-band gradient ($\beta_{20–45} - \beta_{1.5–8}$) remain extraordinarily clean, interpretable, low-compute biomarkers (`0` failed fits across `105,132` epochs; `~1 ms/window` via peak-excluded OLS) suited to real-time vigilance and depth-of-consciousness monitoring rather than replacing raw CNN waveforms.
- **Limitations:** Run #6's `EpochWhiten_Ctrl` was evaluated test-only on raw-trained weights (not retrained from scratch); Sleep-EDF Cassette comprises two bipolar channels (`Fpz-Cz`, `Pz-Oz`), and single-epoch `SleepCNN` models omit multi-epoch sequence modeling (`BiLSTM`/Transformer hypnogram context).

---

## References

- Donoghue, T., Haller, M., Peterson, E. J., Varma, P., Sebastian, P., Gao, R., Noto, T., Lara, A. H., Wallis, J. D., Knight, R. T., Shestyuk, A., & Voytek, B. (2020). Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience*, 23(12), 1655–1665.
- Gao, R., Peterson, E. J., & Voytek, B. (2017). Inferring synaptic excitation/inhibition balance from field potentials. *NeuroImage*, 158, 70–78.
- Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Transactions on Biomedical Engineering*, 47(9), 1185–1194.
- Lawhern, V. J., Solon, A. J., Waytowich, N. R., Gordon, S. M., Hung, C. P., & Lance, B. J. (2018). EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces. *Journal of Neural Engineering*, 15(5), 056013.
- Lendner, J. D., Helfrich, R. F., Mander, B. A., Romundstad, L., Lin, J. J., Walker, M. P., Larsson, P. G., & Knight, R. T. (2020). An electrophysiological marker of arousal level in humans. *eLife*, 9, e55092.
- McCormick, D. A., Connors, B. W., Lighthall, J. W., & Prince, D. A. (1985). Comparative electrophysiology of pyramidal and sparsely spiny stellate neurons of the neocortex. *Journal of Neurophysiology*, 54(4), 782–806.
- Nunez, P. L., & Srinivasan, R. (2006). *Electric Fields of the Brain: The Neurophysics of EEG* (2nd ed.). Oxford University Press.
- Parwez, S. M. (2026). *Cascaded Tissue Filter Model of the EEG Aperiodic Spectrum: Analytical Transition-Regime Code Archive*. Zenodo. https://doi.org/10.5281/zenodo.18646632
- Tangermann, M., Müller, K.-R., Aertsen, A., Birbaumer, N., Braun, C., Brunner, C., Leeb, R., Mehring, C., Miller, K. J., Müller-Putz, G. R., Nolte, G., Pfurtscheller, G., Preissl, H., Schalk, G., Schlögl, A., Vidaurre, C., Waldert, S., & Blankertz, B. (2012). Review of the BCI Competition IV. *Frontiers in Neuroscience*, 6, 55.
- Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2025). CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding. *International Conference on Learning Representations (ICLR 2025)*.

[^1]: Passing a scale-free cortical power spectrum through two cascaded first-order low-pass tissue stages, $|H(f)|^2 = [1 + (f/f_{c1})^2]^{-1}[1 + (f/f_{c2})^2]^{-1}$, adds a frequency-dependent log–log slope steepening across physiological membrane ($f_{c1} \in [5, 16]\,\text{Hz}$, $\tau_m \in [10, 32]\,\text{ms}$; McCormick et al., 1985) and skull ($f_{c2} \in [10, 40]\,\text{Hz}$; Nunez & Srinivasan, 2006) cutoffs. Across those literature-constrained parameterizations, the analytical high-minus-low sub-band gradient spans `+1.91` to `+3.40` ([`cascade_transition_analysis.py`](../cascade_transition_analysis.py); Parwez, 2026), corresponding to `+2.15` to `+2.90` on the specific `20–45 Hz` minus `1.5–8 Hz` sub-band estimator used here.
