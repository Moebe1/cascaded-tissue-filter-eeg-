"""Unit & integration tests for aperiodic_monitor (stdlib unittest)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
from scipy.stats import spearmanr

from aperiodic_monitor import (
    BrainFlowSource,
    CausalBaselineTracker,
    FastAperiodicEstimator,
    InteractiveWorkbench,
    SleepEDFReplaySource,
    SyntheticDriftSource,
    export_standalone_demo,
)
from aperiodic_monitor.cli import main as cli_main
from aperiodic_monitor.server import LiveMonitorState

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_NPZ = REPO_ROOT / "sprint_outputs" / "demo_night_eeg_d8820cb5.npz"
DEMO_TRAJ_CSV = REPO_ROOT / "sprint_outputs" / "demo_night_trajectory_d8820cb5.csv"


class TestAperiodicMonitor(unittest.TestCase):
    def test_estimator_recovers_1f_slope_and_ignores_alpha_peak(self):
        est = FastAperiodicEstimator(sfreq=200.0, welch_sec=4.0)
        rng = np.random.RandomState(123)
        for target_beta in (1.0, 1.6, 2.4):
            win = SyntheticDriftSource._synth_window(
                beta=target_beta, sfreq=200.0, n_channels=2, n_samples=6000, rng=rng, alpha_amp=12.0
            )
            res = est.estimate(win, timestamp=1.0)
            self.assertFalse(res.artifact_flag)
            self.assertGreater(res.r2, 0.90)
            self.assertAlmostEqual(res.beta, target_beta, delta=0.12)

    def test_estimate_with_details_and_peak_exclusion_toggle(self):
        est = FastAperiodicEstimator(sfreq=200.0, welch_sec=4.0)
        rng = np.random.RandomState(99)
        win = SyntheticDriftSource._synth_window(
            beta=1.30, sfreq=200.0, n_channels=2, n_samples=4000, rng=rng, alpha_amp=35.0, alpha_freq=10.0
        )
        res_clean, det_clean = est.estimate_with_details(win, timestamp=2.0, exclude_peaks=True)
        res_naive, det_naive = est.estimate_with_details(win, timestamp=2.0, exclude_peaks=False)
        self.assertAlmostEqual(res_clean.beta, 1.30, delta=0.14)
        self.assertGreater(res_clean.r2, res_naive.r2)
        self.assertGreater(len(det_clean["freqs"]), 20)
        self.assertEqual(len(det_clean["freqs"]), len(det_clean["log_psd"]))
        self.assertGreater(len(det_clean["waveform"]), 32)
        self.assertTrue(det_clean["exclude_peaks"])
        self.assertFalse(det_naive["exclude_peaks"])

    def test_lowpass_cutoff_produces_positive_subband_gradient(self):
        est = FastAperiodicEstimator(sfreq=200.0, welch_sec=4.0)
        rng = np.random.RandomState(17)
        win_flat = SyntheticDriftSource._synth_window(
            beta=1.30, sfreq=200.0, n_channels=2, n_samples=6000, rng=rng, lowpass_cutoff_hz=0.0
        )
        win_lp = SyntheticDriftSource._synth_window(
            beta=1.30, sfreq=200.0, n_channels=2, n_samples=6000, rng=rng, lowpass_cutoff_hz=12.0
        )
        g_flat = est.estimate(win_flat).subband_gradient
        g_lp = est.estimate(win_lp).subband_gradient
        self.assertGreater(g_lp - g_flat, 0.4)

    def test_causal_baseline_has_zero_future_leakage_and_gates_artifacts(self):
        est = FastAperiodicEstimator(sfreq=200.0, welch_sec=4.0)
        rng = np.random.RandomState(7)

        prefix = [SyntheticDriftSource._synth_window(1.1, 200.0, 2, 1600, rng) for _ in range(12)]
        future_a = [SyntheticDriftSource._synth_window(2.6, 200.0, 2, 1600, rng) for _ in range(10)]
        future_b = [SyntheticDriftSource._synth_window(0.7, 200.0, 2, 1600, rng) for _ in range(10)]

        def run_seq(seq):
            tr = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
            return [tr.update(est.estimate(w, timestamp=i * 4.0)) for i, w in enumerate(seq)]

        out_a = run_seq(prefix + future_a)
        out_b = run_seq(prefix + future_b)
        for sa, sb in zip(out_a[:12], out_b[:12]):
            self.assertAlmostEqual(sa.delta_beta, sb.delta_beta, places=10)
            self.assertAlmostEqual(sa.beta_baseline, sb.beta_baseline, places=10)

        tr = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
        snaps = [tr.update(est.estimate(w, timestamp=i)) for i, w in enumerate(prefix)]
        base_before = snaps[-1].beta_baseline
        spike = np.ones((2, 1600), dtype=np.float32) * 1000.0
        spike[:, ::2] = -1000.0
        art_snap = tr.update(est.estimate(spike, timestamp=99.0))
        self.assertTrue(art_snap.artifact_flag)
        self.assertEqual(art_snap.state_label, "Artifact")
        self.assertAlmostEqual(art_snap.beta_baseline, base_before, places=10)

        # Moderate-amplitude broadband EMG jaw clench (<500 uV) must also be gated by max_emg_ratio
        emg_burst = SyntheticDriftSource._synth_window(
            beta=1.2, sfreq=200.0, n_channels=2, n_samples=1600, rng=rng, emg_amp=28.0
        )
        emg_est = est.estimate(emg_burst, timestamp=103.0)
        self.assertLess(emg_est.peak_to_peak_uv, 500.0)
        self.assertGreater(emg_est.emg_ratio, 0.35)
        emg_snap = tr.update(emg_est)
        self.assertTrue(emg_snap.artifact_flag)
        self.assertEqual(emg_snap.state_label, "Artifact")
        self.assertAlmostEqual(emg_snap.beta_baseline, base_before, places=10)

    def test_default_welch_averaging_and_long_stream_baseline_locking(self):
        # Default welch_sec=2.0 averages overlapping sub-segments on 4.0s live windows
        est = FastAperiodicEstimator(sfreq=200.0)
        self.assertEqual(est.welch_sec, 2.0)
        rng = np.random.RandomState(42)
        win = SyntheticDriftSource._synth_window(beta=1.1, sfreq=200.0, n_channels=2, n_samples=800, rng=rng)
        res = est.estimate(win, timestamp=4.0)
        self.assertFalse(res.artifact_flag)
        self.assertGreater(res.r2, 0.70)

        # Default max_history=None must NOT evict initial waking windows after >1200 steps
        from aperiodic_monitor.estimator import SpectralEstimate
        tr_expand = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
        for i in range(400):
            tr_expand.update(SpectralEstimate(i, 1.0, 0.0, 0.0, 0.9, 0.05, 40.0, False))
        for i in range(400, 1800):
            s_exp = tr_expand.update(SpectralEstimate(i, 1.8, 0.0, 0.0, 0.9, 0.05, 40.0, False))
        # 400 / 1800 = 22.2% alert -> 15th percentile stays pinned at 1.0 (rolling 1200 would evict all 400 -> 1.8)
        self.assertAlmostEqual(s_exp.beta_baseline, 1.0, places=6)

        # Locked initial calibration freezes beta_baseline even under >90% prolonged drowsiness
        tr_lock = CausalBaselineTracker(
            wake_quantile=0.15, warmup_windows=5, lock_baseline_after=20, operating_mode="vigilance"
        )
        for i in range(20):
            s_cal = tr_lock.update(SpectralEstimate(i, 1.0, 0.0, 0.0, 0.9, 0.05, 40.0, False))
        self.assertTrue(s_cal.baseline_locked)
        self.assertEqual(s_cal.state_label, "Alert")
        for i in range(20, 500):
            s_drow = tr_lock.update(SpectralEstimate(i, 1.30, 0.0, 0.0, 0.9, 0.05, 40.0, False))
        self.assertTrue(s_drow.baseline_locked)
        self.assertAlmostEqual(s_drow.beta_baseline, 1.0, places=6)
        self.assertEqual(s_drow.state_label, "Drowsy / Lapse Risk")

    def test_brainflow_board_resolution_and_missing_dep_message(self):
        self.assertEqual(BrainFlowSource._resolve_board_id("muse_2"), 38)
        self.assertEqual(BrainFlowSource._resolve_board_id("cyton"), 0)
        self.assertEqual(BrainFlowSource._resolve_board_id("synthetic"), -1)
        with self.assertRaises(ValueError):
            BrainFlowSource._resolve_board_id("nonexistent_headband")

    def test_live_monitor_state_payload(self):
        st = LiveMonitorState(source_label="unit-test", history_len=5)
        for i in range(8):
            st.push({"beta": 1.0 + 0.1 * i})
        payload = st.to_payload()
        self.assertEqual(payload["windows_processed"], 8)
        self.assertEqual(len(payload["history"]), 5)
        self.assertAlmostEqual(payload["latest"]["beta"], 1.7)
        json.dumps(payload, allow_nan=False)

    def test_interactive_workbench_sandbox_and_controls(self):
        wb = InteractiveWorkbench(replay_source=None, initial_mode="sandbox")
        p0 = wb.to_payload()
        json.dumps(p0, allow_nan=False)
        self.assertEqual(p0["mode"], "sandbox")
        self.assertGreater(len(p0["waveform"]), 32)
        self.assertIsNotNone(p0["spectrum"])

        # Trigger jaw clench / spike artifact and verify strict JSON + artifact flag
        p1 = wb.apply_control({"playing": False, "preset": "jaw_clench", "inject_spike": True})
        json.dumps(p1, allow_nan=False)
        self.assertTrue(p1["latest"]["artifact_flag"])

        csv_txt = wb.export_csv()
        self.assertIn("delta_beta_smooth", csv_txt.splitlines()[0])
        self.assertGreater(len(csv_txt.splitlines()), 5)

    def test_cli_demo_executes_cleanly(self):
        rc = cli_main(["demo", "--windows", "20", "--print-every", "10"])
        self.assertEqual(rc, 0)

    @unittest.skipUnless(DEMO_NPZ.exists(), "demo_night_eeg_d8820cb5.npz not present")
    def test_real_sleepedf_replay_throughput_and_correlation(self):
        src = SleepEDFReplaySource(DEMO_NPZ, sfreq=100.0, epoch_sec=30.0)
        est = FastAperiodicEstimator(sfreq=100.0, welch_sec=4.0)
        tr = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)

        t0 = time.perf_counter()
        snaps = []
        y_ids = []
        for ch in src.stream():
            snaps.append(tr.update(est.estimate(ch.data_uv, timestamp=ch.timestamp)))
            y_ids.append(ch.true_stage_id)
        ms_per_epoch = (time.perf_counter() - t0) * 1000.0 / len(snaps)

        self.assertEqual(len(snaps), 972)
        self.assertLess(ms_per_epoch, 5.0, f"Too slow: {ms_per_epoch:.2f} ms/epoch")

        y_arr = np.array(y_ids)
        db_arr = np.array([s.delta_beta_smooth for s in snaps])
        m_nrem = (y_arr >= 0) & (y_arr <= 3) & np.isfinite(db_arr)
        rho, pval = spearmanr(y_arr[m_nrem], db_arr[m_nrem])
        self.assertGreater(rho, 0.65, f"Expected strong NREM correlation on real night, got rho={rho:.3f}")
        self.assertLess(pval, 1e-20)

    @unittest.skipUnless(DEMO_NPZ.exists() and DEMO_TRAJ_CSV.exists(), "demo_night artifacts not present")
    def test_fast_estimator_parity_with_specparam_on_real_night(self):
        import csv
        from scipy.stats import pearsonr

        with DEMO_TRAJ_CSV.open("r", encoding="utf-8") as f:
            sp_betas = np.array([float(r["beta"]) for r in csv.DictReader(f)], dtype=np.float64)
        src = SleepEDFReplaySource(DEMO_NPZ, sfreq=100.0, epoch_sec=30.0)
        est = FastAperiodicEstimator(sfreq=100.0, welch_sec=4.0)
        fast_betas = np.array([est.estimate(ch.data_uv, timestamp=ch.timestamp).beta for ch in src.stream()], dtype=np.float64)
        self.assertEqual(len(fast_betas), len(sp_betas))
        r_p, _ = pearsonr(sp_betas, fast_betas)
        r_s, _ = spearmanr(sp_betas, fast_betas)
        mae = float(np.mean(np.abs(fast_betas - sp_betas)))
        self.assertGreater(r_p, 0.95)
        self.assertGreater(r_s, 0.95)
        self.assertLess(mae, 0.15)

    @unittest.skipUnless(DEMO_NPZ.exists(), "demo_night_eeg_d8820cb5.npz not present")
    def test_workbench_replay_scrub_and_standalone_export(self):
        src = SleepEDFReplaySource(DEMO_NPZ, sfreq=100.0, epoch_sec=30.0)
        wb = InteractiveWorkbench(replay_source=src, initial_mode="replay")
        p_n3 = wb.apply_control({"jump_stage": "N3", "playing": False})
        json.dumps(p_n3, allow_nan=False)
        self.assertEqual(p_n3["latest"]["true_label"], "N3")
        self.assertGreater(p_n3["latest"]["delta_beta_smooth"], 0.8)

        p_end = wb.apply_control({"seek_epoch": 971})
        self.assertIsNotNone(p_end["live_spearman_rho"])
        self.assertGreater(p_end["live_spearman_rho"], 0.70)

        with tempfile.TemporaryDirectory() as td:
            out_html = export_standalone_demo(Path(td) / "demo.html", npz_path=DEMO_NPZ)
            txt = out_html.read_text(encoding="utf-8")
            self.assertIn("window.__APERIODIC_DEMO_DATA__", txt)
            self.assertNotIn("/* __DEMO_DATA_INJECTION__ */", txt)
            self.assertGreater(len(txt), 100_000)


if __name__ == "__main__":
    unittest.main()
