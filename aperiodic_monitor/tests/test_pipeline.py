"""Unit & integration tests for aperiodic_monitor (stdlib unittest)."""

from __future__ import annotations

import json
from pathlib import Path
import time
import unittest
import numpy as np
from scipy.stats import spearmanr

from aperiodic_monitor import (
    BrainFlowSource,
    CausalBaselineTracker,
    FastAperiodicEstimator,
    SleepEDFReplaySource,
    SyntheticDriftSource,
)
from aperiodic_monitor.cli import main as cli_main
from aperiodic_monitor.server import LiveMonitorState

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_NPZ = REPO_ROOT / "sprint_outputs" / "demo_night_eeg_d8820cb5.npz"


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

    def test_causal_baseline_has_zero_future_leakage_and_gates_artifacts(self):
        est = FastAperiodicEstimator(sfreq=200.0, welch_sec=4.0)
        rng = np.random.RandomState(7)

        # Prefix of 12 waking windows followed by two distinct futures
        prefix = [
            SyntheticDriftSource._synth_window(1.1, 200.0, 2, 1600, rng)
            for _ in range(12)
        ]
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

        # Massive movement spike must be flagged as artifact and must NOT corrupt baseline
        tr = CausalBaselineTracker(wake_quantile=0.15, warmup_windows=5)
        snaps = [tr.update(est.estimate(w, timestamp=i)) for i, w in enumerate(prefix)]
        base_before = snaps[-1].beta_baseline
        spike = np.ones((2, 1600), dtype=np.float32) * 1000.0
        spike[:, ::2] = -1000.0
        art_snap = tr.update(est.estimate(spike, timestamp=99.0))
        self.assertTrue(art_snap.artifact_flag)
        self.assertEqual(art_snap.state_label, "Artifact")
        self.assertAlmostEqual(art_snap.beta_baseline, base_before, places=10)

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
        json.dumps(payload)  # Must be JSON serializable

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


if __name__ == "__main__":
    unittest.main()
