"""Causal waking-quantile baseline tracker and interpretable arousal-state heuristic."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from .estimator import SpectralEstimate


@dataclass(frozen=True)
class BaselineSnapshot:
    """Causal per-window output relative to the subject's online waking baseline."""

    timestamp: float
    beta: float
    beta_baseline: float
    delta_beta: float
    delta_beta_smooth: float
    subband_gradient: float
    r2: float
    emg_ratio: float
    artifact_flag: bool
    calibrated: bool
    state_label: str
    clean_windows: int
    baseline_locked: bool = False


class CausalBaselineTracker:
    """
    Strictly causal online waking-baseline tracker for cross-subject EEG monitoring.

    Tracks a buffer of artifact-free past beta estimates and takes their lower
    quantile (default q=0.15) as the subject's waking baseline. Strictly causal:
    output at step t depends only on observations <= t.

    By default ``max_history=None`` keeps an expanding buffer so initial alert
    waking windows are never evicted during long (>20 min) continuous streams.
    For sustained waking-vigilance sessions where users may become drowsy for
    30-60+ minutes, pass ``lock_baseline_after`` (e.g., 180 clean 1s windows =
    3 min of alert pre-task calibration) to freeze ``beta_baseline`` once
    calibrated and prevent upward quantile drift, and set
    ``operating_mode="vigilance"`` for waking-calibrated heuristic zones.
    """

    def __init__(
        self,
        wake_quantile: float = 0.15,
        warmup_windows: int = 5,
        max_history: int | None = None,
        ewma_alpha: float = 0.30,
        lock_baseline_after: int | None = None,
        operating_mode: str = "sleep",
    ) -> None:
        if not (0.0 < wake_quantile < 0.5):
            raise ValueError("wake_quantile must be in (0.0, 0.5).")
        if operating_mode not in ("sleep", "vigilance"):
            raise ValueError("operating_mode must be 'sleep' or 'vigilance'.")
        if lock_baseline_after is not None and lock_baseline_after < 1:
            raise ValueError("lock_baseline_after must be >= 1 when set.")
        self.wake_quantile = float(wake_quantile)
        self.warmup_windows = int(max(1, warmup_windows))
        self.max_history = None if max_history is None else int(max(1, max_history))
        self.ewma_alpha = float(np.clip(ewma_alpha, 0.01, 1.0))
        self.lock_baseline_after = None if lock_baseline_after is None else int(lock_baseline_after)
        self.operating_mode = operating_mode
        self._clean_betas: deque[float] = deque(maxlen=self.max_history)
        self._smooth_db: float | None = None
        self._last_baseline: float = float("nan")
        self._last_valid_beta: float = float("nan")
        self._baseline_locked: bool = False

    def reset(self) -> None:
        self._clean_betas.clear()
        self._smooth_db = None
        self._last_baseline = float("nan")
        self._last_valid_beta = float("nan")
        self._baseline_locked = False

    @staticmethod
    def _classify_state(
        delta_beta_smooth: float,
        subband_gradient: float,
        calibrated: bool,
        artifact: bool,
        operating_mode: str = "sleep",
    ) -> str:
        """
        Research heuristic mapping causal (Delta-beta, sub-band gradient) to
        interpretable arousal zones. Not a clinical diagnostic classifier.

        - ``"sleep"``: grounded in Sleep-EDF N=78 whole-night distributions
          (N3-W shift ~ +1.40).
        - ``"vigilance"``: grounded in sustained-attention waking-driving
          distributions (Cao et al. 2019 / Cui et al. 2021, alert-to-drowsy
          shift ~ +0.05 to +0.20).
        """
        if artifact:
            return "Artifact"
        if not calibrated or not np.isfinite(delta_beta_smooth):
            return "Calibrating"
        if operating_mode == "vigilance":
            if delta_beta_smooth < 0.10:
                return "Alert"
            if delta_beta_smooth < 0.22:
                return "Mild Fatigue"
            return "Drowsy / Lapse Risk"
        if delta_beta_smooth < 0.35:
            return "Alert / Wake"
        if delta_beta_smooth < 0.85:
            if np.isfinite(subband_gradient) and subband_gradient > 0.25:
                return "Light / REM-like"
            return "Drowsy / N1"
        if delta_beta_smooth < 1.35:
            return "Moderate Sleep (N2)"
        return "Deep Slow-Wave (N3)"

    def update(self, est: SpectralEstimate) -> BaselineSnapshot:
        """Ingest one SpectralEstimate causally and return a BaselineSnapshot."""
        if not est.artifact_flag and np.isfinite(est.beta):
            self._last_valid_beta = est.beta
            if not self._baseline_locked:
                self._clean_betas.append(est.beta)
                self._last_baseline = float(np.quantile(self._clean_betas, self.wake_quantile))
                if self.lock_baseline_after is not None and len(self._clean_betas) >= self.lock_baseline_after:
                    self._baseline_locked = True

        calibrated = len(self._clean_betas) >= self.warmup_windows
        baseline = self._last_baseline
        eff_beta = est.beta if (not est.artifact_flag and np.isfinite(est.beta)) else self._last_valid_beta

        if np.isfinite(eff_beta) and np.isfinite(baseline):
            delta_beta = float(eff_beta - baseline)
            if not est.artifact_flag:
                if self._smooth_db is None:
                    self._smooth_db = delta_beta
                else:
                    self._smooth_db = float(
                        self.ewma_alpha * delta_beta + (1.0 - self.ewma_alpha) * self._smooth_db
                    )
            smooth_db = float(self._smooth_db if self._smooth_db is not None else delta_beta)
        else:
            delta_beta = float("nan")
            smooth_db = float("nan")

        label = self._classify_state(
            smooth_db,
            est.subband_gradient,
            calibrated,
            est.artifact_flag,
            operating_mode=self.operating_mode,
        )
        return BaselineSnapshot(
            timestamp=est.timestamp,
            beta=float(est.beta),
            beta_baseline=float(baseline),
            delta_beta=delta_beta,
            delta_beta_smooth=smooth_db,
            subband_gradient=float(est.subband_gradient),
            r2=float(est.r2),
            emg_ratio=float(est.emg_ratio),
            artifact_flag=bool(est.artifact_flag),
            calibrated=calibrated,
            state_label=label,
            clean_windows=len(self._clean_betas),
            baseline_locked=self._baseline_locked,
        )
