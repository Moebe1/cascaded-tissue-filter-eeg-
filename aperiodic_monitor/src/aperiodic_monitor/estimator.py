"""Fast (<1 ms/window) peak-excluded EEG aperiodic slope & sub-band gradient estimator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import welch


@dataclass(frozen=True)
class SpectralEstimate:
    """Single-window aperiodic spectral summary."""

    timestamp: float
    beta: float
    offset: float
    subband_gradient: float
    r2: float
    emg_ratio: float
    peak_to_peak_uv: float
    artifact_flag: bool


class FastAperiodicEstimator:
    """
    Causal single-window estimator for broadband 1/f exponent (beta), offset,
    and high-minus-low sub-band gradient using peak-excluded log-log OLS.

    Excludes the 7-16 Hz alpha/spindle band by default so oscillatory bursts
    do not bias real-time broadband slope estimation while running in <1 ms
    per window using only NumPy + SciPy.
    """

    def __init__(
        self,
        sfreq: float = 256.0,
        fmin: float = 1.5,
        fmax: float = 45.0,
        exclude_band: tuple[float, float] = (7.0, 16.0),
        low_subband: tuple[float, float] = (1.5, 8.0),
        high_subband: tuple[float, float] = (20.0, 45.0),
        welch_sec: float = 4.0,
        min_r2: float = 0.45,
        max_ptp_uv: float = 500.0,
    ) -> None:
        if sfreq <= 2.0 * fmax:
            raise ValueError(f"Sampling rate ({sfreq} Hz) must exceed Nyquist for fmax={fmax} Hz.")
        self.sfreq = float(sfreq)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self.exclude_band = (float(exclude_band[0]), float(exclude_band[1]))
        self.low_subband = (float(low_subband[0]), float(low_subband[1]))
        self.high_subband = (float(high_subband[0]), float(high_subband[1]))
        self.welch_sec = float(welch_sec)
        self.min_r2 = float(min_r2)
        self.max_ptp_uv = float(max_ptp_uv)

    @staticmethod
    def _ols_slope_intercept_r2(freqs: np.ndarray, psd: np.ndarray) -> tuple[float, float, float]:
        if len(freqs) < 3:
            return float("nan"), float("nan"), float("nan")
        x = np.log10(freqs)
        y = np.log10(np.maximum(psd, 1e-20))
        xm = x.mean()
        ym = y.mean()
        xc = x - xm
        yc = y - ym
        denom = float(np.dot(xc, xc))
        if denom <= 0.0:
            return float("nan"), float("nan"), float("nan")
        slope = float(np.dot(xc, yc) / denom)
        intercept = float(ym - slope * xm)
        y_hat = intercept + slope * x
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum(yc ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
        return -slope, intercept, float(np.clip(r2, 0.0, 1.0))

    def estimate(self, eeg_window: np.ndarray, timestamp: float = 0.0) -> SpectralEstimate:
        """
        Estimate broadband aperiodic parameters from a 1D (T,) or 2D (C, T) EEG window.
        """
        arr = np.asarray(eeg_window, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"Expected 1D or 2D EEG window (C, T), got shape {arr.shape}")

        # Remove per-channel DC offset before Welch PSD
        arr = arr - np.mean(arr, axis=-1, keepdims=True)
        n_samples = arr.shape[-1]
        if n_samples < 32:
            raise ValueError(f"Window too short ({n_samples} samples) for spectral estimation.")

        ptp = float(np.median(np.ptp(arr, axis=-1)))
        nperseg = min(int(round(self.welch_sec * self.sfreq)), n_samples)
        nperseg = max(32, nperseg)
        freqs, psd_ch = welch(arr, fs=self.sfreq, nperseg=nperseg, noverlap=nperseg // 2, axis=-1)
        psd = np.median(psd_ch, axis=0)

        ex_lo, ex_hi = self.exclude_band
        broad_mask = (freqs >= self.fmin) & (freqs <= self.fmax) & ((freqs < ex_lo) | (freqs > ex_hi))
        beta, offset, r2 = self._ols_slope_intercept_r2(freqs[broad_mask], psd[broad_mask])

        lo_mask = (freqs >= self.low_subband[0]) & (freqs <= self.low_subband[1])
        hi_mask = (freqs >= self.high_subband[0]) & (freqs <= self.high_subband[1])
        beta_lo, _, _ = self._ols_slope_intercept_r2(freqs[lo_mask], psd[lo_mask])
        beta_hi, _, _ = self._ols_slope_intercept_r2(freqs[hi_mask], psd[hi_mask])
        subband_grad = float(beta_hi - beta_lo) if np.isfinite(beta_hi) and np.isfinite(beta_lo) else float("nan")

        # High-frequency EMG power ratio (30-45 Hz / 1.5-45 Hz)
        tot_mask = (freqs >= self.fmin) & (freqs <= self.fmax)
        emg_mask = (freqs >= 30.0) & (freqs <= self.fmax)
        tot_pow = float(np.sum(psd[tot_mask])) + 1e-20
        emg_ratio = float(np.sum(psd[emg_mask]) / tot_pow)

        artifact = (
            (not np.isfinite(beta))
            or (not np.isfinite(r2))
            or (r2 < self.min_r2)
            or (ptp > self.max_ptp_uv)
            or (ptp < 1e-3)
        )
        return SpectralEstimate(
            timestamp=float(timestamp),
            beta=float(beta),
            offset=float(offset),
            subband_gradient=subband_grad,
            r2=float(r2),
            emg_ratio=emg_ratio,
            peak_to_peak_uv=ptp,
            artifact_flag=bool(artifact),
        )
