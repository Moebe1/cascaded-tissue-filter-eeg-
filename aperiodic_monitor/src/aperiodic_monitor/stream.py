"""Unified EEG window sources: BrainFlow hardware, synthetic drift simulator, and Sleep-EDF replay."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import time
import numpy as np


@dataclass(frozen=True)
class EEGChunk:
    """One window of multi-channel EEG data (C, T) in microvolts."""

    data_uv: np.ndarray
    sfreq: float
    timestamp: float
    true_label: str | None = None
    true_stage_id: int | None = None


BOARD_NAME_TO_ID = {
    "synthetic": -1,
    "cyton": 0,
    "ganglion": 1,
    "cyton_daisy": 2,
    "muse_2": 38,
    "muse_s": 39,
    "muse_2_bled": 22,
    "muse_s_bled": 21,
    "crown": 23,
    "unicorn": 8,
}


class BrainFlowSource:
    """
    Live EEG window generator backed by BrainFlow (Muse 2/S, OpenBCI Cyton/Ganglion,
    Neurosity Crown, or BrainFlow Synthetic board).

    Requires optional dependency: `pip install "aperiodic-monitor[brainflow]"`.
    """

    def __init__(
        self,
        board: str | int = "synthetic",
        serial_port: str = "",
        mac_address: str = "",
        window_sec: float = 4.0,
        step_sec: float = 1.0,
        max_windows: int | None = None,
    ) -> None:
        self.board_id = self._resolve_board_id(board)
        self.serial_port = serial_port
        self.mac_address = mac_address
        self.window_sec = float(window_sec)
        self.step_sec = float(step_sec)
        self.max_windows = max_windows
        self._board = None
        self.sfreq: float = 256.0
        self._eeg_channels: list[int] = []

    @staticmethod
    def _resolve_board_id(board: str | int) -> int:
        if isinstance(board, int):
            return board
        key = board.strip().lower().replace("-", "_")
        if key in BOARD_NAME_TO_ID:
            return BOARD_NAME_TO_ID[key]
        try:
            return int(key)
        except ValueError as exc:
            known = ", ".join(sorted(BOARD_NAME_TO_ID))
            raise ValueError(f"Unknown board '{board}'. Supported names: {known} (or numeric BrainFlow board ID).") from exc

    def _import_brainflow(self):
        try:
            from brainflow.board_shim import BoardShim, BrainFlowInputParams
            return BoardShim, BrainFlowInputParams
        except ImportError as exc:
            raise ImportError(
                "BrainFlow is not installed. Install it with: pip install 'aperiodic-monitor[brainflow]'"
            ) from exc

    def __enter__(self) -> "BrainFlowSource":
        BoardShim, BrainFlowInputParams = self._import_brainflow()
        params = BrainFlowInputParams()
        if self.serial_port:
            params.serial_port = self.serial_port
        if self.mac_address:
            params.mac_address = self.mac_address
        self._board = BoardShim(self.board_id, params)
        self._board.prepare_session()
        self._board.start_stream()
        self.sfreq = float(BoardShim.get_sampling_rate(self.board_id))
        self._eeg_channels = list(BoardShim.get_eeg_channels(self.board_id))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._board is not None:
            try:
                self._board.stop_stream()
            finally:
                self._board.release_session()
                self._board = None

    def stream(self) -> Iterator[EEGChunk]:
        if self._board is None:
            raise RuntimeError("BrainFlowSource must be used inside a 'with BrainFlowSource(...) as src:' block.")
        win_samples = int(round(self.window_sec * self.sfreq))
        t0 = time.monotonic()
        emitted = 0
        while self.max_windows is None or emitted < self.max_windows:
            data = self._board.get_current_board_data(win_samples)
            if data.shape[1] >= win_samples:
                eeg = np.asarray(data[self._eeg_channels, -win_samples:], dtype=np.float32)
                yield EEGChunk(data_uv=eeg, sfreq=self.sfreq, timestamp=time.monotonic() - t0)
                emitted += 1
            time.sleep(self.step_sec)


class SyntheticDriftSource:
    """
    Zero-dependency colored-noise EEG simulator supporting both smooth sleep-cycle
    sweeps and live interactive signal controls (1/f slope, alpha/spindle peaks,
    generic low-pass roll-off, EMG bursts, and movement artifacts).
    """

    def __init__(
        self,
        sfreq: float = 200.0,
        n_channels: int = 2,
        window_sec: float = 4.0,
        n_windows: int = 120,
        step_sleep_sec: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.sfreq = float(sfreq)
        self.n_channels = int(n_channels)
        self.window_sec = float(window_sec)
        self.n_windows = int(n_windows)
        self.step_sleep_sec = float(step_sleep_sec)
        self.seed = int(seed)

    @staticmethod
    def _synth_window(
        beta: float,
        sfreq: float,
        n_channels: int,
        n_samples: int,
        rng: np.random.RandomState,
        alpha_amp: float = 0.0,
        alpha_freq: float = 10.0,
        lowpass_cutoff_hz: float = 0.0,
        emg_amp: float = 0.0,
        spike_uv: float = 0.0,
    ) -> np.ndarray:
        freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
        amp = np.zeros_like(freqs)
        pos = freqs >= 0.5
        amp[pos] = (freqs[pos] / 8.0) ** (-beta / 2.0)

        # Optional generic 1st-order low-pass filter (steepens high frequencies -> positive sub-band gradient)
        if lowpass_cutoff_hz and lowpass_cutoff_hz > 2.0:
            amp[pos] *= 1.0 / np.sqrt(1.0 + (freqs[pos] / float(lowpass_cutoff_hz)) ** 2)

        z = (rng.randn(n_channels, len(freqs)) + 1j * rng.randn(n_channels, len(freqs))) * amp[None, :]
        sig = np.fft.irfft(z, n=n_samples, axis=-1)
        sig = sig / (np.std(sig, axis=-1, keepdims=True) + 1e-6) * 18.0

        # Optional narrowband alpha/spindle burst (inside 7-16 Hz exclusion band)
        if alpha_amp > 0.0:
            t = np.arange(n_samples) / sfreq
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_channels, 1))
            sig += float(alpha_amp) * np.sin(2.0 * np.pi * float(alpha_freq) * t[None, :] + phase)

        # Optional broadband 25-45 Hz muscle (EMG) contamination
        if emg_amp > 0.0:
            emg_mask = (freqs >= 24.0) & (freqs <= min(48.0, sfreq * 0.49))
            emg_spec = (rng.randn(n_channels, len(freqs)) + 1j * rng.randn(n_channels, len(freqs))) * emg_mask[None, :]
            emg = np.fft.irfft(emg_spec, n=n_samples, axis=-1)
            emg = emg / (np.std(emg, axis=-1, keepdims=True) + 1e-6) * float(emg_amp)
            sig += emg

        # Optional transient electrode pop / movement artifact
        if spike_uv > 0.0:
            center = n_samples // 2
            span = max(8, int(round(0.08 * sfreq)))
            t_idx = np.arange(max(0, center - span), min(n_samples, center + span))
            pulse = float(spike_uv) * np.sin(np.linspace(-np.pi, np.pi, len(t_idx)))
            sig[:, t_idx] += pulse[None, :]

        return sig.astype(np.float32)

    def stream(self) -> Iterator[EEGChunk]:
        rng = np.random.RandomState(self.seed)
        n_samples = int(round(self.window_sec * self.sfreq))
        # Smooth cycle: Wake (1.1) -> N1 (1.5) -> N2 (2.1) -> N3 (2.6) -> REM (1.7) -> Wake (1.1)
        anchors = np.array([1.1, 1.15, 1.55, 2.15, 2.65, 2.20, 1.70, 1.15])
        betas = np.interp(np.linspace(0, len(anchors) - 1, self.n_windows), np.arange(len(anchors)), anchors)
        for i, b in enumerate(betas):
            alpha_a = 8.0 if b < 1.35 else 1.5
            eeg = self._synth_window(float(b), self.sfreq, self.n_channels, n_samples, rng, alpha_amp=alpha_a)
            yield EEGChunk(data_uv=eeg, sfreq=self.sfreq, timestamp=i * self.window_sec)
            if self.step_sleep_sec > 0.0:
                time.sleep(self.step_sleep_sec)


class SleepEDFReplaySource:
    """
    Replays a saved Sleep-EDF .npz night (containing X_uv, y) epoch-by-epoch
    through the real-time causal pipeline for zero-hardware validation and live demos.
    """

    STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")

    def __init__(
        self,
        npz_path: str | Path,
        sfreq: float = 100.0,
        epoch_sec: float = 30.0,
        step_sleep_sec: float = 0.0,
        loop: bool = False,
    ) -> None:
        self.npz_path = Path(npz_path)
        if not self.npz_path.exists():
            raise FileNotFoundError(f"Replay archive not found: {self.npz_path}")
        d = np.load(self.npz_path, allow_pickle=True)
        self.X_uv = np.asarray(d["X_uv"], dtype=np.float32)
        self.y = np.asarray(d["y"], dtype=np.int64) if "y" in d else None
        self.subject_id = int(d["subject_id"]) if "subject_id" in d else -1
        self.sfreq = float(sfreq)
        self.epoch_sec = float(epoch_sec)
        self.step_sleep_sec = float(step_sleep_sec)
        self.loop = bool(loop)

    def __len__(self) -> int:
        return int(len(self.X_uv))

    def stream(self) -> Iterator[EEGChunk]:
        while True:
            for i in range(len(self.X_uv)):
                st_id = int(self.y[i]) if self.y is not None else None
                st_lbl = self.STAGE_NAMES[st_id] if (st_id is not None and 0 <= st_id < len(self.STAGE_NAMES)) else None
                yield EEGChunk(
                    data_uv=self.X_uv[i],
                    sfreq=self.sfreq,
                    timestamp=i * self.epoch_sec,
                    true_label=st_lbl,
                    true_stage_id=st_id,
                )
                if self.step_sleep_sec > 0.0:
                    time.sleep(self.step_sleep_sec)
            if not self.loop:
                break
