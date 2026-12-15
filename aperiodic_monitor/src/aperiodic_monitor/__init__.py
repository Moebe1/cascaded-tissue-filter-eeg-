"""Real-time causal EEG aperiodic slope (Delta-beta) and sub-band gradient monitor."""

from .baseline import BaselineSnapshot, CausalBaselineTracker
from .estimator import FastAperiodicEstimator, SpectralEstimate
from .stream import BrainFlowSource, EEGChunk, SleepEDFReplaySource, SyntheticDriftSource

__all__ = [
    "BaselineSnapshot",
    "BrainFlowSource",
    "CausalBaselineTracker",
    "EEGChunk",
    "FastAperiodicEstimator",
    "SleepEDFReplaySource",
    "SpectralEstimate",
    "SyntheticDriftSource",
]
__version__ = "0.1.0"
