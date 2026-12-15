"""Real-time causal EEG aperiodic slope (Delta-beta) and sub-band gradient monitor."""

from .baseline import BaselineSnapshot, CausalBaselineTracker
from .demo_export import export_standalone_demo
from .estimator import FastAperiodicEstimator, SpectralEstimate
from .server import InteractiveWorkbench, LiveMonitorState
from .stream import BrainFlowSource, EEGChunk, SleepEDFReplaySource, SyntheticDriftSource

__all__ = [
    "BaselineSnapshot",
    "BrainFlowSource",
    "CausalBaselineTracker",
    "EEGChunk",
    "FastAperiodicEstimator",
    "InteractiveWorkbench",
    "LiveMonitorState",
    "SleepEDFReplaySource",
    "SpectralEstimate",
    "SyntheticDriftSource",
    "export_standalone_demo",
]
__version__ = "0.1.0"
