"""CLI entry point for aperiodic-monitor (replay, demo, serve)."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
from scipy.stats import spearmanr

from .baseline import CausalBaselineTracker
from .estimator import FastAperiodicEstimator
from .server import serve_live_monitor
from .stream import BrainFlowSource, SleepEDFReplaySource, SyntheticDriftSource


def _cmd_replay(args: argparse.Namespace) -> int:
    src = SleepEDFReplaySource(args.npz, sfreq=args.sfreq, epoch_sec=args.epoch_sec)
    est_model = FastAperiodicEstimator(sfreq=args.sfreq, welch_sec=min(4.0, args.epoch_sec))
    tracker = CausalBaselineTracker(wake_quantile=args.wake_quantile, warmup_windows=args.warmup)

    rows = []
    t0 = time.perf_counter()
    for ch in src.stream():
        est = est_model.estimate(ch.data_uv, timestamp=ch.timestamp)
        snap = tracker.update(est)
        rec = asdict(snap)
        rec["true_label"] = ch.true_label or ""
        rec["true_stage_id"] = -1 if ch.true_stage_id is None else ch.true_stage_id
        rows.append(rec)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_win = elapsed_ms / max(1, len(rows))

    print(f"Replayed {len(rows)} epochs (Subject {src.subject_id}) in {elapsed_ms:.1f} ms ({ms_per_win:.2f} ms/epoch).")
    clean_n = sum(1 for r in rows if not r["artifact_flag"])
    print(f"Clean epochs: {clean_n}/{len(rows)} ({100.0 * clean_n / max(1, len(rows)):.1f}%) | Final baseline beta_0={rows[-1]['beta_baseline']:.3f}")

    # Evaluate NREM depth correlation if ground-truth stages W(0)..N3(3) exist
    nrem = [r for r in rows if 0 <= r["true_stage_id"] <= 3 and np.isfinite(r["delta_beta_smooth"])]
    if len(nrem) >= 20:
        y_nrem = np.array([r["true_stage_id"] for r in nrem])
        b_nrem = np.array([r["beta"] for r in nrem])
        db_nrem = np.array([r["delta_beta_smooth"] for r in nrem])
        rho_b, p_b = spearmanr(y_nrem, b_nrem)
        rho_db, p_db = spearmanr(y_nrem, db_nrem)
        print(f"NREM Depth (W->N3) Spearman rho: beta={rho_b:+.4f} (p={p_b:.2e}) | causal Δbeta_smooth={rho_db:+.4f} (p={p_db:.2e})")

    if args.out_csv:
        out_p = Path(args.out_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved causal trajectory CSV to {out_p}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    src = SyntheticDriftSource(sfreq=200.0, n_windows=args.windows, step_sleep_sec=args.step_sleep)
    est_model = FastAperiodicEstimator(sfreq=200.0, welch_sec=4.0)
    tracker = CausalBaselineTracker(wake_quantile=args.wake_quantile, warmup_windows=5)

    for idx, ch in enumerate(src.stream(), start=1):
        est = est_model.estimate(ch.data_uv, timestamp=ch.timestamp)
        snap = tracker.update(est)
        if idx % max(1, args.print_every) == 0 or idx == args.windows:
            print(
                f"[{idx:03d}/{args.windows}] t={snap.timestamp:5.0f}s | "
                f"beta={snap.beta:.2f} | base={snap.beta_baseline:.2f} | "
                f"Δbeta={snap.delta_beta_smooth:+.2f} | grad={snap.subband_gradient:+.2f} | "
                f"state={snap.state_label}"
            )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    tracker = CausalBaselineTracker(wake_quantile=args.wake_quantile, warmup_windows=5)
    if args.source == "synthetic":
        src = SyntheticDriftSource(sfreq=200.0, n_windows=10000, step_sleep_sec=args.step_sleep)
        est = FastAperiodicEstimator(sfreq=200.0, welch_sec=4.0)
        serve_live_monitor(src.stream(), est, tracker, source_label="Synthetic Drift Simulator (200 Hz)", port=args.port)
    elif args.source == "replay":
        if not args.npz:
            raise ValueError("--npz is required when --source replay")
        src = SleepEDFReplaySource(args.npz, sfreq=args.sfreq, step_sleep_sec=args.step_sleep, loop=True)
        est = FastAperiodicEstimator(sfreq=args.sfreq, welch_sec=4.0)
        serve_live_monitor(src.stream(), est, tracker, source_label=f"Sleep-EDF Replay (Subject {src.subject_id})", port=args.port)
    elif args.source == "brainflow":
        with BrainFlowSource(
            board=args.board, serial_port=args.serial_port, mac_address=args.mac_address,
            window_sec=args.window_sec, step_sec=args.step_sleep,
        ) as src:
            est = FastAperiodicEstimator(sfreq=src.sfreq, welch_sec=min(4.0, args.window_sec))
            serve_live_monitor(src.stream(), est, tracker, source_label=f"BrainFlow ({args.board}, {src.sfreq:.0f} Hz)", port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aperiodic-monitor", description="Real-time causal EEG Delta-beta monitor.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rep = sub.add_parser("replay", help="Run causal Delta-beta replay on a saved Sleep-EDF .npz night.")
    p_rep.add_argument("--npz", required=True, help="Path to Sleep-EDF .npz file (with X_uv and optional y)")
    p_rep.add_argument("--sfreq", type=float, default=100.0)
    p_rep.add_argument("--epoch-sec", type=float, default=30.0)
    p_rep.add_argument("--wake-quantile", type=float, default=0.15)
    p_rep.add_argument("--warmup", type=int, default=5)
    p_rep.add_argument("--out-csv", default="", help="Optional output CSV path")
    p_rep.set_defaults(func=_cmd_replay)

    p_demo = sub.add_parser("demo", help="Run a zero-hardware synthetic drowsiness sweep in the terminal.")
    p_demo.add_argument("--windows", type=int, default=60)
    p_demo.add_argument("--step-sleep", type=float, default=0.0)
    p_demo.add_argument("--print-every", type=int, default=10)
    p_demo.add_argument("--wake-quantile", type=float, default=0.15)
    p_demo.set_defaults(func=_cmd_demo)

    p_srv = sub.add_parser("serve", help="Launch live browser dashboard on http://127.0.0.1:8787/.")
    p_srv.add_argument("--source", choices=["synthetic", "replay", "brainflow"], default="synthetic")
    p_srv.add_argument("--npz", default="", help="Required if --source replay")
    p_srv.add_argument("--sfreq", type=float, default=100.0)
    p_srv.add_argument("--board", default="synthetic", help="BrainFlow board name or ID (e.g., muse_2, cyton, synthetic)")
    p_srv.add_argument("--serial-port", default="")
    p_srv.add_argument("--mac-address", default="")
    p_srv.add_argument("--window-sec", type=float, default=4.0)
    p_srv.add_argument("--step-sleep", type=float, default=0.5)
    p_srv.add_argument("--wake-quantile", type=float, default=0.15)
    p_srv.add_argument("--port", type=int, default=8787)
    p_srv.set_defaults(func=_cmd_serve)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
