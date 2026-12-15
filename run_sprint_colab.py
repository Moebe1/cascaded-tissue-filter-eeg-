#!/usr/bin/env python3
"""
Local Colab Runner + Live Dashboard Sync for run6_inverse_tissue_equalization.ipynb (Run #6).

Runs outside any agent proxy directly from your macOS terminal:
- Self-heals against bad Colab nodes (404 /api/kernels) via a kernel health probe
  and auto-recovers from transient pre-startup WebSocket drops.
- Executes package installation and Stages 0-4 over a single persistent WebSocket.
- Streams live telemetry for Young -> Elderly zero-shot domain shift with bounded
  subject-static inverse tissue equalization (zero extra parameters) into
  sprint_dashboard/status.json, downloads outputs locally, and stops the VM on exit.
"""

import argparse
import csv
import datetime
import functools
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DASH_DIR = ROOT_DIR / "sprint_dashboard"
STATUS_PATH = DASH_DIR / "status.json"
DEFAULT_NB = ROOT_DIR / "run6_inverse_tissue_equalization.ipynb"
OUT_DIR = ROOT_DIR / "sprint_outputs"

STAGE_IDS = [
    ("stage0_preflight", "Stage 0: Preflight"),
    ("stage1_dataset", "Stage 1: Sleep-EDF N=78 + Ages"),
    ("stage2_equalization", "Stage 2: Static β_wake & H_eq"),
    ("stage3_domain_shift", "Stage 3: 5-Seed Young→Elderly"),
    ("stage4_stats", "Stage 4: Elderly Stats & Plots"),
]

STAGE_PROGRESS = {0: 10, 1: 35, 2: 50, 3: 90, 4: 100}

REMOTE_BASE = "/content/aperiodic_cbramod_sprint"
REMOTE_OUT = f"{REMOTE_BASE}/outputs"
PKGS = [
    "mne", "specparam", "scipy", "statsmodels",
    "scikit-learn", "joblib", "tqdm", "matplotlib", "pandas", "xlrd",
]


def now_iso():
    return datetime.datetime.now().isoformat(timespec="seconds")


class DashboardState:
    def __init__(self, status_path: Path = STATUS_PATH, preserve_prior: bool = False):
        self.status_path = status_path
        self.lock = threading.Lock()
        if preserve_prior and self.status_path.exists():
            try:
                self.data = json.loads(self.status_path.read_text(encoding="utf-8"))
            except Exception:
                self.data = self._initial_state()
        else:
            self.data = self._initial_state()
        self.flush()

    def _initial_state(self):
        return {
            "session_name": "aperiodic-sprint",
            "gpu": "Provisioning...",
            "colab_url": "",
            "status": "INITIALIZING",
            "vm_status": "INITIALIZING",
            "dataset": "SleepEDF_DomainShift (Young->Elderly)",
            "config_tag": "",
            "started_at": now_iso(),
            "updated_at": now_iso(),
            "progress_pct": 0,
            "current_stage": "Starting Run #6 local runner...",
            "steer_banner": {
                "level": "info",
                "title": "Run #6 Starting — Zero-Param Subject-Static Inverse Tissue Equalization",
                "detail": "Provisioning healthy Colab T4 and syncing telemetry to http://127.0.0.1:8765/",
            },
            "stages": [
                {"id": sid, "label": label, "status": "pending", "metrics": {}, "timestamp": ""}
                for sid, label in STAGE_IDS
            ],
            "sleep_stages": [],
            "loso_rows": [],
            "arm_summary": [],
            "stats_tests": [],
            "drift_check": [],
            "physical_sweep": [],
            "plot_ready": False,
            "logs": ["[runner] Initialized Run #6 live telemetry."],
        }

    def flush(self):
        self.data["updated_at"] = now_iso()
        tmp = self.status_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
        os.replace(tmp, self.status_path)

    def update(self, **kwargs):
        with self.lock:
            for k, v in kwargs.items():
                self.data[k] = v
            self.flush()

    def append_log(self, line: str):
        with self.lock:
            self.data["logs"].append(line)
            self.data["logs"] = self.data["logs"][-250:]
            self.flush()

    def set_stage(self, stage_idx: int, status: str, metrics=None):
        sid = STAGE_IDS[stage_idx][0]
        with self.lock:
            for item in self.data["stages"]:
                if item["id"] == sid:
                    item["status"] = status
                    item["timestamp"] = now_iso()
                    if metrics:
                        item["metrics"].update(metrics)
            self.flush()

    def upsert_fold_row(self, row_patch: dict):
        with self.lock:
            fold = int(row_patch["Fold"])
            existing = next((r for r in self.data["loso_rows"] if int(r.get("Fold", -1)) == fold), {"Fold": fold})
            existing.update(row_patch)
            rows = [r for r in self.data["loso_rows"] if int(r.get("Fold", -1)) != fold]
            rows.append(existing)
            rows.sort(key=lambda r: int(r["Fold"]))
            self.data["loso_rows"] = rows
            self.flush()


def _clean_cell_source(src_lines: list[str]) -> str:
    lines = "".join(src_lines).splitlines()
    out = []
    for ln in lines:
        stripped = ln.lstrip()
        if stripped.startswith("!pip "):
            continue
        if stripped == "!nvidia-smi":
            indent = ln[: len(ln) - len(stripped)]
            out.append(f"{indent}import subprocess as _sp; _sp.run(['nvidia-smi'], check=False)")
            continue
        out.append(ln)
    return "\n".join(out) + "\n"


def build_combined_script(
    nb_path: Path,
    tmp_dir: Path,
    start_stage: int,
    stop_after: int,
    install_pkgs: bool = True,
) -> Path:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    if len(code_cells) != 5:
        raise RuntimeError(f"Expected 5 code cells in {nb_path}, found {len(code_cells)}")

    stage_sources = {
        0: _clean_cell_source(code_cells[0]["source"]),
        1: _clean_cell_source(code_cells[1]["source"]),
        2: _clean_cell_source(code_cells[2]["source"]),
        3: _clean_cell_source(code_cells[3]["source"]),
        4: _clean_cell_source(code_cells[4]["source"]),
    }

    parts = []
    if install_pkgs:
        parts.append(
            "import shutil as _shutil, subprocess as _sp, sys as _sys\n"
            f"_pkgs = {PKGS!r}\n"
            "print('Installing dependencies on Colab VM...', flush=True)\n"
            "_uv = _shutil.which('uv')\n"
            "if _uv:\n"
            "    _rc = _sp.run([_uv, 'pip', 'install', '--system', '-q', *_pkgs]).returncode\n"
            "    if _rc != 0:\n"
            "        _sp.run([_sys.executable, '-m', 'pip', 'install', '-q', *_pkgs], check=True)\n"
            "else:\n"
            "    _sp.run([_sys.executable, '-m', 'pip', 'install', '-q', *_pkgs], check=True)\n"
            "print('=== PACKAGES_READY ===', flush=True)\n"
        )

    for st in range(start_stage, stop_after + 1):
        parts.append(f"print('=== STAGE_START {st} ===', flush=True)\n")
        parts.append(stage_sources[st])
        parts.append(f"print('=== STAGE_DONE {st} ===', flush=True)\n")

    out_path = tmp_dir / "colab_combined.py"
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path


def parse_live_line(line: str, stage_idx: int, dash: DashboardState, ctx: dict):
    s = line.strip()
    if not s:
        return

    m_tag = re.search(r"Config TAG:\s*([0-9a-fA-F]+)\s*\|\s*Dataset:\s*(.+?)\s*\|", s)
    if m_tag:
        ctx["tag"] = m_tag.group(1)
        ctx["dataset"] = m_tag.group(2).strip()
        dash.update(config_tag=ctx["tag"], dataset=ctx["dataset"])

    m_sp = re.search(r"specparam OK \| offset=([-\d.]+), beta=([-\d.]+), R\^2=([-\d.]+)", s)
    if m_sp:
        dash.set_stage(0, "running", {"beta": float(m_sp.group(2)), "R2": float(m_sp.group(3))})

    m_cuda = re.search(r"CUDA/PyTorch OK \| device=(.+)$", s)
    if m_cuda:
        dash.set_stage(0, "running", {"device": m_cuda.group(1).strip()})

    m_x = re.search(r"X_uv shape\s*:\s*(\([^)]+\))", s)
    if m_x:
        dash.set_stage(1, "running", {"shape": m_x.group(1)})
    m_amp = re.search(r"p50=([-\d.]+)", s)
    if m_amp:
        dash.set_stage(1, "running", {"p50_uV": float(m_amp.group(1))})
    m_subj = re.search(r"Subjects\s*:\s*(\d+)\s*nights", s)
    if m_subj:
        ctx["n_subjects"] = int(m_subj.group(1))
        dash.set_stage(1, "running", {"n_nights": ctx["n_subjects"]})

    m_bref = re.search(r"Train Reference beta_ref\s*:\s*([-\d.]+)", s)
    if m_bref:
        dash.set_stage(2, "running", {"beta_ref": float(m_bref.group(1))})

    m_age = re.search(r"Age vs Beta_Wake Spearman:\s*rho=([+\-\d.]+)", s)
    if m_age:
        dash.set_stage(2, "running", {"rho_age_beta": float(m_age.group(1))})

    m_sd = re.search(r"Cross-subject SD\(beta_w\)\s*:\s*Raw=([-\d.]+)\s*->\s*Equalized=([-\d.]+)", s)
    if m_sd:
        dash.set_stage(2, "running", {"sd_raw": float(m_sd.group(1)), "sd_eq": float(m_sd.group(2))})

    m_seed = re.search(
        r"DomainShift Seed\s+(\d+)/(\d+).*?\|\s*Raw:([-\d.]+)\s*\|\s*EqTest:([-\d.]+)\s*\(Δ:([+\-\d.]+)\)\s*\|\s*"
        r"EqTrainTest:([-\d.]+)\s*\(Δ:([+\-\d.]+)\)\s*\|\s*Shuf:([-\d.]+)\s*\|\s*EpWh:([-\d.]+)",
        s,
    )
    if m_seed:
        seed_num = int(m_seed.group(1))
        n_seeds = int(m_seed.group(2))
        dash.upsert_fold_row({
            "Fold": seed_num,
            "Raw_Base_F1": float(m_seed.group(3)),
            "SubjEq_TestOnly_F1": float(m_seed.group(4)),
            "Delta_TestOnly": float(m_seed.group(5)),
            "SubjEq_TrainTest_F1": float(m_seed.group(6)),
            "Delta_TrainTest": float(m_seed.group(7)),
            "SubjEq_ShuffledCtrl_F1": float(m_seed.group(8)),
            "EpochWhiten_Ctrl_F1": float(m_seed.group(9)),
        })
        dash.set_stage(3, "running", {"seeds": f"{seed_num}/{n_seeds}"})
        dash.update(progress_pct=50 + int(40 * min(1.0, seed_num / max(1, n_seeds))))

    m_stat = re.search(
        r"^(SubjEq_TestOnly|SubjEq_TrainTest)\s+vs\s+"
        r"(Raw_Base|SubjEq_ShuffledCtrl|EpochWhiten_Ctrl)\s*\|\s*"
        r"Δ=([+\-\d.]+)\s*\(([^)]+)\)\s*\|\s*paired t=([+\-\d.]+)\s*\(p=([-\d.]+)\)\s*\|\s*Wilcoxon p=([-\d.]+)",
        s,
    )
    if m_stat:
        entry = {
            "comparison": f"{m_stat.group(1)} vs {m_stat.group(2)} ({m_stat.group(4)})",
            "delta": float(m_stat.group(3)),
            "t_stat": float(m_stat.group(5)),
            "p_t": float(m_stat.group(6)),
            "p_w": float(m_stat.group(7)),
        }
        if m_stat.group(1) == "SubjEq_TestOnly" and m_stat.group(2) == "Raw_Base":
            ctx["testonly_vs_raw"] = f"{float(m_stat.group(3)):+.4f} ({m_stat.group(4)}, p={float(m_stat.group(6)):.4f})"
        if m_stat.group(1) == "SubjEq_TrainTest" and m_stat.group(2) == "Raw_Base":
            ctx["traintest_vs_raw"] = f"{float(m_stat.group(3)):+.4f} ({m_stat.group(4)}, p={float(m_stat.group(6)):.4f})"
        with dash.lock:
            existing = [x for x in dash.data["stats_tests"] if x["comparison"] != entry["comparison"]]
            existing.append(entry)
            dash.data["stats_tests"] = existing
            dash.flush()


def compute_arm_summary_from_csv(csv_path: Path) -> list[dict]:
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    if not rows:
        return []
    arms = [
        "Raw_Base",
        "SubjEq_TestOnly",
        "SubjEq_TrainTest",
        "SubjEq_ShuffledCtrl",
        "EpochWhiten_Ctrl",
    ]
    out = []
    for arm in arms:
        if f"{arm}_F1" not in rows[0]:
            continue
        f1s = [float(r[f"{arm}_F1"]) for r in rows]
        accs = [float(r[f"{arm}_Acc"]) for r in rows]
        kaps = [float(r[f"{arm}_Kappa"]) for r in rows]
        n = len(f1s)
        mean_f1 = sum(f1s) / n
        var = sum((x - mean_f1) ** 2 for x in f1s) / max(1, n - 1)
        out.append({
            "arm": arm,
            "acc": sum(accs) / n,
            "std": var ** 0.5,
            "kappa": sum(kaps) / n,
            "f1": mean_f1,
        })
    return out


def ensure_dashboard_server(port: int):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            print(f"[dashboard] Existing HTTP server detected at http://127.0.0.1:{port}/")
            return None
    except OSError:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(DASH_DIR))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        print(f"[dashboard] Serving live dashboard at http://127.0.0.1:{port}/")
        return server


def run_cmd_capture(cmd: list[str], timeout: int | None = None) -> tuple[int, str]:
    try:
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout)
        combined = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, combined
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return 124, out_s + err_s + "\nTimeoutExpired"


def download_if_exists(session: str, remote_path: str, local_path: Path, dash: DashboardState) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    rc, out = run_cmd_capture(["colab", "download", "-s", session, remote_path, str(local_path)])
    if rc == 0 and local_path.exists():
        dash.append_log(f"[sync] Downloaded {Path(remote_path).name} -> {local_path.relative_to(ROOT_DIR)}")
        return True
    dash.append_log(f"[warn] Could not download {remote_path}: {out.strip().splitlines()[-1] if out.strip() else rc}")
    return False


def provision_healthy_vm(session: str, preferred_gpu: str, dash: DashboardState, tmp_dir: Path, vm_state: dict) -> str:
    gpu_plan = [preferred_gpu] * 4 if preferred_gpu == "T4" else [preferred_gpu, preferred_gpu, "T4", "T4"]
    ping_file = tmp_dir / "kernel_ping.py"
    ping_file.write_text('print("KERNEL_PING_OK", flush=True)\n', encoding="utf-8")

    for attempt, gpu in enumerate(gpu_plan, start=1):
        dash.update(
            status="PROVISIONING",
            vm_status=f"Allocating {gpu} (try {attempt}/{len(gpu_plan)})...",
            current_stage=f"Provisioning Colab {gpu} session '{session}' (attempt {attempt}/{len(gpu_plan)})",
        )
        dash.append_log(f"[colab] Requesting {gpu} session '{session}' (attempt {attempt}/{len(gpu_plan)})...")
        rc, out = run_cmd_capture(["colab", "new", "-s", session, "--gpu", gpu])
        if rc != 0:
            dash.append_log(f"[warn] {gpu} allocation failed: {out.strip()}")
            continue

        vm_state["active"] = True
        dash.update(gpu=f"NVIDIA {gpu}", vm_status="ACTIVE (Probing kernel health...)")
        dash.append_log(f"[colab] {gpu} allocated; waiting 4s then probing kernel health...")
        time.sleep(4)

        rc_ping, out_ping = run_cmd_capture(
            ["colab", "exec", "-s", session, "--timeout", "30", "-f", str(ping_file)],
            timeout=45,
        )
        if rc_ping == 0 and "KERNEL_PING_OK" in out_ping:
            _, status_out = run_cmd_capture(["colab", "status", "-s", session])
            _, url_out = run_cmd_capture(["colab", "url", "-s", session])
            colab_url = next((ln.strip() for ln in url_out.splitlines() if ln.strip().startswith("https://")), "")
            dash.update(
                gpu=f"NVIDIA {gpu}",
                vm_status="ACTIVE (Kernel verified)",
                colab_url=colab_url,
                status="RUNNING",
                progress_pct=3,
                steer_banner={
                    "level": "info",
                    "title": f"Healthy Colab {gpu} Verified — Starting Run #6 (Young→Elderly Tissue Eq)",
                    "detail": status_out.strip().splitlines()[0] if status_out.strip() else "Kernel ping OK.",
                },
            )
            dash.append_log(f"[colab] Kernel ping OK on {gpu}. URL: {colab_url}")
            time.sleep(3)
            return gpu

        last_err = out_ping.strip().splitlines()[-1] if out_ping.strip() else f"exit {rc_ping}"
        dash.append_log(f"[heal] Unhealthy VM node detected ({last_err}) — stopping and re-provisioning...")
        run_cmd_capture(["colab", "stop", "-s", session])
        vm_state["active"] = False
        time.sleep(3)

    raise RuntimeError(f"Failed to provision a healthy Colab GPU after {len(gpu_plan)} attempts.")


def run_combined_streaming(
    session: str,
    script_path: Path,
    dash: DashboardState,
    ctx: dict,
    start_stage: int,
    timeout: int = 1800,
):
    dash.update(
        status="RUNNING",
        current_stage="Running Run #6 over single WebSocket",
        steer_banner={
            "level": "info",
            "title": "Executing Run #6 (Zero-Param Subject-Static Inverse Tissue Equalization)",
            "detail": f"Single-WebSocket streaming from '{session}'.",
        },
    )

    max_connect_retries = 3
    for attempt in range(1, max_connect_retries + 1):
        proc = subprocess.Popen(
            ["colab", "exec", "-s", session, "--timeout", str(timeout), "-f", str(script_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        current_stage_idx = start_stage
        packages_ready = False
        ws_lost = False

        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                s = line.rstrip()
                if not s:
                    continue

                if "RuntimeError: Connection was lost." in s:
                    dash.append_log(s)
                    ws_lost = True
                    break

                if "=== PACKAGES_READY ===" in s:
                    packages_ready = True
                    dash.update(vm_status="ACTIVE (Packages ready)", progress_pct=5)
                    dash.append_log("[colab] Packages installed cleanly via uv/pip.")
                    continue

                m_start = re.search(r"=== STAGE_START (\d+) ===", s)
                if m_start:
                    current_stage_idx = int(m_start.group(1))
                    label = STAGE_IDS[current_stage_idx][1]
                    dash.set_stage(current_stage_idx, "running")
                    dash.update(
                        current_stage=f"Running {label}",
                        steer_banner={
                            "level": "info",
                            "title": f"Executing {label}",
                            "detail": f"Streaming live output from Colab session '{session}'.",
                        },
                    )
                    dash.append_log(f"\n=== {label} ===")
                    continue

                m_done = re.search(r"=== STAGE_DONE (\d+) ===", s)
                if m_done:
                    done_idx = int(m_done.group(1))
                    dash.set_stage(done_idx, "done")
                    dash.update(progress_pct=STAGE_PROGRESS[done_idx])
                    continue

                dash.append_log(s)
                parse_live_line(s, current_stage_idx, dash, ctx)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()

        if ws_lost or proc.poll() is None:
            try:
                rc = proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    rc = proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    rc = proc.wait()
        else:
            rc = proc.wait()

        if ws_lost and not packages_ready and attempt < max_connect_retries:
            msg = f"[heal] Initial WebSocket handshake dropped — retrying in 4s (attempt {attempt + 1}/{max_connect_retries})..."
            print(msg, flush=True)
            dash.append_log(msg)
            time.sleep(4)
            continue

        if ws_lost or rc != 0:
            dash.set_stage(current_stage_idx, "error")
            reason = "WebSocket connection lost" if ws_lost else f"exit code {rc}"
            raise RuntimeError(f"{STAGE_IDS[current_stage_idx][1]} failed ({reason})")

        return


def sync_outputs_after_run(session: str, start_stage: int, stop_after: int, dash: DashboardState, ctx: dict):
    tag = ctx.get("tag", "")
    if not tag:
        dash.append_log("[warn] Config TAG not captured; skipping remote file sync.")
        return

    if start_stage <= 2 <= stop_after:
        download_if_exists(session, f"{REMOTE_OUT}/run6_subject_biophysics_{tag}.csv", OUT_DIR / f"run6_subject_biophysics_{tag}.csv", dash)

    if start_stage <= 3 <= stop_after:
        subj_local = OUT_DIR / f"run6_domain_shift_subjects_{tag}.csv"
        if download_if_exists(session, f"{REMOTE_OUT}/run6_domain_shift_subjects_{tag}.csv", subj_local, dash):
            dash.update(arm_summary=compute_arm_summary_from_csv(subj_local))
        download_if_exists(session, f"{REMOTE_OUT}/run6_domain_shift_seeds_{tag}.csv", OUT_DIR / f"run6_domain_shift_seeds_{tag}.csv", dash)

    if start_stage <= 4 <= stop_after:
        png_local = OUT_DIR / f"run6_domain_shift_summary_{tag}.png"
        if download_if_exists(session, f"{REMOTE_OUT}/run6_domain_shift_summary_{tag}.png", png_local, dash):
            shutil.copy2(png_local, DASH_DIR / "ablation_summary.png")
            dash.update(plot_ready=True)
        download_if_exists(session, f"{REMOTE_OUT}/sprint_state.json", OUT_DIR / f"sprint_state_run6_{tag}.json", dash)


def main():
    parser = argparse.ArgumentParser(description="Run Zero-Param Inverse Tissue Equalization Sprint (Run #6) with live HTML dashboard.")
    parser.add_argument("--session", default="aperiodic-sprint", help="Colab session name")
    parser.add_argument("--gpu", default="T4", help="Preferred GPU (default: T4)")
    parser.add_argument("--start-stage", type=int, default=0, choices=range(5), help="First stage to execute (0-4)")
    parser.add_argument("--stop-after", type=int, default=4, choices=range(5), help="Stop after this stage (0-4)")
    parser.add_argument("--reuse-session", action="store_true", help="Attach to an existing Colab session instead of provisioning")
    parser.add_argument("--keep-vm", action="store_true", help="Keep Colab VM alive on exit/pause (default stops VM)")
    parser.add_argument("--port", type=int, default=8765, help="Local dashboard HTTP port")
    parser.add_argument("--timeout", type=int, default=1800, help="Per-stage colab exec silence timeout in seconds (default: 1800)")
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NB, help="Path to Run #6 notebook")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    server = ensure_dashboard_server(args.port)
    preserve = bool(args.reuse_session and args.start_stage > 0)
    dash = DashboardState(STATUS_PATH, preserve_prior=preserve)
    dash.update(session_name=args.session)
    ctx = {
        "tag": dash.data.get("config_tag", ""),
        "dataset": dash.data.get("dataset", "SleepEDF_DomainShift (Young->Elderly)"),
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="colab_run4_"))
    vm_state = {"active": False}

    try:
        install_pkgs = not (args.reuse_session and args.start_stage > 0)
        combined_script = build_combined_script(
            args.notebook, tmp_dir, args.start_stage, args.stop_after, install_pkgs=install_pkgs
        )

        if not args.reuse_session and args.start_stage == 0:
            provision_healthy_vm(args.session, args.gpu, dash, tmp_dir, vm_state)
        else:
            vm_state["active"] = True
            _, status_out = run_cmd_capture(["colab", "status", "-s", args.session])
            _, url_out = run_cmd_capture(["colab", "url", "-s", args.session])
            colab_url = next((ln.strip() for ln in url_out.splitlines() if ln.strip().startswith("https://")), "")
            m_hw = re.search(r"Hardware:\s*(\S+)", status_out)
            gpu_label = f"NVIDIA {m_hw.group(1)}" if m_hw else dash.data.get("gpu", "GPU")
            dash.update(gpu=gpu_label, colab_url=colab_url, vm_status="ACTIVE (Reused)", status="RUNNING")
            dash.append_log(f"[colab] Reusing session '{args.session}': {status_out.strip()}")

        run_combined_streaming(
            args.session, combined_script, dash, ctx, start_stage=args.start_stage, timeout=args.timeout
        )
        sync_outputs_after_run(args.session, args.start_stage, args.stop_after, dash, ctx)

        to_r = ctx.get("testonly_vs_raw", "?")
        tt_r = ctx.get("traintest_vs_raw", "?")
        if args.stop_after == 4:
            dash.update(
                status="COMPLETED",
                current_stage="Run #6 Complete (Stages 0–4)",
                steer_banner={
                    "level": "success",
                    "title": f"Run #6 Complete — TestOnly={to_r} | TrainTest={tt_r}",
                    "detail": f"Domain-shift results & plots downloaded to {OUT_DIR.name}/.",
                },
            )
        else:
            dash.update(
                status="PAUSED",
                current_stage=f"Paused cleanly after Stage {args.stop_after}",
                steer_banner={
                    "level": "warn",
                    "title": f"Paused after Stage {args.stop_after}",
                    "detail": f"Resume with: python3 run_sprint_colab.py --reuse-session --start-stage {args.stop_after + 1}",
                },
            )

    except KeyboardInterrupt:
        dash.update(
            status="PAUSED",
            current_stage="Interrupted by user (Ctrl+C)",
            steer_banner={
                "level": "warn",
                "title": "Run Interrupted — Per-Fold Checkpoints Preserved",
                "detail": "Rerun python3 run_sprint_colab.py or inspect sprint_outputs/.",
            },
        )
        dash.append_log("[runner] Interrupted by user.")
    except Exception as exc:
        dash.update(
            status="ERROR",
            current_stage=f"Failed: {exc}",
            steer_banner={
                "level": "error",
                "title": "Sprint Halted on Error",
                "detail": str(exc),
            },
        )
        dash.append_log(f"[error] {exc}")
        raise
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        if not args.keep_vm and vm_state["active"]:
            print(f"\n[colab] Stopping session '{args.session}' to protect GPU credits...")
            rc, out = run_cmd_capture(["colab", "stop", "-s", args.session])
            if rc == 0:
                dash.update(vm_status="STOPPED (credits protected)")
                dash.append_log(f"[colab] Session '{args.session}' stopped cleanly.")
            else:
                dash.append_log(f"[warn] colab stop returned {rc}: {out.strip()}")
        elif args.keep_vm and vm_state["active"]:
            dash.update(vm_status="ACTIVE (--keep-vm)")

        if server is not None:
            print(f"[dashboard] Results stay visible at http://127.0.0.1:{args.port}/ — press Ctrl+C to close server.")
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                server.shutdown()


if __name__ == "__main__":
    main()
