#!/usr/bin/env python3
"""
bondi_scaling.py -- how wall time and memory grow with resolution, and the
largest Bondi grid this computer can handle.

For each resolution N in a ladder (N x N in 2D, N x N x N in 3D) it runs the
KHARMA Bondi problem for a fixed, small number of time steps ("probe run"),
and measures:
  * peak memory (RSS) of the KHARMA process, sampled while it runs,
  * speed (zone-cycles per wall-clock second) and time step dt from the log,
  * the projected wall time of a full run to t = tlim  (steps = tlim / dt).

The study stops by itself when the computer's limit is reached:
  1. BEFORE a run, if the memory predicted from the previous runs would exceed
     the memory limit (default: 70 % of the RAM) -> the run is not launched;
  2. DURING a run, if its memory goes above the limit or the run takes longer
     than --max-probe-time seconds -> it is killed;
  3. if KHARMA exits with an error (e.g. it cannot allocate memory).
Stopping before the RAM is full avoids swapping, which can freeze the laptop.

Usage (from the folder where you want the results, or with --outdir):
    python bondi_scaling.py                      # 2D ladder, default limits
    python bondi_scaling.py --dim 3              # 3D ladder
    python bondi_scaling.py --threads 8 --mem-frac 0.6 --budget-hours 8

Needs: numpy, matplotlib, psutil   (conda install psutil)
       the environment variable KHARMA pointing to the KHARMA folder.
"""
import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

try:
    import psutil
except ImportError:
    sys.exit("This script needs psutil. Install it with:  conda install psutil")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



# Settings
LADDER_2D = [64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
LADDER_3D = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384]

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_KHARMA = Path.home() / "Desktop/FudanUniversity/NearBH/codes/kharma"


def performance_cores():
    """Number of performance cores on Apple Silicon, otherwise all cores."""
    try:
        out = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"],
                             capture_output=True, text=True, check=True)
        return int(out.stdout.strip())
    except Exception:
        return os.cpu_count() or 4


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dim", type=int, choices=[2, 3], default=2,
                   help="2D (N x N x 1) or 3D (N x N x N) grids (default 2)")
    p.add_argument("--ladder", type=int, nargs="+",
                   help="resolutions to try, e.g. --ladder 64 128 256")
    p.add_argument("--threads", type=int, default=performance_cores(),
                   help="OpenMP threads (default: number of performance cores)")
    p.add_argument("--nlim", type=int, default=30,
                   help="time steps per probe run (default 30)")
    p.add_argument("--mem-frac", type=float, default=0.70,
                   help="memory limit as a fraction of total RAM (default 0.70)")
    p.add_argument("--max-probe-time", type=float, default=600,
                   help="kill a probe run after this many seconds (default 600)")
    p.add_argument("--tlim", type=float, default=50.0,
                   help="simulation end time used for the projection (default 50)")
    p.add_argument("--budget-hours", type=float, default=4.0,
                   help="wall time you accept for one full run (default 4 h)")
    p.add_argument("--outdir", type=Path, default=SCRIPT_DIR.parent / "bondi_scaling",
                   help="results folder (default: kharma_runs/bondi_scaling)")
    p.add_argument("--keep-dumps", action="store_true",
                   help="keep the .phdf files (deleted by default to save disk)")
    return p.parse_args()



# Running one probe and watching its memory
def tree_rss(proc):
    """Resident memory (bytes) of a process and all of its children."""
    total = 0
    try:
        procs = [proc] + proc.children(recursive=True)
    except psutil.NoSuchProcess:
        return 0
    for p in procs:
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total


def kill_tree(proc):
    try:
        children = proc.children(recursive=True)
    except psutil.NoSuchProcess:
        children = []
    for p in children + [proc]:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    # wait until KHARMA has really exited, so its memory is free for the next step
    psutil.wait_procs(children + [proc], timeout=10)


def grid_overrides(N, dim):
    """Mesh and meshblock sizes. Blocks are N/2 per direction (4 blocks in 2D, 8 in 3D)."""
    mb = max(N // 2, 8)
    if dim == 2:
        mesh, block = (N, N, 1), (mb, mb, 1)
    else:
        mesh, block = (N, N, N), (mb, mb, mb)
    out = []
    for i, (m, b) in enumerate(zip(mesh, block), start=1):
        out += [f"parthenon/mesh/nx{i}={m}", f"parthenon/meshblock/nx{i}={b}"]
    return out, int(np.prod(mesh))


def run_probe(N, args, kharma, parfile, mem_limit):
    rundir = args.outdir / f"run_{N}"
    if rundir.exists():
        shutil.rmtree(rundir)
    rundir.mkdir(parents=True)
    overrides, zones = grid_overrides(N, args.dim)
    cmd = [str(kharma / "run.sh"), "-nt", str(args.threads), "-d", str(rundir),
           "-i", str(parfile),
           f"parthenon/time/nlim={args.nlim}",
           f"parthenon/time/tlim={args.tlim}",
           "parthenon/output0/dt=1e10",     # only the initial and final dump
           "debug/verbose=1"] + overrides
    log_path = args.outdir / f"log_{N}.txt"

    t0 = time.time()
    peak = 0
    status = "ok"
    with open(log_path, "w") as log:
        popen = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                 cwd=args.outdir)
        proc = psutil.Process(popen.pid)
        while popen.poll() is None:
            rss = tree_rss(proc)
            peak = max(peak, rss)
            elapsed = time.time() - t0
            if rss > mem_limit:
                status = "killed: memory limit"
                kill_tree(proc)
                break
            if elapsed > args.max_probe_time:
                status = "killed: time limit"
                kill_tree(proc)
                break
            time.sleep(0.2)
        popen.wait()
    wall = time.time() - t0
    if status == "ok" and popen.returncode != 0:
        status = f"failed (exit code {popen.returncode})"

    res = {"N": N, "zones": zones, "status": status, "probe_wall_s": wall,
           "peak_mem_GB": peak / 1e9}
    res.update(parse_log(log_path))
    if res["status"] == "ok" and not res.get("zcps"):
        res["status"] = "failed (no time steps in log)"

    # Size of one dump, then delete the dumps unless asked to keep them
    final = list(rundir.glob("*.out0.final.phdf"))
    res["dump_MB"] = final[0].stat().st_size / 1e6 if final else float("nan")
    if not args.keep_dumps:
        for f in rundir.glob("*.phdf"):
            f.unlink()

    # Projection of a full run to tlim
    if res.get("zcps") and res.get("dt"):
        steps = args.tlim / res["dt"]
        res["steps_to_tlim"] = steps
        res["projected_full_run_s"] = steps * zones / res["zcps"]
    return res


CYCLE_RE = re.compile(r"^cycle=(\d+) time=(\S+) dt=(\S+) zone-cycles/wsec_step=(\S+)")


def parse_log(path):
    """Typical dt and speed from the 'cycle=...' lines of a KHARMA log."""
    cycles, dts, zcps = [], [], []
    with open(path, errors="replace") as f:
        for line in f:
            m = CYCLE_RE.match(line)
            if m:
                cycles.append(int(m.group(1)))
                dts.append(float(m.group(3)))
                zcps.append(float(m.group(4)))
    out = {}
    if len(cycles) >= 6:
        # dt starts tiny and doubles every step until the CFL limit is reached,
        # so use the last quarter of the steps; skip the first steps for speed.
        q = max(len(dts) // 4, 2)
        out["dt"] = float(np.median(dts[-q:]))
        out["zcps"] = float(np.median([z for c, z in zip(cycles, zcps) if c >= 3]))
    return out



# Prediction of the next run's memory
def predict_memory(results, zones_next):
    """Linear fit  memory = a + b * zones  through the completed runs."""
    good = [r for r in results if r["status"] == "ok"]
    if len(good) < 2:
        return None
    z = np.array([r["zones"] for r in good[-3:]], dtype=float)
    m = np.array([r["peak_mem_GB"] for r in good[-3:]]) * 1e9
    b, a = np.polyfit(z, m, 1)
    return a + b * zones_next



# Output
def human_time(s):
    if s is None or not np.isfinite(s):
        return "-"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s/60:.0f} min"
    if s < 2 * 86400:
        return f"{s/3600:.1f} h"
    return f"{s/86400:.1f} days"


def write_outputs(results, args, mem_limit, total_ram, stop_reason):
    out = args.outdir
    keys = ["N", "zones", "status", "peak_mem_GB", "zcps", "dt", "steps_to_tlim",
            "projected_full_run_s", "probe_wall_s", "dump_MB"]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)

    good = [r for r in results if r["status"] == "ok"]
    budget_s = args.budget_hours * 3600
    lines = []
    lines.append(f"Bondi scaling study ({args.dim}D), {args.threads} threads, "
                 f"{args.nlim} steps per probe")
    lines.append(f"RAM: {total_ram/1e9:.1f} GB, memory limit used: "
                 f"{mem_limit/1e9:.1f} GB ({args.mem_frac:.0%})")
    lines.append(f"Projection to t = {args.tlim:g} t_g; budget for one run: "
                 f"{args.budget_hours:g} h")
    lines.append("")
    hdr = (f"{'N':>6} {'zones':>12} {'mem (GB)':>9} {'zone-cyc/s':>11} "
           f"{'dt':>9} {'steps':>9} {'full run':>10} {'dump':>9}  status")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in results:
        lines.append(
            f"{r['N']:>6} {r['zones']:>12,} {r['peak_mem_GB']:>9.2f} "
            f"{r.get('zcps', float('nan')):>11.2e} {r.get('dt', float('nan')):>9.2e} "
            f"{r.get('steps_to_tlim', float('nan')):>9.0f} "
            f"{human_time(r.get('projected_full_run_s')):>10} "
            f"{r.get('dump_MB', float('nan')):>7.1f}MB  {r['status']}")
    lines.append("")
    lines.append(f"Study stopped because: {stop_reason}")
    if good:
        lines.append(f"Largest N that fits in memory (tested): N = {good[-1]['N']}")
        fit = [r for r in good if r.get("projected_full_run_s", np.inf) <= budget_s]
        if fit:
            lines.append(f"Largest N whose full run fits in {args.budget_hours:g} h: "
                         f"N = {fit[-1]['N']} "
                         f"(~{human_time(fit[-1]['projected_full_run_s'])})")
        else:
            lines.append(f"No tested N fits a full run in {args.budget_hours:g} h.")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print("\n" + text)

    if not good:
        return
    N = np.array([r["N"] for r in good], dtype=float)
    mem = np.array([r["peak_mem_GB"] for r in good])
    zcps = np.array([r["zcps"] for r in good])
    proj = np.array([r["projected_full_run_s"] for r in good]) / 3600
    p_time = 3 if args.dim == 2 else 4
    p_mem = 2 if args.dim == 2 else 3

    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].loglog(N, proj, "o-", label="projected full run")
    ax[0].loglog(N, proj[-1] * (N / N[-1]) ** p_time, "k:", label=rf"$\propto N^{p_time}$")
    ax[0].axhline(args.budget_hours, color="C3", ls="--",
                  label=f"budget {args.budget_hours:g} h")
    ax[0].set_xlabel("N"); ax[0].set_ylabel(f"wall time to t={args.tlim:g} (hours)")
    ax[0].legend(fontsize=8)

    ax[1].loglog(N, mem, "s-", color="C1", label="peak memory")
    ax[1].loglog(N, mem[-1] * (N / N[-1]) ** p_mem, "k:", label=rf"$\propto N^{p_mem}$")
    ax[1].axhline(mem_limit / 1e9, color="C3", ls="--", label="memory limit")
    ax[1].axhline(total_ram / 1e9, color="k", ls="-", lw=0.8, label="total RAM")
    ax[1].set_xlabel("N"); ax[1].set_ylabel("peak memory (GB)")
    ax[1].legend(fontsize=8)

    ax[2].semilogx(N, zcps / 1e6, "^-", color="C2")
    ax[2].set_xlabel("N"); ax[2].set_ylabel(r"speed ($10^6$ zone-cycles/s)")
    ax[2].set_ylim(bottom=0)

    fig.suptitle(f"KHARMA Bondi scaling ({args.dim}D, {args.threads} threads)")
    fig.tight_layout()
    fig.savefig(out / "scaling.png", dpi=150)
    print(f"\nwrote {out/'scaling.png'}, {out/'results.csv'}, {out/'summary.txt'}")


# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    kharma = Path(os.environ.get("KHARMA", DEFAULT_KHARMA)).expanduser()
    if not (kharma / "run.sh").exists():
        sys.exit(f"KHARMA not found at {kharma}. Set it with: export KHARMA=/path/to/kharma")
    if not any((kharma / b).exists() for b in ("kharma.host", "kharma.cuda")):
        sys.exit(f"No compiled KHARMA binary in {kharma}. Run make.sh first.")

    args.outdir = args.outdir.expanduser().resolve()
    args.outdir.mkdir(parents=True, exist_ok=True)
    parfile = args.outdir / "bondi.par"
    shutil.copy(kharma / "pars/bondi/bondi.par", parfile)

    total_ram = psutil.virtual_memory().total
    mem_limit = args.mem_frac * total_ram
    ladder = args.ladder or (LADDER_2D if args.dim == 2 else LADDER_3D)

    print(f"KHARMA: {kharma}")
    print(f"Results: {args.outdir}")
    print(f"{args.dim}D ladder: {ladder}")
    print(f"Threads: {args.threads}   RAM: {total_ram/1e9:.1f} GB   "
          f"memory limit: {mem_limit/1e9:.1f} GB")
    print("Close other heavy applications for cleaner measurements.\n")

    results = []
    stop_reason = "all resolutions in the ladder were run"
    for N in ladder:
        _, zones = grid_overrides(N, args.dim)
        pred = predict_memory(results, zones)
        if pred is not None and pred > mem_limit:
            stop_reason = (f"N = {N} would need about {pred/1e9:.1f} GB, "
                           f"above the limit of {mem_limit/1e9:.1f} GB (not run)")
            print(stop_reason)
            break
        extra = f", predicted memory {pred/1e9:.2f} GB" if pred else ""
        print(f"N = {N:5d} ({zones:,} zones{extra}) ... ", end="", flush=True)
        r = run_probe(N, args, kharma, parfile, mem_limit)
        results.append(r)
        print(f"{r['status']}: {r['probe_wall_s']:.1f} s, peak {r['peak_mem_GB']:.2f} GB, "
              f"full run ~{human_time(r.get('projected_full_run_s'))}")
        if r["status"] != "ok":
            stop_reason = f"N = {N}: {r['status']} (see log_{N}.txt)"
            break

    write_outputs(results, args, mem_limit, total_ram, stop_reason)


if __name__ == "__main__":
    main()
