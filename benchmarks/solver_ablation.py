"""Solver speed-optimisation ablation for the monolithic World (src/world.rs).

Every speed optimisation is a key=value option of `ultisim_bench world <scene> ...`
(see SolverOptions::from_kv). Configurations: the full-fine reference, the full fast config, and
the fast config with ONE optimisation removed (or swapped) at a time. For each we report the
speedup against the reference and the accuracy cost against the reference and against real
ground truth:

  * MIT Push held-out real pushes (UltiBench regime 1 split: rep=0001, unseen s), SE(2)
    similarity and final pose error. Friction (mu_table, mu_pusher) is fitted ONCE on the 20
    UltiBench training pushes (rep=0000, s in {0,.2,.4,.6,.8}) with the fast config and then
    frozen for every configuration, so differences come from the solver only.
  * Leaning M24x70 bolt, 12 tilts (UltiBench regime 4), 60 s idle: real drift is 0 deg and the
    real resting gap is 0 mm.
  * Bolt throw-and-land episode (no ground truth): trajectory deviation from the reference.
  * FEM pad pinch (no ground truth): grip force and slip deviation from the reference.

Usage:
  env -u PYTHONPATH .venv/bin/python benchmarks/solver_ablation.py --ultibench PATH_TO_ultibench.py
Writes benchmarks/results_solver_ablation.json.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "ultisim_bench"
OUT = ROOT / "benchmarks" / "results_solver_ablation.json"

CONFIGS: list[tuple[str, list[str]]] = [
    ("reference (fixed 1 ms, dense, tight Newton, 3 friction passes, no multi-fidelity)", ["base=reference"]),
    ("fast (all optimisations)", ["base=fast"]),
    ("fast - multi-fidelity", ["base=fast", "multi_fidelity=0"]),
    ("fast, multi-fidelity margin 2 mm", ["base=fast", "multi_fidelity=0.002"]),
    ("fast, multi-fidelity margin 20 mm", ["base=fast", "multi_fidelity=0.02"]),
    ("fast - adaptive dt (fixed 1 ms)", ["base=fast", "adaptive_dt=0", "dt_max=0.001"]),
    ("fast, adaptive err_tol 2e-5 m", ["base=fast", "err_tol=2e-5"]),
    ("fast - PCG (dense Cholesky)", ["base=fast", "linear=dense"]),
    ("fast, Jacobi 3x3 preconditioner", ["base=fast", "linear=pcg", "precond=jacobi3"]),
    ("fast, PCG tol 1e-10", ["base=fast", "linear=pcg", "pcg_tol=1e-10"]),
    ("fast - lagged friction (3 passes)", ["base=fast", "friction_passes=3"]),
    ("fast - loose Newton (tight tol 5e-7 m/s)", ["base=fast", "newton_tol_v=5e-7"]),
]

LEAN_TILTS = [2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0]
N_PROC = 8


def hardware(cores_used: int) -> dict:
    """Machine, cores used and load averages (1, 5, 15 min) at call time, for every results file."""
    import os
    import platform
    if platform.system() == "Darwin":
        q = lambda k: subprocess.check_output(["sysctl", "-n", k], text=True).strip()
        machine = f"{q('machdep.cpu.brand_string')} laptop ({q('hw.model')})"
    else:
        machine = f"{platform.system()} {platform.machine()} ({platform.processor() or 'unknown cpu'})"
    return {"machine": machine, "cpu_count": os.cpu_count(), "cores_used": cores_used, "load_avg_1_5_15": list(os.getloadavg())}


def load_ultibench(path: Path):
    spec = importlib.util.spec_from_file_location("ultibench", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "benchmarks"))
    spec.loader.exec_module(mod)
    return mod


def run_world(scene: str, opts: list[str], stdin: str | None = None) -> str:
    return subprocess.check_output([str(BIN), "world", scene, *opts], input=stdin, text=True)


def run_world_json(scene: str, opts: list[str]) -> dict:
    """A solver failure (Newton not converging at a fixed step) is a result of the ablation: record it."""
    p = subprocess.run([str(BIN), "world", scene, *opts], capture_output=True, text=True)
    if p.returncode != 0:
        msg = [ln for ln in p.stderr.splitlines() if "failed" in ln or "panicked" in ln]
        return {"failed": " | ".join(msg) or p.stderr[-300:]}
    return json.loads(p.stdout)


def push_lines(trials: list[dict], mu_t: float, mu_p: float) -> list[str]:
    lines = []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        flat = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu_t:.4f} {mu_p:.4f} {len(tr['tip_xy'])} {flat}")
    return lines


def run_push(ub, trials: list[dict], mu: tuple[float, float], opts: list[str]) -> list[dict]:
    lines = push_lines(trials, *mu)
    chunks = [lines[i::N_PROC] for i in range(N_PROC)]
    with ThreadPoolExecutor(N_PROC) as ex:
        outs = list(ex.map(lambda c: run_world("push", opts, "\n".join(c) + "\n").strip().splitlines() if c else [], chunks))
    rows: list[str] = [""] * len(lines)
    for i in range(N_PROC):
        for j, ln in enumerate(outs[i]):
            rows[i + j * N_PROC] = ln
    res = []
    for tr, ln in zip(trials, rows):
        fx, fy, fth, gap, _sps, wall_ms, newton, steps = [float(x) for x in ln.split()]
        sim, pos_mm, yaw_deg = ub.se2_similarity_pct(tr["obj_init"], tr["obj_final"], (fx, fy), fth)
        res.append({"x": fx, "y": fy, "th": fth, "sim": sim, "pos_mm": pos_mm, "yaw_deg": yaw_deg,
                    "min_gap_m": gap, "wall_ms": wall_ms, "newton": newton, "steps": steps})
    return res


def fit_push_mu(ub, train: list[dict]) -> tuple[tuple[float, float], list[dict]]:
    grid = []
    for mu_t in (0.20, 0.30, 0.45):
        for mu_p in (0.08, 0.15, 0.25, 0.40):
            r = run_push(ub, train, (mu_t, mu_p), ["base=fast"])
            grid.append({"mu_table": mu_t, "mu_pusher": mu_p, "train_similarity_pct": float(np.mean([p["sim"] for p in r]))})
            print(f"  fit mu_t={mu_t} mu_p={mu_p}: train sim {grid[-1]['train_similarity_pct']:.2f}", flush=True)
    best = max(grid, key=lambda g: g["train_similarity_pct"])
    return (best["mu_table"], best["mu_pusher"]), grid


def run_lean(opts: list[str]) -> list[dict]:
    with ThreadPoolExecutor(N_PROC) as ex:
        outs = list(ex.map(lambda t: json.loads(run_world(f"lean:{t}", opts)), LEAN_TILTS))
    return [{"tilt_deg": t, **o} for t, o in zip(LEAN_TILTS, outs)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultibench", type=Path, required=True, help="path to UltiBench (benchmarks/ultibench.py on main)")
    ap.add_argument("--max-test", type=int, default=0, help="limit held-out pushes (0 = all)")
    args = ap.parse_args()
    ub = load_ultibench(args.ultibench)
    hw_start = hardware(N_PROC)
    train, test = ub.load_mit_push_unsubsampled()
    if args.max_test:
        test = test[: args.max_test]
    print(f"MIT Push: {len(train)} train, {len(test)} held-out test pushes", flush=True)
    mu, grid = fit_push_mu(ub, train)
    print(f"fitted mu (table, pusher) = {mu}", flush=True)

    results = []
    ref = None
    for name, opts in CONFIGS:
        t0 = time.time()
        push = run_push(ub, test, mu, opts)
        lean = run_lean(opts)
        drop = run_world_json("drop", opts)
        pinch = run_world_json("pinch:0.8:0.4", opts)
        entry = {"name": name, "opts": opts, "push": push, "lean": lean, "drop": drop, "pinch": pinch,
                 "elapsed_s": time.time() - t0}
        results.append(entry)
        if ref is None:
            ref = entry
        print(f"{name}: done in {entry['elapsed_s']:.1f}s", flush=True)

    def summarize(e: dict) -> dict:
        push_wall = sum(p["wall_ms"] for p in e["push"]) / 1e3
        ref_push_wall = sum(p["wall_ms"] for p in ref["push"]) / 1e3
        lean_wall = sum(l["wall_s"] for l in e["lean"])
        ref_lean_wall = sum(l["wall_s"] for l in ref["lean"])
        dev_push_mm = [math.hypot(p["x"] - q["x"], p["y"] - q["y"]) * 1e3 for p, q in zip(e["push"], ref["push"])]
        nan = float("nan")
        drop_ok = "failed" not in e["drop"]
        pinch_ok = "failed" not in e["pinch"]
        # Flight = first 25 samples (0 to 0.25 s, before landing at about 0.27 s). After landing the
        # tumble is chaotic, so only the final rest position is compared.
        dev_flight_mm = max(math.dist(a, b) for a, b in zip(e["drop"]["samples"][:25], ref["drop"]["samples"][:25])) * 1e3 if drop_ok else nan
        dev_final_mm = math.dist(e["drop"]["samples"][-1], ref["drop"]["samples"][-1]) * 1e3 if drop_ok else nan
        return {
            "name": e["name"],
            "opts": " ".join(e["opts"]),
            "speedup_push": ref_push_wall / push_wall,
            "speedup_lean": ref_lean_wall / lean_wall,
            "speedup_drop": ref["drop"]["wall_s"] / e["drop"]["wall_s"] if drop_ok else nan,
            "speedup_pinch": ref["pinch"]["wall_s"] / e["pinch"]["wall_s"] if pinch_ok else nan,
            "failures": {k: e[k]["failed"] for k in ("drop", "pinch") if "failed" in e[k]},
            "push_wall_s": push_wall,
            # Wall time is noisy when other jobs load the machine; Newton iteration counts are a
            # deterministic work measure (one Newton iteration = assemble + linear solve + line search).
            "newton_ratio_push": sum(p["newton"] for p in ref["push"]) / sum(p["newton"] for p in e["push"]),
            "newton_ratio_lean": sum(l["newton_iters"] for l in ref["lean"]) / sum(l["newton_iters"] for l in e["lean"]),
            "push_real_similarity_pct": float(np.mean([p["sim"] for p in e["push"]])),
            "push_real_pos_rmse_mm": float(np.sqrt(np.mean([p["pos_mm"] ** 2 for p in e["push"]]))),
            "push_real_yaw_rmse_deg": float(np.sqrt(np.mean([p["yaw_deg"] ** 2 for p in e["push"]]))),
            "push_dev_vs_ref_mean_mm": float(np.mean(dev_push_mm)),
            "push_dev_vs_ref_max_mm": float(np.max(dev_push_mm)),
            "push_min_gap_m": float(min(p["min_gap_m"] for p in e["push"])),
            "lean_real_max_drift_deg": float(max(l["drift_deg"] for l in e["lean"])),
            "lean_real_max_rest_gap_mm": float(max(l["rest_gap_max_m"] for l in e["lean"]) * 1e3),
            "lean_min_gap_m": float(min(l["min_gap_m"] for l in e["lean"])),
            "drop_flight_dev_vs_ref_max_mm": dev_flight_mm,
            "drop_final_dev_vs_ref_mm": dev_final_mm,
            "pinch_force_n": e["pinch"]["normal_force_n"] if pinch_ok else nan,
            "pinch_force_dev_vs_ref_pct": 100.0 * abs(e["pinch"]["normal_force_n"] / ref["pinch"]["normal_force_n"] - 1.0) if pinch_ok else nan,
            "pinch_slip_mm": e["pinch"]["bolt_slip_mm"] if pinch_ok else nan,
        }

    table = [summarize(e) for e in results]
    OUT.write_text(json.dumps({
        "description": __doc__,
        "hardware": {**hw_start, "load_avg_at_end": list(hardware(N_PROC)["load_avg_1_5_15"])},
        "mit_push_fit": {"mu_table_pusher": mu, "grid": grid, "n_train": len(train), "n_test": len(test)},
        "lean_tilts_deg": LEAN_TILTS,
        "table": table,
        "raw": results,
    }, indent=1))
    cols = ["speedup_push", "speedup_lean", "speedup_drop", "speedup_pinch", "push_real_similarity_pct",
            "push_real_pos_rmse_mm", "push_dev_vs_ref_mean_mm", "lean_real_max_drift_deg",
            "lean_real_max_rest_gap_mm", "drop_flight_dev_vs_ref_max_mm", "drop_final_dev_vs_ref_mm", "pinch_force_dev_vs_ref_pct"]
    print("| config | " + " | ".join(cols) + " |")
    for row in table:
        print(f"| {row['name']} | " + " | ".join(f"{row[c]:.4g}" for c in cols) + f" | {row['failures'] or ''}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
