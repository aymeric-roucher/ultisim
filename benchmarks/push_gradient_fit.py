"""MIT Push friction fitted by gradient descent through the World's discrete adjoint.

The gradient of the normalised final-pose error e = |SE(2) error| / max(d_real, 5 mm) (UltiBench
similarity = 1 - e) with respect to (mu_table, mu_pusher) comes from `ultisim_bench world
push_grad` (implicit-function-theorem adjoint per step, chained backwards, friction anchors in the
state, lagged normal force and slip speed differentiated). Steps:

  1. Adjoint against central finite differences of the same differentiable forward model on
     three UltiBench MIT Push TRAINING pushes, both lag modes.
  2. Gradient descent in log(mu) on the mean e over the 20 TRAINING pushes (rep=0000,
     s in {0, .2, .4, .6, .8}) with a backtracking step. Held-out pushes are never used to fit.
  3. The fitted values and the grid fit of benchmarks/solver_ablation.py (0.45, 0.25) evaluated
     with the fast production config on the training and the 191 held-out pushes.

Usage:
  env -u PYTHONPATH .venv/bin/python benchmarks/push_gradient_fit.py --ultibench PATH_TO_ultibench.py
Writes benchmarks/results_push_gradient_fit.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from solver_ablation import BIN, N_PROC, hardware, load_ultibench, run_push

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "results_push_gradient_fit.json"
# Differentiable forward model: one step per recorded sample (about 4 ms, dt_max above every period), fixed kappa, dense solve,
# tight Newton from the predictor, one friction pass.
DIFF_OPTS = ["base=reference", "dt_max=0.0045", "friction_passes=1", "adaptive_kappa=0", "newton_tol_v=3e-8",
             "max_newton=200", "newton_start=predictor", "max_kin_rounds=1000"]
KAPPA = 5.0e4
GRID_FIT = (0.45, 0.25)


def d_norm(ub, tr: dict) -> float:
    init, gt = tr["obj_init"], tr["obj_final"]
    d_real = math.hypot(math.hypot(gt[0] - init[0], gt[1] - init[1]), 0.045 * abs(ub.wrap_angle(float(gt[2] - init[2]))))
    return max(d_real, 0.005)


def run_grad(ub, trials: list[dict], mu: tuple[float, float], mode: str = "differentiated") -> np.ndarray:
    """Rows: e, de/dmu_table, de/dmu_pusher, x, y, th, newton, steps, wall_ms."""
    lines = []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        gx, gy, gth = tr["obj_final"]
        flat = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu[0]:.10f} {mu[1]:.10f} {KAPPA} {gx:.8f} {gy:.8f} {gth:.8f} "
                     f"{d_norm(ub, tr):.10f} {len(tr['tip_xy'])} {flat}")
    chunks = [lines[i::N_PROC] for i in range(N_PROC)]
    env = {**os.environ, "LAG_MODE": mode}

    def run(c: list[str]) -> list[str]:
        if not c:
            return []
        return subprocess.check_output([str(BIN), "world", "push_grad", *DIFF_OPTS], input="\n".join(c) + "\n", text=True, env=env).strip().splitlines()

    with ThreadPoolExecutor(N_PROC) as ex:
        outs = list(ex.map(run, chunks))
    rows = [""] * len(lines)
    for i in range(N_PROC):
        for j, ln in enumerate(outs[i]):
            rows[i + j * N_PROC] = ln
    return np.array([[float(v) for v in r.split()] for r in rows])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ultibench", type=Path, required=True, help="path to UltiBench (benchmarks/ultibench.py on main)")
    ap.add_argument("--iters", type=int, default=12)
    args = ap.parse_args()
    ub = load_ultibench(args.ultibench)
    hw_start = hardware(N_PROC)
    train, test = ub.load_mit_push_unsubsampled()
    assert all("rep=0000" in t["name"] for t in train) and not any("rep=0000" in t["name"] for t in test)
    print(f"MIT Push: {len(train)} train, {len(test)} held-out", flush=True)

    # 1. Adjoint against central finite differences of the same forward model.
    mu0 = (0.3, 0.2)
    check = []
    probe = [train[0], train[7], train[14]]
    for mode in ("frozen", "differentiated"):
        t0 = time.time()
        g = run_grad(ub, probe, mu0, mode)
        t_adj = time.time() - t0
        for k, name in enumerate(("mu_table", "mu_pusher")):
            d = 1e-3 * mu0[k]
            mp = list(mu0)
            mm = list(mu0)
            mp[k] += d
            mm[k] -= d
            fd = (run_grad(ub, probe, tuple(mp), mode)[:, 0] - run_grad(ub, probe, tuple(mm), mode)[:, 0]) / (2 * d)
            for i, tr in enumerate(probe):
                rel = abs(g[i, 1 + k] - fd[i]) / max(abs(fd[i]), 1e-12)
                check.append({"trial": tr["name"], "mode": mode, "param": name, "adjoint": g[i, 1 + k], "fd": fd[i], "rel_err": rel})
                print(f"  check {mode:14s} {name:9s} {tr['name'][:60]}: adjoint {g[i, 1 + k]:+.6e} fd {fd[i]:+.6e} rel {rel:.2e}", flush=True)
        print(f"  {mode}: forward+adjoint for {len(probe)} pushes in {t_adj:.1f}s, newton/step {g[:, 6].sum() / g[:, 7].sum():.2f}", flush=True)

    # 2. Gradient descent in u = log(mu) on the mean training error.
    def loss_grad(mu: tuple[float, float]) -> tuple[float, np.ndarray, np.ndarray]:
        r = run_grad(ub, train, mu)
        return float(r[:, 0].mean()), r[:, 1:3].mean(axis=0) * np.array(mu), r

    start = (0.2, 0.4)
    u = np.log(np.array(start))
    lr = 0.5
    loss, gu, r = loss_grad(tuple(np.exp(u)))
    path = [{"mu": list(np.exp(u)), "train_mean_e": loss, "train_sim_pct": float(np.mean(np.maximum(0, 1 - r[:, 0])) * 100), "grad_log": list(gu)}]
    print(f"  iter 0: mu {np.exp(u)} mean e {loss:.5f} grad(log mu) {gu}", flush=True)
    t_fit = time.time()
    newton_fit = r[:, 6].sum()
    for it in range(1, args.iters + 1):
        accepted = False
        while lr > 1e-4:
            u_try = u - lr * gu / max(np.linalg.norm(gu), 1e-12) * min(np.linalg.norm(gu), 1.0)
            l_try, g_try, r_try = loss_grad(tuple(np.exp(u_try)))
            newton_fit += r_try[:, 6].sum()
            if l_try < loss:
                u, loss, gu, r = u_try, l_try, g_try, r_try
                lr *= 1.5
                accepted = True
                break
            lr *= 0.3
        path.append({"mu": list(np.exp(u)), "train_mean_e": loss, "train_sim_pct": float(np.mean(np.maximum(0, 1 - r[:, 0])) * 100), "grad_log": list(gu), "lr": lr})
        print(f"  iter {it}: mu {np.exp(u)} mean e {loss:.5f} grad(log mu) {gu} lr {lr:.3g} accepted {accepted}", flush=True)
        if not accepted:
            break
    fit_s = time.time() - t_fit
    mu_fit = tuple(float(v) for v in np.exp(u))

    # 3. Fast production config on train and held-out, gradient fit against grid fit.
    evals = {}
    for name, mu in (("gradient", mu_fit), ("grid", GRID_FIT)):
        tr_res = run_push(ub, train, mu, ["base=fast"])
        te_res = run_push(ub, test, mu, ["base=fast"])
        evals[name] = {"mu_table_pusher": list(mu),
                       "train_similarity_pct": float(np.mean([p["sim"] for p in tr_res])),
                       "heldout_similarity_pct": float(np.mean([p["sim"] for p in te_res])),
                       "heldout_pos_rmse_mm": float(np.sqrt(np.mean([p["pos_mm"] ** 2 for p in te_res]))),
                       "heldout_yaw_rmse_deg": float(np.sqrt(np.mean([p["yaw_deg"] ** 2 for p in te_res])))}
        print(f"  {name}: mu {mu} train sim {evals[name]['train_similarity_pct']:.2f}% held-out sim {evals[name]['heldout_similarity_pct']:.2f}%", flush=True)
    OUT.write_text(json.dumps({"description": __doc__, "hardware": {**hw_start, "load_avg_at_end": hardware(N_PROC)["load_avg_1_5_15"]}, "diff_opts": DIFF_OPTS, "kappa": KAPPA, "check": check,
                               "start": list(start), "path": path, "fit_wall_s": fit_s, "fit_newton_iters": float(newton_fit),
                               "eval_fast_config": evals}, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
