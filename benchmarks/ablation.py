"""Ablation of the ultisim changes we are not sure about: each one on and off, accuracy on REAL ground truth and speed.

    env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py --make-pack   # once: the cases' data
    env -u PYTHONPATH .venv/bin/python benchmarks/ablation.py --list
    env -u PYTHONPATH .venv/bin/python benchmarks/ablation.py --unit full [--quick] [--fits tmp/ablation/fits.json]

Every ultisim variant is an options dict (VARIANTS): {"solver": "world" | "legacy", "world": {World SolverOptions
key=value}}. The full configuration of our branch is
FULL = {"solver": "world", "world": {}} (SolverOptions::fast). Each unit runs one variant on its cases and writes
one JSON. Fits use train only:
  * fit units (run first): MIT Push friction for the World full config (ultibench_cases.fit_log_grid on the 40 train
    pushes), the Reality Check drive (fit_ultisim on train) and the World pad modulus (fit_world on train);
  * World toggles reuse those fitted values frozen, so differences come from the solver option alone;
  * the legacy unit fits its own friction (same fit_log_grid, same train pushes).
Ground truth: MIT Push (real), Reality Check UR12e + 2F-140 (real), copper rings and hex peg (real, run here on
the legacy solver only; their World scenes are scored by benchmarks/ultibench.py), leaning bolt
(analytic), free flight (analytic), M16 bolt seat in the real fixture mesh on the World solver (no measurement:
lateral and tilt against the bore axis, reported as geometry, not reality).
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import ultibench_cases as UC  # noqa: E402
import ultibench as UB  # noqa: E402
from hardware import hardware  # noqa: E402

BIN = str(UC.BIN)
# Vanilla: the legacy per-scene solvers. This build keeps only `mit_push` of them: the legacy ring, peg and leaning
# bolt units need ULTISIM_VANILLA_BIN, a build from before their removal (main 65c5be9 or older), and stop with the
# binary's "unknown mode" error without it.
VANILLA_BIN = os.environ.get("ULTISIM_VANILLA_BIN", BIN)
JOBS = int(os.environ.get("ULTIBENCH_WORLD_JOBS", "8"))

FULL: dict = {"solver": "world", "world": {}}
VARIANTS: dict[str, dict] = {
    "full": FULL,
    "legacy": {"solver": "legacy", "legacy": {}},
    "dhat_0.8mm": {"solver": "world", "world": {"d_hat": 8e-4}},
    "dhat_1.5mm": {"solver": "world", "world": {"d_hat": 1.5e-3}},
    "err_tol_2e-5": {"solver": "world", "world": {"err_tol": 2e-5}},
    "fixed_1ms": {"solver": "world", "world": {"adaptive_dt": 0, "dt_max": 1e-3}},
    "fixed_5ms": {"solver": "world", "world": {"adaptive_dt": 0, "dt_max": 5e-3}},
    "no_multi_fidelity": {"solver": "world", "world": {"multi_fidelity": 0}},
    "friction_3_passes": {"solver": "world", "world": {"friction_passes": 3}},
}
FIT_UNITS = ("fit_push_world", "fit_ur12e")


@functools.cache
def pack() -> dict:
    """The benchmark pack (benchmarks/ultibench.py --make-pack): every case's split items and metadata."""
    return UB.load_pack(UB.PACK_PATH, None)


def kv(d: dict) -> list[str]:
    return [f"{k}={v}" for k, v in d.items()]


# A coupled World replay that finishes takes 7 to 14 s on the Modal CPUs; one that ends in NewtonNotConverged first
# shrinks its step to dt_min = 1e-6 s and can take 30 min to fail. Past this wall limit the episode counts as failed.
REPLAY_TIMEOUT_S = 180.0


def run_bin(args: list[str], stdin: str = "", timeout: float | None = None) -> tuple[bool, str]:
    """A solver failure (non-zero exit, e.g. Newton not converging at a fixed step, or past `timeout`) is a result
    of the ablation: returned as (False, last stderr lines) and recorded, never dropped."""
    try:
        p = subprocess.run([BIN, *args], input=stdin, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"timeout: over {timeout:.0f} s wall"
    if p.returncode != 0:
        if "unknown mode" in p.stderr or "unknown world scene" in p.stderr:  # not a solver failure
            raise RuntimeError(f"{BIN} has no `{' '.join(args[:2])}`: {p.stderr.strip()[-300:]}")
        return False, " | ".join(ln for ln in p.stderr.splitlines() if "panicked" in ln or "failed" in ln) or p.stderr[-400:]
    return True, p.stdout


def per_line(args: list[str], lines: list[str]) -> list[tuple[bool, str]]:
    """One process per line, JOBS at a time, so a solver failure costs only its own trial (failure rate)."""
    with ThreadPoolExecutor(JOBS) as ex:
        outs = list(ex.map(lambda ln: run_bin(args, ln + "\n"), lines))
    return [(ok, o.strip()) for ok, o in outs]


# ---------------------------------------------------------------------------------------------- MIT Push (real)

def push_world(trials: list[dict], world: dict, mu: tuple[float, float]) -> dict:
    lines = []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        tips = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu[0]:.6f} {mu[1]:.6f} {len(tr['tip_xy'])} {tips}")
    t0 = time.perf_counter()
    outs = per_line(["world", "push", *kv(world)], lines)
    wall = time.perf_counter() - t0
    fails = [o for ok, o in outs if not ok]
    keep = [i for i, (ok, _) in enumerate(outs) if ok]
    if not keep:
        return {"failed": fails[0], "n_failed": len(fails), "failure_rate": 1.0, "n": len(trials)}
    trials = [trials[i] for i in keep]
    rows = [[float(v) for v in outs[i][1].split()] for i in keep]
    res = UC.push_errors(trials, [(r[0], r[1], r[2]) for r in rows])
    res.update(n_failed=len(fails), failure_rate=len(fails) / len(outs), first_failure=fails[0] if fails else "")
    res.update(min_gap_mm=min(r[3] for r in rows) * 1e3,
               median_contact_gap_mm=float(np.nanmedian([r[8] for r in rows])) * 1e3,
               per_trial_ms=float(np.mean([r[5] for r in rows])), newton_iters=int(sum(r[6] for r in rows)),
               steps=int(sum(r[7] for r in rows)), n=len(outs), wall_s=wall)
    return res


def push_legacy(trials: list[dict], mu: tuple[float, float]) -> dict:
    """Vanilla: the legacy planar-push solver (`mit_push`, balanced profile)."""
    lines = []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        tips = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu[0]:.6f} {mu[1]:.6f} {len(tr['tip_xy'])} {tips}")
    out = subprocess.check_output([VANILLA_BIN, "mit_push"], input="\n".join(lines) + "\n", text=True).strip().splitlines()
    rows = [[float(v) for v in ln.split()] for ln in out]  # final_x final_y final_th min_gap median_gap steps_per_s wall_ms
    assert len(rows) == len(trials) and all(len(r) == 7 for r in rows), "unexpected vanilla mit_push output"
    r = UC.push_errors(trials, [(x[0], x[1], x[2]) for x in rows])
    r.update(min_gap_mm=min(x[3] for x in rows) * 1e3, median_contact_gap_mm=float(np.nanmedian([x[4] for x in rows])) * 1e3,
             per_trial_ms=float(np.mean([x[6] for x in rows])), n=len(rows))
    return r


def push_split(quick: bool) -> dict[str, list[dict]]:
    return {p: items[:8] if quick else items for p, items in pack()["mit_push"]["items"].items()}


def fit_push_world(quick: bool) -> dict:
    split = push_split(quick)
    grid = UC.MU_GRID[::4] if quick else UC.MU_GRID

    def score(p: dict) -> float:
        r = push_world(split["train"], FULL["world"], (p["mu_table"], p["mu_pusher"]))
        assert "failed" not in r, f"full World config failed on train push: {r}"
        return r["score"]

    return UC.fit_log_grid(score, ["mu_table", "mu_pusher"], grid)


# ---------------------------------------------------------------------------------------------- leaning bolt (analytic)

def lean_world_line(angle: float) -> str:
    b = pack()["leaning_bolt"]["meta"]["bolt"]
    origin, rot = UC.bolt_pose(b, angle)
    com_w = origin + rot @ b["com"]
    pts = UC.bolt_samples(b) - b["com"]
    I = b["inertia"]
    j = 0.5 * np.array([I[1] + I[2] - I[0], I[0] + I[2] - I[1], I[0] + I[1] - I[2]])
    dt = 0.05
    vals = [*com_w, *rot.ravel(), b["mass"], *j, UC.BOLT_MU, UC.BOLT_MU, dt, UC.BOLT_IDLE_S,
            round(UC.BOLT_SETTLE_S / dt), len(pts), *pts.ravel()]
    return " ".join(f"{v:.12g}" for v in vals)


def lean_decode(angle: float, out: list[float], wall_s: float) -> dict:
    """Same metrics as ultibench_cases.bolt_ultisim_world_one."""
    b = pack()["leaning_bolt"]["meta"]["bolt"]
    pts = UC.bolt_samples(b) - b["com"]
    p0, a0 = np.asarray(out[2:5]), np.column_stack([out[5:8], out[8:11], out[11:14]])
    p1, a1 = np.asarray(out[14:17]), np.column_stack([out[17:20], out[20:23], out[23:26]])
    tip_local = np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0, 0]) - b["com"]
    world = p1 + (a1 @ pts.T).T
    tilt = lambda a: UC.bolt_tilt_deg(a / np.linalg.norm(a, axis=0))
    r = {"drift_deg": abs(tilt(a1) - tilt(a0)),
         "tip_slide_mm": float(np.linalg.norm((p1 + a1 @ tip_local) - (p0 + a0 @ tip_local))) * 1e3,
         "min_gap_mm": out[1] * 1e3, "rest_gap_table_mm": float(world[:, 2].min()) * 1e3,
         "rest_gap_wall_mm": float(world[:, 0].min()) * 1e3, "wall_s": wall_s}
    if len(out) > 26:
        r["newton_iters"] = int(out[26])
    return r


def lean(v: dict) -> dict:
    out = {}
    for part, items in pack()["leaning_bolt"]["items"].items():
        rows = {}
        for a in (it["lean_deg"] for it in items):
            t0 = time.perf_counter()
            if v["solver"] == "world":
                ok, txt = run_bin(["world", "leaning_body", *kv(v["world"])], lean_world_line(a) + "\n")
                rows[f"+{a:g}deg"] = lean_decode(a, [float(x) for x in txt.split()], time.perf_counter() - t0) if ok else {"failed": txt}
            else:
                UB.set_bin(VANILLA_BIN)
                rows[f"+{a:g}deg"] = UC.bolt_ultisim_one({"solver": "legacy"}, pack()["leaning_bolt"]["meta"]["bolt"], a)
                UB.set_bin(BIN)
        ok_rows = [r for r in rows.values() if "failed" not in r]
        agg = {k: float(np.mean([r[k] for r in ok_rows])) for k in ok_rows[0] if k != "newton_iters"} if ok_rows else {}
        agg["max_drift_deg"] = max((r["drift_deg"] for r in ok_rows), default=float("nan"))
        agg["failed"] = [k for k, r in rows.items() if "failed" in r]
        agg["per_angle"] = rows
        out[part] = agg
    return out


# ---------------------------------------------------------------------------------------------- free flight (analytic)

def drop(world: dict) -> dict:
    """world_drop_episode: a spinning bolt thrown from (0, 0, 0.25) m at (0.4, 0.1, 0.5) m/s; positions every 10 ms.
    Up to 0.25 s it is in free flight (lowest point > 30 mm above the table), where the exact centre of mass is
    p0 + v0 t + g t^2 / 2."""
    ok, txt = run_bin(["world", "drop", *kv(world)])
    if not ok:
        return {"failed": txt}
    r = json.loads(txt)
    t = 0.01 * np.arange(1, 26)
    exact = np.array([0.0, 0.0, 0.25]) + np.outer(t, [0.4, 0.1, 0.5]) + 0.5 * np.outer(t ** 2, [0.0, 0.0, -9.81])
    err = np.linalg.norm(np.asarray(r["samples"][:25]) - exact, axis=1)
    return {"free_flight_max_err_mm": float(err.max()) * 1e3, "free_flight_err_at_0.25s_mm": float(err[-1]) * 1e3,
            "rest_pos_mm": [x * 1e3 for x in r["samples"][-1]], "steps": r["steps"], "coarse_steps": r["coarse_steps"],
            "newton_iters": r["newton_iters"], "wall_s": r["wall_s"]}


# ---------------------------------------------------------------------------------------------- M16 bolt seat (real mesh)

def seat(world: dict) -> dict:
    """M16x50 bolt dropped 1.5 mm off the bore axis into the real fixture mesh (no measured truth: the real
    bore is 20 mm for a 16 mm shank; lateral and tilt are against the bore axis)."""
    ok, txt = run_bin(["world", "seat:bolt", *kv(world)])
    return json.loads(txt) if ok else {"failed": txt}


# ---------------------------------------------------------------------------------------------- Reality Check UR12e (real)

def rc_module():
    import real_reality_check as R
    return R


def world_replays(ids: list[int], prm: dict, pad_e: float, world: dict) -> tuple[dict, dict, dict]:
    """Coupled World replay, one process per episode: (runs of the episodes that finished, failures, stats)."""
    R = rc_module()
    eps = R.load_episodes()
    with ThreadPoolExecutor(JOBS) as ex:
        outs = list(ex.map(lambda i: run_bin(["real_replay_world", *kv(world)], R.world_line(i, prm, pad_e) + "\n", REPLAY_TIMEOUT_S), ids))
    runs, fails, stats = {}, {}, {}
    for i, (ok, txt) in zip(ids, outs):
        if not ok:
            fails[i] = txt
            continue
        v = np.array(txt.split(), float)
        n = len(eps[i].opening)
        stats[i] = {"wall_ms": float(v[0]), "world_steps": int(v[3])}
        runs[i] = (v[4:n + 4], [bool((v[n + 4:2 * n + 4] > 0.5)[ev.release_cmd]) for ev in eps[i].events])
    return runs, fails, stats


def world_score(ids: list[int], runs: dict, fails: dict, stats: dict) -> dict:
    R = rc_module()
    ok = [i for i in ids if i in runs]
    sc = R.score(ok, runs) if ok else {"failed": next(iter(fails.values()))}
    sc.update(n_failed=len(fails), failure_rate=len(fails) / len(ids), failed_episodes={str(k): v for k, v in fails.items()},
              per_episode_ms=float(np.mean([stats[i]["wall_ms"] for i in ok])) if ok else float("nan"),
              world_steps=int(sum(stats[i]["world_steps"] for i in ok)))
    return sc


WORLD_PAD_E_GRID = (1.0e6, 3.0e6, 10.0e6)  # = real_reality_check.WORLD_PAD_E_GRID


def fit_ur12e(quick: bool) -> dict:
    """Drive on train (fit_ultisim), then the pad modulus on train stop-width error over the episodes the full World
    config finishes (failures counted, not scored)."""
    R = rc_module()
    split = R.make_split()
    train = split["train"][:4] if quick else split["train"]
    prm = R.fit_ultisim(train)
    scores = {}
    for pad_e in WORLD_PAD_E_GRID:
        runs, fails, stats = world_replays(train, prm, pad_e, FULL["world"])
        scores[pad_e] = world_score(train, runs, fails, stats)
        print(f"pad_e {pad_e:.1e}: {scores[pad_e].get('stop_width_mae_mm')} mm, {len(fails)} failed", flush=True)
    pad_e = min(scores, key=lambda k: scores[k].get("stop_width_mae_mm", float("inf")))
    return {"drive": prm, "pad_e": pad_e, "fit_train": {f"{k:.1e}": v for k, v in scores.items()}}


def ur12e_world(world: dict, fits: dict, parts: tuple[str, ...], quick: bool) -> dict:
    R = rc_module()
    split = R.make_split()
    out = {}
    for part in parts:
        ids = split[part][:3] if quick else split[part]
        t0 = time.perf_counter()
        runs, fails, stats = world_replays(ids, fits["ur12e"]["drive"], fits["ur12e"]["pad_e"], world)
        out[part] = world_score(ids, runs, fails, stats)
        out[part]["wall_s"] = time.perf_counter() - t0
    return out


def ur12e_legacy(fits: dict, quick: bool) -> dict:
    """Our quasi-static replay (src/replay.rs replay_episode: exact linkage, identified drive, friction hold)."""
    R = rc_module()
    split = R.make_split()
    out = {}
    for part in ("train", "test", "holdout"):
        ids = split[part][:3] if quick else split[part]
        sc = R.score(ids, R.run_ultisim(ids, fits["ur12e"]["drive"]))
        sc["per_episode_ms"] = float(np.mean([R.WALL_MS[("ultisim", i)] for i in ids]))
        out[part] = sc
    return out


# ---------------------------------------------------------------------------------------------- legacy-only real cases

def ring_legacy() -> dict:
    """Vanilla: the legacy insertion_replay."""
    r = UB.accuracy_unit("copper_rings", "vanilla", {"solver": "legacy"}, VANILLA_BIN, pack()["copper_rings"])
    UB.set_bin(BIN)
    r["fitted"].pop("tried")
    return r


def peg_legacy() -> dict:
    r = UB.accuracy_unit("peg_hex_real", "legacy", {"solver": "legacy"}, VANILLA_BIN, pack()["peg_hex_real"])
    UB.set_bin(BIN)
    return r | {"fitted": r["fitted"]["params"]}


# ---------------------------------------------------------------------------------------------- speed and parity

SPEED_WORLD = ["full", "dhat_0.8mm", "dhat_1.5mm", "err_tol_2e-5", "fixed_1ms", "fixed_5ms", "no_multi_fidelity",
               "friction_3_passes"]


def timed(fn) -> tuple[object, float]:
    t0 = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t0


def speed_suite(fits: dict, quick: bool) -> dict:
    """All variants one after another in ONE process tree on one machine. Per-trial latency: one process, trials
    in sequence (mean wall per trial). Batched throughput: the same scene over JOBS processes (trials per second)."""
    global JOBS
    batch_jobs = JOBS
    s = push_split(quick)
    lat_push, bat_push = s["test"][:4 if quick else 16], s["test"]
    R = rc_module()
    rc_test = R.make_split()["test"][: 2 if quick else None]
    mu = tuple(fits["push_mu"]["params"].values())
    out = {"batch_processes": batch_jobs, "latency_pushes": len(lat_push), "batched_pushes": len(bat_push),
           "ur12e_batched_episodes": len(rc_test), "variants": {}}
    for name in [*SPEED_WORLD, "legacy"]:
        v = VARIANTS[name]
        row = {}
        JOBS = 1
        if v["solver"] == "world":
            r, _ = timed(lambda: push_world(lat_push, v["world"], mu))
            row["push_latency_ms"] = r.get("per_trial_ms", r.get("failed"))
            r, _ = timed(lambda: drop(v["world"]))
            row["free_flight_episode_ms"] = r["wall_s"] * 1e3 if "wall_s" in r else r["failed"]
            r = seat(v["world"])
            row["seat_bolt_ms"] = r["wall_s"] * 1e3 if "wall_s" in r else r["failed"]
            ok, txt = run_bin(["world", "leaning_body", *kv(v["world"])], lean_world_line(3.0) + "\n")
            row["lean_60s_ms"] = float(txt.split()[0]) if ok else txt
            r = ur12e_world(v["world"], fits, ("test",), True)["test"]
            row["ur12e_latency_ms_per_episode"] = r.get("per_episode_ms", r.get("failed"))
            JOBS = batch_jobs
            r, wall = timed(lambda: push_world(bat_push, v["world"], mu))
            row["push_batched_trials_per_s"] = len(bat_push) / wall if "failed" not in r else r["failed"]
            r, wall = timed(lambda: ur12e_world(v["world"], fits, ("test",), quick)["test"])
            row["ur12e_batched_episodes_per_s"] = len(rc_test) / wall if "failed" not in r else r["failed"]
        else:
            r = push_legacy(lat_push, mu)
            row["push_latency_ms"] = r["per_trial_ms"]
            row["lean_60s_ms"] = timed(lambda: UC.bolt_ultisim_one({}, pack()["leaning_bolt"]["meta"]["bolt"], 3.0))[1] * 1e3
            r = R.score(rc_test[:1], R.run_ultisim(rc_test[:1], fits["ur12e"]["drive"]))
            row["ur12e_latency_ms_per_episode"] = R.WALL_MS[("ultisim", rc_test[0])]
        out["variants"][name] = row
        JOBS = batch_jobs
        print(name, row, flush=True)
    return out


def parity() -> dict:
    """Deterministic small unit run both locally and on Modal: same binary inputs, compare outputs."""
    return {"push": push_world(push_split(True)["test"], FULL["world"], (0.3, 0.25)), "free_flight": drop(FULL["world"]),
            "seat_bolt": seat(FULL["world"]), "lean_test": lean(FULL)["test"]}


# ---------------------------------------------------------------------------------------------- units

def unit_names() -> list[str]:
    return [*FIT_UNITS, *VARIANTS]


def run_unit(name: str, fits: dict, quick: bool) -> dict:
    t0 = time.perf_counter()
    if name == "speed":
        res = {"speed": speed_suite(fits, quick)}
    elif name == "parity":
        res = {"parity": parity()}
    elif name == "fit_push_world":
        res = {"push_mu": fit_push_world(quick)}
    elif name == "fit_ur12e":
        res = {"ur12e": fit_ur12e(quick)}
    else:
        v = VARIANTS[name]
        res = {"options": v}
        if v["solver"] == "legacy":
            split = push_split(quick)
            fit = UC.fit_log_grid(lambda p: push_legacy(split["train"], (p["mu_table"], p["mu_pusher"]))["score"],
                                  ["mu_table", "mu_pusher"], UC.MU_GRID[::4] if quick else UC.MU_GRID)
            res["mit_push"] = {p: push_legacy(split[p], tuple(fit["params"].values())) for p in ("train", "test", "holdout")} | {"fitted": fit}
            res["leaning_bolt"] = lean(v)
            res["ur12e_replay"] = ur12e_legacy(fits, quick)
            if not quick:
                res["copper_rings"] = ring_legacy()
                res["peg_hex_real"] = peg_legacy()
        else:
            split = push_split(quick)
            mu = tuple(fits["push_mu"]["params"].values())
            res["mit_push"] = {p: push_world(split[p], v["world"], mu) for p in (("train", "test", "holdout") if name == "full" else ("test", "holdout"))}
            res["mit_push"]["fitted_mu"] = list(mu)
            res["leaning_bolt"] = lean(v)
            res["free_flight"] = drop(v["world"])
            res["seat_bolt"] = seat(v["world"])
            parts = ("train", "test", "holdout") if name == "full" else ("test", "holdout")
            res["ur12e_replay"] = ur12e_world(v["world"], fits, parts, quick)
    res["unit_wall_s"] = time.perf_counter() - t0
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--unit", default="")
    ap.add_argument("--quick", action="store_true", help="small subsets, to debug locally")
    ap.add_argument("--fits", default="", help="JSON with the fit units' results (push_mu, ur12e)")
    ap.add_argument("--out", default="", help="unit result JSON (default tmp/ablation/<unit>.json)")
    ap.add_argument("--machine", default="")
    args = ap.parse_args()
    if args.list:
        print("\n".join(unit_names()))
        return
    fits = json.loads(Path(args.fits).read_text()) if args.fits else {}
    hw = hardware(args.machine, world_processes_per_case=JOBS)
    res = run_unit(args.unit, fits, args.quick)
    hw["load_avg_end"] = list(os.getloadavg())
    out = Path(args.out or ROOT / "tmp" / "ablation" / f"{args.unit}{'_quick' if args.quick else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"unit": args.unit, "quick": args.quick, "hardware": hw, "result": res}, indent=1, default=float) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
