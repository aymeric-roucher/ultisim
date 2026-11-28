"""Spread benchmark: does ultisim predict the SPREAD of real outcomes, calibrated on training data only?

    cargo build --release --bin ultisim_bench
    env -u PYTHONPATH .venv/bin/python benchmarks/spread.py            # all regimes
    env -u PYTHONPATH .venv/bin/python benchmarks/spread.py ur12e push  # a subset
    env -u PYTHONPATH .venv/bin/python benchmarks/spread.py --merge     # merge benchmarks/results_spread/*.json

Writes benchmarks/results_spread/<regime>.json and merges them into benchmarks/results_spread.json; each
regime logs its hardware (machine, cores, load average). SPREAD_PROCS sets the bench processes (default: all cores).

Method, per regime: fit the parameters SEPARATELY on every training episode (coordinate search on that
episode's own error). The set of per-episode fits is the population (between-episode) distribution: the
predictive draws a training episode's parameter vector at random (correlations kept), plus part tolerances
and placement noise. Bootstrap over training episodes gives the uncertainty of the population mean.
The point estimate is one pooled fit on all training episodes. Every test episode is then predicted with
N samples (ultisim: World::fork_run from one snapshot for pushes; the replay for the UR12e cell) and scored:
  binary outcomes: Brier score and a reliability table;
  continuous outcomes: coverage of the central 50 % and 90 % predictive intervals, and their mean width.
Baselines: point-estimate ultisim (zero-width interval), point estimate plus the training residual quantiles,
and MuJoCo given the same per-episode fitting and sampling of its own parameters.
"""
from __future__ import annotations

import io
import json
import math
import os
import platform
import resource
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_reality_check as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "ultisim_bench"
DATA = ROOT / "data"
RESULTS = ROOT / "benchmarks" / "results_spread.json"
PARTS = ROOT / "benchmarks" / "results_spread"  # one file per regime, merged into RESULTS
SEED = 20261128
LEVELS = (0.5, 0.9)

# --------------------------------------------------------------------------- simulator calls and hardware

PROCS = int(os.environ.get("SPREAD_PROCS", os.cpu_count() or 1))


def bench(mode: str, lines: list[str], args: tuple[str, ...] = ()) -> list[str]:
    """Run `ultisim_bench <mode>` on stdin lines over PROCS processes (round-robin), one output line per input."""
    chunks = [c for c in (list(range(k, len(lines), PROCS)) for k in range(PROCS)) if c]
    ps = [subprocess.Popen([str(BIN), mode, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in chunks]
    outs = [p.communicate("\n".join(lines[i] for i in c) + "\n")[0].strip().split("\n") for p, c in zip(ps, chunks)]
    for p in ps:
        if p.returncode != 0:
            raise RuntimeError(f"ultisim_bench {mode} failed with exit code {p.returncode}")
    res = [""] * len(lines)
    for c, out in zip(chunks, outs):
        assert len(out) == len(c), f"{mode}: {len(out)} output lines for {len(c)} inputs"
        for i, line in zip(c, out):
            res[i] = line
    return res


def hardware(load_start: list[float]) -> dict:
    """Where the numbers came from: machine, cores used, load average at start and end of the regime."""
    if platform.system() == "Darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
        machine = f"{cpu} laptop (macOS {platform.machine()})"
    else:
        cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                    if ln.startswith("model name")), platform.processor())
        gpu = "no GPU"
        if shutil.which("nvidia-smi"):
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                 text=True, check=True).stdout.strip()
        kind = f"Modal container, GPU {gpu}" if "MODAL_TASK_ID" in os.environ else f"Linux host, GPU {gpu}"
        machine = f"{kind}, CPU {cpu} (Linux {platform.machine()})"
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {"machine": machine, "cpu_cores_available": cores, "bench_processes": PROCS,
            "loadavg_1_5_15_start": load_start, "loadavg_1_5_15_end": list(os.getloadavg())}


# --------------------------------------------------------------------------- calibration metrics


def cpu_s() -> float:
    """CPU seconds of this process plus its finished children (the machine is shared: wall time is noisy)."""
    me, ch = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + ch.ru_utime + ch.ru_stime


def interval_coverage(samples: np.ndarray, real: np.ndarray) -> dict:
    """samples (n_cases, n_samples), real (n_cases,): central-interval coverage and mean width per level."""
    out = {"n": int(len(real))}
    for lv in LEVELS:
        lo = np.quantile(samples, 0.5 - lv / 2, axis=1)
        hi = np.quantile(samples, 0.5 + lv / 2, axis=1)
        out[f"coverage_{int(lv * 100)}"] = float(np.mean((real >= lo) & (real <= hi)))
        out[f"width_{int(lv * 100)}"] = float(np.mean(hi - lo))
    out["median_abs_err"] = float(np.median(np.abs(np.median(samples, axis=1) - real)))
    return out


def binary_calibration(p: np.ndarray, y: np.ndarray, bins: int = 5) -> dict:
    """Brier score and reliability table (predicted probability bins vs real frequency)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    table = []
    edges = np.linspace(0.0, 1.0, bins + 1)
    for k in range(bins):
        m = (p >= edges[k]) & ((p < edges[k + 1]) if k < bins - 1 else (p <= 1.0))
        if m.any():
            table.append({"bin": [float(edges[k]), float(edges[k + 1])], "n": int(m.sum()),
                          "mean_predicted": float(p[m].mean()), "real_frequency": float(y[m].mean())})
    return {"n": int(len(y)), "brier": float(np.mean((p - y) ** 2)), "base_rate": float(y.mean()),
            "brier_of_base_rate": float(np.mean((y.mean() - y) ** 2)), "reliability": table}


def residual_band(point_pred: np.ndarray, train_resid: np.ndarray) -> np.ndarray:
    """Point prediction plus the empirical training residuals, as a sample matrix for interval_coverage."""
    return point_pred[:, None] + np.asarray(train_resid)[None, :]


def summarize(name: str, vals: np.ndarray) -> dict:
    vals = np.asarray(vals, float)
    return {"param": name, "mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
            "q05": float(np.quantile(vals, 0.05)), "q50": float(np.median(vals)), "q95": float(np.quantile(vals, 0.95))}


def bootstrap_mean_ci(vals: np.ndarray, rng: np.random.Generator, n_boot: int = 2000) -> list[float]:
    vals = np.asarray(vals, float)
    means = np.array([rng.choice(vals, len(vals)).mean() for _ in range(n_boot)])
    return [float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))]


def posterior_table(fits: list[dict], keys: tuple[str, ...], rng: np.random.Generator) -> list[dict]:
    rows = []
    for k in keys:
        row = summarize(k, np.array([f[k] for f in fits]))
        row["mean_ci90_bootstrap"] = bootstrap_mean_ci(np.array([f[k] for f in fits]), rng)
        rows.append(row)
    return rows


def coordinate_search(n_items: int, start: dict, grids: dict, cost, passes: int) -> list[dict]:
    """Independent coordinate search for each item. cost(list of n_items param dicts) -> (n_items,) errors."""
    prm = [dict(start) for _ in range(n_items)]
    best = np.asarray(cost(prm), float)
    for _ in range(passes):
        for k, grid in grids.items():
            for v in grid:
                trial = [{**p, k: float(v)} for p in prm]
                c = np.asarray(cost(trial), float)
                for i in np.flatnonzero(c < best - 1e-12):
                    best[i], prm[i] = c[i], trial[i]
    return prm


# --------------------------------------------------------------------------- UR12e + 2F-140 real cell

UR_TRAIN_RECORDINGS = 25  # UltiBench main f796890: the first 25 sorted recordings train, the other 36 test
UR_SAMPLES = 64
# ISO limits of the grasped dimension (m), used as uniform part-to-part tolerance:
#   tray bolt M30x100, ISO 4017 thread 6g major diameter (ISO 965-1: es -0.053 mm, Td 0.425 mm at P 3.5);
#   nut M30, ISO 4032 width across flats s = 46.00 max, 45.00 min.
# The fasteners manifest (rc_engine/assets/fasteners/manifest.json) gives nominal sizes and the standard only.
UR_TOLERANCE = {"tray_bolt": (0.029522, 0.029947), "nut": (0.045000, 0.046000)}
UR_TOL_SOURCE = ("ISO 965-1 6g (bolt major diameter) and ISO 4032 across flats (nut), values as recalled, "
                 "not checked against the standard text; the fasteners manifest has nominal sizes only")
UR_KEYS = R.ULTI_KEYS


def ur_split() -> dict[str, list[int]]:
    return R.make_split(UR_TRAIN_RECORDINGS)


def ur_replay(entries: list[tuple[int, dict, float]], substeps: int = 50) -> list[tuple[np.ndarray, list[bool]]]:
    """entries: (episode, drive params with optional mu, part width (m)). One replay each."""
    eps, pls = R.load_episodes(), R.placements()
    lines = []
    for i, prm, width in entries:
        e, pl = eps[i], pls[i]
        n = len(e.opening)
        w = np.where(pl.width > 0.0, width, 0.0)
        head = [prm["delay_s"], prm["v_close"], prm["v_open"], prm["accel"], R.STROKE, prm["squeeze_m"],
                R.GRIP_FORCE_N, R.part_mass(e.group), prm.get("mu", R.ULTISIM_MU), R.PARTS[e.group]["half_height"],
                substeps, e.opening[0], 0, n]
        body = np.column_stack([e.q, e.cmd, w, pl.part_pos, pl.supported.astype(float)]).ravel()
        lines.append(" ".join(f"{v:.9g}" for v in [*head, *body]))
    out = bench("real_replay", lines)
    res = []
    for (i, *_), line in zip(entries, out):
        v = np.array(line.split(), float)
        n = len(eps[i].opening)
        held = v[n + 1:2 * n + 1] > 0.5
        res.append((v[1:n + 1], [bool(held[ev.release_cmd]) for ev in eps[i].events]))
    return res


def ur_rmse(i: int, opening: np.ndarray) -> float:
    return float(np.sqrt(np.mean((opening - R.load_episodes()[i].opening) ** 2)))


def grasp_outcomes(i: int, opening: np.ndarray, held: list[bool], real: bool = False) -> list[dict]:
    """Per grasp: stop width (mm), close and open crossing times (s), held at the real open onset."""
    e = R.load_episodes()[i]
    out = []
    for k, ev in enumerate(e.events):
        if real:
            p = ev.plateau
        else:
            p = float(np.median(opening[ev.stop + 2:ev.end])) if ev.end - ev.stop > 3 else float(opening[ev.stop])
        s0 = max((j for j in range(ev.stop) if e.opening[j] >= ev.plateau + 0.1), default=0)
        out.append({"stop_mm": p * R.STROKE * 1e3, "t_close": R.crossing(opening, s0, p + 0.01, True),
                    "t_open": R.crossing(opening, ev.stop + 1, p + 0.02, False), "held": bool(held[k])})
    return out


def mid_width(group: str) -> float:
    return 0.5 * sum(UR_TOLERANCE[group])


def ur_fit_per_episode(train: list[int]) -> list[dict]:
    grids = dict(delay_s=np.arange(0.0, 0.201, 0.025), v_close=np.arange(0.06, 0.201, 0.01),
                 v_open=np.arange(0.06, 0.201, 0.01), accel=np.array([0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]),
                 squeeze_m=np.arange(0.0, 0.0061, 0.0005))
    eps = R.load_episodes()

    def cost(prms: list[dict]) -> np.ndarray:
        runs = ur_replay([(i, p, mid_width(eps[i].group)) for i, p in zip(train, prms)], 20)
        return np.array([ur_rmse(i, op) for i, (op, _) in zip(train, runs)])

    return coordinate_search(len(train), R.ULTI_DEFAULT, grids, cost, 3)


def ur_fit_pooled(train: list[int]) -> dict:
    grids = dict(delay_s=np.arange(0.0, 0.201, 0.025), v_close=np.arange(0.06, 0.201, 0.01),
                 v_open=np.arange(0.06, 0.201, 0.01), accel=np.array([0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]),
                 squeeze_m=np.arange(0.0, 0.0061, 0.0005))
    eps = R.load_episodes()

    def cost(prms: list[dict]) -> np.ndarray:
        runs = ur_replay([(i, prms[0], mid_width(eps[i].group)) for i in train], 20)
        sq = sum(float(np.sum((op - eps[i].opening) ** 2)) for i, (op, _) in zip(train, runs))
        return np.array([math.sqrt(sq / sum(len(eps[i].opening) for i in train))])

    return coordinate_search(1, R.ULTI_DEFAULT, grids, cost, 3)[0]


def ur_mu_posterior(train: list[int], prm: dict) -> dict:
    """Grid posterior of pad friction from the train held / dropped outcomes (flat prior on [0.005, 1.0], a 5 %
    outcome noise likelihood). Shows whether mu is identifiable from this data at all."""
    eps = R.load_episodes()
    real = np.array([ev.held for i in train for ev in eps[i].events])
    mus = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    loglik = []
    for mu in mus:
        runs = ur_replay([(i, {**prm, "mu": mu}, mid_width(eps[i].group)) for i in train])
        sim = np.array([h for _, held in runs for h in held])
        agree = sim == real
        loglik.append(float(np.sum(np.where(agree, np.log(0.95), np.log(0.05)))))
    post = np.exp(np.array(loglik) - max(loglik))
    post /= post.sum()
    return {"mu_grid": mus.tolist(), "posterior": post.tolist(), "train_grasps": int(len(real)),
            "train_dropped": int((~real).sum())}


def ur_samples(rng: np.random.Generator, fits: list[dict], group: str, n: int,
               mu_grid: list[float], mu_post: list[float]) -> list[tuple[dict, float]]:
    lo, hi = UR_TOLERANCE[group]
    out = []
    for _ in range(n):
        prm = dict(fits[rng.integers(len(fits))])
        prm["mu"] = float(rng.choice(mu_grid, p=mu_post))
        out.append((prm, float(rng.uniform(lo, hi))))
    return out


def ur_collect(ids: list[int], runs_per_id: dict[int, list[tuple[np.ndarray, list[bool]]]]) -> dict[str, np.ndarray]:
    """Stack per-grasp outcomes: metric -> (n_grasps, n_samples)."""
    rows: dict[str, list[list[float]]] = {"stop_mm": [], "t_close": [], "t_open": [], "held": []}
    for i in ids:
        per_sample = [grasp_outcomes(i, op, held) for op, held in runs_per_id[i]]
        for k in range(len(R.load_episodes()[i].events)):
            for m in rows:
                rows[m].append([float(s[k][m]) for s in per_sample])
    return {m: np.array(v) for m, v in rows.items()}


def ur_real(ids: list[int]) -> dict[str, np.ndarray]:
    eps = R.load_episodes()
    rows: dict[str, list[float]] = {"stop_mm": [], "t_close": [], "t_open": [], "held": []}
    for i in ids:
        for g in grasp_outcomes(i, eps[i].opening, [ev.held for ev in eps[i].events], real=True):
            for m in rows:
                rows[m].append(float(g[m]))
    return {m: np.array(v) for m, v in rows.items()}


def ur_score(pred: dict[str, np.ndarray], real: dict[str, np.ndarray]) -> dict:
    out = {}
    for m in ("stop_mm", "t_close", "t_open"):
        ok = np.isfinite(real[m]) & np.all(np.isfinite(pred[m]), axis=1)
        out[m] = interval_coverage(pred[m][ok], real[m][ok])
        out[m]["n_missing_timing"] = int((~ok).sum())
    out["held"] = binary_calibration(pred["held"].mean(axis=1), real["held"])
    return out


def ur_mujoco_fit(train: list[int]) -> tuple[list[dict], dict]:
    """Grid of (delay, split damping) on every train episode: per-episode argmin and the pooled argmin of the
    total squared opening error (the same grid as real_reality_check.fit_mujoco)."""
    grid = [dict(delay_s=d, damping=k) for k in (4.0, 6.0, 8.0, 11.0, 15.0) for d in (0.0, 0.05, 0.1, 0.15)]
    eps = R.load_episodes()
    sq = np.array([[float(np.sum((mujoco_cached(i, g)[0] - eps[i].opening) ** 2)) for g in grid] for i in train])
    return [grid[int(np.argmin(row))] for row in sq], grid[int(np.argmin(sq.sum(axis=0)))]


_MJ_RUNS: dict[tuple[int, float, float], tuple[np.ndarray, list[bool]]] = {}


def mujoco_cached(i: int, prm: dict) -> tuple[np.ndarray, list[bool]]:
    """MuJoCo replays are deterministic: one run per (episode, parameter set)."""
    key = (i, prm["delay_s"], prm["damping"])
    if key not in _MJ_RUNS:
        _MJ_RUNS[key] = R.run_mujoco(i, prm)
    return _MJ_RUNS[key]


def run_ur12e() -> dict:
    t0, c0 = time.perf_counter(), cpu_s()
    rng = np.random.default_rng(SEED)
    split = ur_split()
    train, test, holdout = split["train"], split["test"], split["holdout"]
    eps = R.load_episodes()
    print(f"UR12e split: train {len(train)} test {len(test)} holdout {len(holdout)} episodes", flush=True)
    fits = ur_fit_per_episode(train)
    pooled = ur_fit_pooled(train)
    mu = ur_mu_posterior(train, pooled)
    print("UR12e pooled fit", pooled, "mu posterior", mu["posterior"], flush=True)

    # Train residuals of the point estimate, for the residual-band baseline.
    tr_point = ur_collect(train, {i: ur_replay([(i, pooled, mid_width(eps[i].group))]) for i in train})
    tr_real = ur_real(train)
    resid = {m: (tr_real[m] - tr_point[m][:, 0]) for m in ("stop_mm", "t_close", "t_open")}
    resid = {m: r[np.isfinite(r)] for m, r in resid.items()}

    report = {"split": split, "split_rule": f"UltiBench main f796890 regime 3: sorted bolt_to_tray JSON recordings, "
              f"train = first {UR_TRAIN_RECORDINGS}, test = the other 36; parquet episodes mapped by source recording "
              "(real_reality_check.make_split); holdout = episodes in no UltiBench recording (MCAP) and not "
              "overlapping train in time; only the tray bolt and nut groups",
              "posterior": {"method": "per-episode coordinate-search fits on train (population distribution), "
                            "bootstrap over train episodes for the mean", "n_train_fits": len(fits),
                            "drive": posterior_table(fits, UR_KEYS, rng), "pooled_point_estimate": pooled,
                            "placement": "not sampled: the data has no part pose; the harness estimates it "
                                         "from the real stall, and the measured arm joints fix the grasp height",
                            "pad_friction_grid_posterior": mu,
                            "part_width_tolerance_m": UR_TOLERANCE, "tolerance_source": UR_TOL_SOURCE,
                            "not_identifiable": "grip force (46 N, rc_engine) and pad stiffness/damping: the data has "
                                                "no force; the stall squeeze is the only pad-compliance observable"},
              "per_episode_fits": dict(zip(map(str, train), fits))}
    for part, ids in (("test", test), ("holdout", holdout)):
        if not ids:
            continue
        real = ur_real(ids)
        spread_runs, point_runs = {}, {}
        for i in ids:
            smp = ur_samples(rng, fits, eps[i].group, UR_SAMPLES, mu["mu_grid"], mu["posterior"])
            spread_runs[i] = ur_replay([(i, p, w) for p, w in smp])
            point_runs[i] = ur_replay([(i, pooled, mid_width(eps[i].group))])
        spread = ur_collect(ids, spread_runs)
        point = ur_collect(ids, point_runs)
        band = {m: residual_band(point[m][:, 0], resid[m]) for m in resid}
        band["held"] = point["held"]
        report[part] = {"n_episodes": len(ids), "n_grasps": int(len(real["held"])),
                        "ultisim_spread": ur_score(spread, real), "ultisim_point": ur_score(point, real),
                        "ultisim_point_plus_train_residuals": ur_score(band, real)}
        print(part, json.dumps({k: v for k, v in report[part]["ultisim_spread"].items() if k != "held"}), flush=True)
    report["cpu_s_ultisim"] = cpu_s() - c0
    report["wall_s_ultisim"] = time.perf_counter() - t0

    # MuJoCo (rc_engine cell, tuned convention): the same per-episode fitting and sampling of its own parameters.
    t1 = time.perf_counter()
    mj_fits, mj_point = ur_mujoco_fit(train)
    report["mujoco_posterior"] = {"keys": ["delay_s", "damping"], "fits": mj_fits,
                                  "table": posterior_table(mj_fits, ("delay_s", "damping"), rng)}
    for part, ids in (("test", test), ("holdout", holdout)):
        if not ids:
            continue
        real = ur_real(ids)
        runs = {i: [mujoco_cached(i, mj_fits[rng.integers(len(mj_fits))]) for _ in range(UR_SAMPLES)] for i in ids}
        report[part]["mujoco_spread"] = ur_score(ur_collect(ids, runs), real)
        report[part]["mujoco_point"] = ur_score(ur_collect(ids, {i: [mujoco_cached(i, mj_point)] for i in ids}), real)
    report["mujoco_point_estimate"] = mj_point
    report["wall_s_mujoco"] = time.perf_counter() - t1
    report["samples"] = UR_SAMPLES
    report["mujoco_note"] = ("tuned rc_engine cell (real_reality_check.run_mujoco); samples draw a train episode's "
                             "(delay, split damping) fit; the part collider is rc_engine's, so no width tolerance")
    return report


# --------------------------------------------------------------------------- MIT Push (rect1, plywood)

PUSH_TRAIN_S = ("s=0.000", "s=0.200", "s=0.400", "s=0.600", "s=0.800")
PUSH_TEST_S = ("s=0.100", "s=0.300", "s=0.500", "s=0.700", "s=0.900", "s=1.000")
PUSH_TRAIN_EVERY = 4  # every 4th of the 161 train pushes (rep=0000, train s), for compute
PUSH_SAMPLES = 20
R_EDGE = 0.045
PUSH_KEYS = ("mu_static", "ratio_kinetic", "v_stribeck", "mu_pusher")
PUSH_GRIDS = {"mu_pusher": np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7]),
              "mu_static": np.array([0.1, 0.15, 0.2, 0.3, 0.45]),
              "ratio_kinetic": np.array([0.6, 0.8, 0.92, 1.0]),
              "v_stribeck": np.array([0.002, 0.005, 0.015, 0.05])}
PUSH_START = {"mu_static": 0.2, "ratio_kinetic": 0.92, "v_stribeck": 0.015, "mu_pusher": 0.25}


def push_trials() -> tuple[list[dict], list[dict]]:
    """Train: rep=0000 at train s (every PUSH_TRAIN_EVERY-th); test: every rep=0001 push at test s (UltiBench).
    Each trial carries the initial-pose jitter measured while the block is still (frames before it moves 0.2 mm)."""
    with zipfile.ZipFile(DATA / "mit_push_rect1_json.zip") as z:
        names = sorted(n for n in z.namelist() if n.endswith(".json"))
        tr = [n for n in names if "rep=0000" in n and any(s in n for s in PUSH_TRAIN_S)][::PUSH_TRAIN_EVERY]
        te = [n for n in names if "rep=0001" in n and any(s in n for s in PUSH_TEST_S)]
        out = []
        for group in (tr, te):
            trials = []
            for nm in group:
                d = json.loads(z.read(nm))
                tip, obj = np.asarray(d["tip_pose"], float), np.asarray(d["object_pose"], float)
                dt = float((tip[-1, 0] - tip[0, 0]) / (len(tip) - 1))
                assert len(tip) >= 20 and 0.001 <= dt <= 0.02, f"{nm}: unusable trajectory"
                disp = np.hypot(obj[:, 1] - obj[0, 1], obj[:, 2] - obj[0, 2])
                still = obj[:max(5, int(np.argmax(disp > 2e-4)))]
                trials.append({"name": Path(nm).name, "dt": dt, "init": obj[0, 1:4].copy(), "final": obj[-1, 1:4].copy(),
                               "tip": tip[:, 1:3].copy(), "jitter": still[:, 1:4].std(axis=0)})
            out.append(trials)
    assert not {t["name"] for t in out[0]} & {t["name"] for t in out[1]}
    return out[0], out[1]


def wrap(a: np.ndarray) -> np.ndarray:
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def se2_err(pred: np.ndarray, real: np.ndarray) -> np.ndarray:
    """pred (..., 3) final x, y, theta vs real (3,): position error plus R_EDGE x yaw error (m)."""
    return np.hypot(np.hypot(pred[..., 0] - real[0], pred[..., 1] - real[1]), R_EDGE * np.abs(wrap(pred[..., 2] - real[2])))


def push_sample_row(p: dict, offset: np.ndarray) -> list[float]:
    return [p["mu_static"], p["mu_static"] * p["ratio_kinetic"], p["v_stribeck"], p["mu_pusher"], *offset]


def ultisim_push(trials: list[dict], samples: list[list[list[float]]]) -> list[np.ndarray]:
    """samples[t]: rows of push_sample_row for trial t. Returns per trial (n_samples, 3) final poses.
    Trials are split over PUSH_PROCS processes; each trial forks its samples from one World snapshot."""
    lines = []
    for tr, smp in zip(trials, samples):
        ox, oy, oth = tr["init"]
        head = [ox, oy, oth, tr["dt"], len(tr["tip"]), *tr["tip"].ravel(), len(smp)]
        lines.append(" ".join(f"{v:.10g}" for v in [*head, *np.ravel(smp)]))
    res = []
    for i, line in enumerate(bench("spread_push", lines)):
        v = np.array(line.split()[1:], float).reshape(-1, 4)
        assert np.all(v[:, 3] > 0.0), f"trial {i}: penetration {v[:, 3].min()}"
        res.append(v[:, :3])
    return res


def mujoco_push(tr: dict, mu_t: float, mu_p: float, offset: np.ndarray) -> np.ndarray:
    """UltiBench's MuJoCo push model (benchmarks/ultibench.py on main), with the initial pose offset."""
    model = mujoco_push_model(mu_t, mu_p)
    data = mujoco.MjData(model)
    mocap = model.body("pusher").mocapid[0]
    ox, oy, oth = tr["init"] + offset
    data.qpos[:7] = [ox, oy, 0.0065, math.cos(oth / 2), 0.0, 0.0, math.sin(oth / 2)]
    data.mocap_pos[mocap] = [tr["tip"][0, 0], tr["tip"][0, 1], 0.01]
    mujoco.mj_forward(model, data)
    sub = max(1, round(tr["dt"] / model.opt.timestep))
    for k in range(1, len(tr["tip"])):
        p0, p1 = tr["tip"][k - 1], tr["tip"][k]
        for s in range(1, sub + 1):
            data.mocap_pos[mocap, :2] = p0 + s / sub * (p1 - p0)
            mujoco.mj_step(model, data)
    return np.array([data.qpos[0], data.qpos[1], 2.0 * math.atan2(data.qpos[6], data.qpos[3])])


_MJ_PUSH: dict[tuple[float, float], mujoco.MjModel] = {}


def mujoco_push_model(mu_t: float, mu_p: float) -> mujoco.MjModel:
    key = (mu_t, mu_p)
    if key not in _MJ_PUSH:
        _MJ_PUSH[key] = mujoco.MjModel.from_xml_string(f"""
        <mujoco model="mit_push_v2">
          <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
          <worldbody>
            <geom name="table" type="plane" size="2 2 0.1" friction="{mu_t} 0.005 0.0001" condim="4" solref="0.01 1"/>
            <body name="rect1" pos="0 0 0.0065">
              <freejoint/>
              <inertial pos="0 0 0" mass="0.837" diaginertia="0.000576 0.000576 0.001130"/>
              <geom name="rect_geom" type="box" size="0.045 0.045 0.0065" friction="{mu_t} 0.005 0.0001" condim="4" solref="0.01 1"/>
            </body>
            <body name="pusher" mocap="true" pos="0 0.06 0.01">
              <geom name="pusher_geom" type="cylinder" size="0.00475 0.015" friction="{mu_p} 0.001 0.0001" condim="3" solref="0.005 1"/>
            </body>
          </worldbody>
        </mujoco>""")
    return _MJ_PUSH[key]


def push_offsets(rng: np.random.Generator, tr: dict, n: int) -> np.ndarray:
    return rng.normal(0.0, 1.0, (n, 3)) * tr["jitter"]


def push_continuous(pred: list[np.ndarray], trials: list[dict]) -> dict:
    """Coverage of the final x, y, yaw and of the SE2 error to the predictive median."""
    real = np.array([t["final"] for t in trials])
    out = {}
    for j, name in enumerate(("final_x_m", "final_y_m")):
        out[name] = interval_coverage(np.array([p[:, j] for p in pred]), real[:, j])
    yaw = np.array([wrap(p[:, 2] - t["final"][2]) for p, t in zip(pred, trials)])
    out["final_yaw_rad"] = interval_coverage(yaw, np.zeros(len(trials)))
    out["se2_err_of_median_mm"] = float(np.mean([se2_err(np.median(p, axis=0), t["final"]) for p, t in zip(pred, trials)]) * 1e3)
    return out


def run_push() -> dict:
    t0, c0 = time.perf_counter(), cpu_s()
    rng = np.random.default_rng(SEED + 1)
    train, test = push_trials()
    print(f"MIT Push: train {len(train)} test {len(test)} pushes", flush=True)
    zero = np.zeros(3)

    def per_push_cost(prms: list[dict]) -> np.ndarray:
        res = ultisim_push(train, [[push_sample_row(p, zero)] for p in prms])
        return np.array([se2_err(r[0], t["final"]) for r, t in zip(res, train)])

    def pooled_cost(prms: list[dict]) -> np.ndarray:
        res = ultisim_push(train, [[push_sample_row(prms[0], zero)] for _ in train])
        return np.array([np.mean([se2_err(r[0], t["final"]) for r, t in zip(res, train)])])

    fits = coordinate_search(len(train), PUSH_START, PUSH_GRIDS, per_push_cost, 2)
    print("push per-push fits done", flush=True)
    pooled = coordinate_search(1, PUSH_START, PUSH_GRIDS, pooled_cost, 2)[0]
    print("push pooled fit", pooled, flush=True)
    tr_point = ultisim_push(train, [[push_sample_row(pooled, zero)] for _ in train])
    resid = np.array([[p[0, 0] - t["final"][0], p[0, 1] - t["final"][1], wrap(p[0, 2] - t["final"][2])]
                      for p, t in zip(tr_point, train)])

    # Spread: each sample draws one train push's fitted friction vector and the measured placement jitter.
    smp = [[push_sample_row(fits[rng.integers(len(fits))], o) for o in push_offsets(rng, t, PUSH_SAMPLES)]
           + [push_sample_row(pooled, zero)] for t in test]
    res = ultisim_push(test, smp)
    spread = [r[:-1] for r in res]
    point = [r[-1:] for r in res]
    band = [p[0] - resid for p in point]
    report = {"n_train": len(train), "n_test": len(test), "samples": PUSH_SAMPLES,
              "split_rule": f"train = rep=0000 at s in {PUSH_TRAIN_S} (every {PUSH_TRAIN_EVERY}th of 161), "
                            f"test = every rep=0001 push at s in {PUSH_TEST_S} (UltiBench main)",
              "posterior": {"method": "per-push coordinate-search fits on train (population distribution), bootstrap "
                            "over train pushes for the mean; placement noise = measured initial-pose jitter "
                            "(Vicon, block still)", "table_and_pusher_friction": posterior_table(fits, PUSH_KEYS, rng),
                            "pooled_point_estimate": pooled,
                            "placement_jitter_median": {"x_mm": float(np.median([t["jitter"][0] for t in train]) * 1e3),
                                                        "y_mm": float(np.median([t["jitter"][1] for t in train]) * 1e3),
                                                        "yaw_deg": float(np.degrees(np.median([t["jitter"][2] for t in train])))},
                            "train_fit_se2_err_mm": float(np.mean(per_push_cost(fits)) * 1e3)},
              "ultisim_spread": push_continuous(spread, test), "ultisim_point": push_continuous(point, test),
              "ultisim_point_plus_train_residuals": push_continuous(band, test),
              "cpu_s_ultisim": cpu_s() - c0, "wall_s_ultisim": time.perf_counter() - t0}
    print("push ultisim spread", json.dumps(report["ultisim_spread"]), flush=True)

    # MuJoCo: per-push grid fits of (table, pusher) friction, the same sampling.
    t1 = time.perf_counter()
    mj_grid = [(mt, mp) for mt in (0.1, 0.2, 0.3, 0.45, 0.6) for mp in PUSH_GRIDS["mu_pusher"]]
    err = np.array([[se2_err(mujoco_push(t, mt, mp, zero), t["final"]) for mt, mp in mj_grid] for t in train])
    mj_fits = [mj_grid[int(np.argmin(row))] for row in err]
    mj_point = mj_grid[int(np.argmin(err.mean(axis=0)))]
    mj_resid = np.array([[a - b for a, b in zip(mujoco_push(t, *mj_point, zero)[:2], t["final"][:2])]
                         + [wrap(mujoco_push(t, *mj_point, zero)[2] - t["final"][2])] for t in train])
    mj_spread, mj_pt = [], []
    for t in test:
        mj_spread.append(np.array([mujoco_push(t, *mj_fits[rng.integers(len(mj_fits))], o)
                                   for o in push_offsets(rng, t, PUSH_SAMPLES)]))
        mj_pt.append(mujoco_push(t, *mj_point, zero)[None, :])
    report["mujoco_posterior"] = {"per_push_fits_mu_table_mu_pusher": mj_fits, "pooled_point_estimate": list(mj_point),
                                  "table": posterior_table([{"mu_table": a, "mu_pusher": b} for a, b in mj_fits],
                                                           ("mu_table", "mu_pusher"), rng)}
    report["mujoco_spread"] = push_continuous(mj_spread, test)
    report["mujoco_point"] = push_continuous(mj_pt, test)
    report["mujoco_point_plus_train_residuals"] = push_continuous([p[0] - mj_resid for p in mj_pt], test)
    report["wall_s_mujoco"] = time.perf_counter() - t1
    return report


# --------------------------------------------------------------------------- Copper rings (Franka, ATI Nano25)

RING_HZ = 100.0  # raw sample rate ASSUMED (UltiBench subsamples by 2 to dt 0.02 s); the CSVs carry no time
RING_SAMPLES = 24
RING_START = 0.005  # reference starts 5 mm above the surface, at the attempt's commanded xy
RING_HOLD = 0.3
RING_DT = 0.02
SEATED_MM = 1.5  # seated: deepest point at least 1.5 mm below the slot's surface level
RING_KEYS = ("clearance", "chamfer", "floor_depth", "mu", "kp_xy", "f_stop")
RING_GRIDS = {"clearance": np.array([0.1, 0.3, 0.6, 1.0, 1.5]) * 1e-3,
              "chamfer": np.array([0.3, 0.8, 1.5, 2.5]) * 1e-3,
              "floor_depth": np.array([2.5, 4.0, 5.0, 6.0]) * 1e-3,
              "mu": np.array([0.1, 0.25, 0.5, 0.8, 1.2]),
              "kp_xy": np.array([300.0, 900.0, 2700.0]),
              "f_stop": np.array([4.0, 6.0, 8.0, 11.0])}
RING_START_PRM = {"clearance": 0.6e-3, "chamfer": 0.8e-3, "floor_depth": 5.0e-3, "mu": 0.25, "kp_xy": 900.0,
                  "f_stop": 6.0}
RING_FIXED = {"kp_z": 900.0, "kd": 30.0}


def ring_attempts() -> tuple[list[dict], list[dict], dict]:
    """Slot 1 = train, slots 2-4 = test (all offsets). Frames per slot, from that slot's own attempts (labels,
    not physics fits): origin = mean seated position of its 0-offset attempts (UltiBench), surface level =
    median deepest point of its +/-3 mm attempts (they all rest on the surface)."""
    with zipfile.ZipFile(DATA / "copper_rings_insertion.zip") as z:
        files = sorted(n for n in z.namelist() if "/x_" in n and "/x_ref_" not in n and n.endswith(".csv"))
        load = {n: [np.loadtxt(io.BytesIO(z.read(n.replace("/x_", tag))), delimiter=",")
                    for tag in ("/x_", "/x_ref_", "/ft_tool_")] for n in files}
    frames = {}
    for slot in "1234":
        zero = [load[n][0] for n in files if n.startswith(f"kd-feb4/{slot}/0/")]
        origin = np.mean([x[np.argmin(x[:, 2]), :3] for x in zero], axis=0)
        far = [load[n][0][:, 2].min() - origin[2] for n in files if n.split("/")[1] == slot and n.split("/")[2][1:] in ("+3", "-3")]
        frames[slot] = {"origin": origin, "surface": float(np.median(far))}
    out = {"1": [], "test": []}
    for n in files:
        slot, off = n.split("/")[1:3]
        x, xr, ft = (a[:, :3] for a in load[n])
        fr = frames[slot]
        x, xr = x - fr["origin"], xr - fr["origin"]
        k = int(np.argmax(xr[:, 2] < fr["surface"] + RING_START))  # pre-contact: commanded xy and approach speed
        above = (xr[:, 2] < fr["surface"] + 0.002) & (xr[:, 2] > fr["surface"] + 0.0005)
        speeds = -np.diff(xr[:, 2])[above[1:]] * RING_HZ
        window = xr[:, 2] < 0.025
        depth = fr["surface"] - x[:, 2].min()
        out["1" if slot == "1" else "test"].append({
            "name": n.replace("kd-feb4/", ""), "slot": slot, "offset_label": off, "target": xr[k, :2].copy(),
            "v_down": float(np.median(speeds[speeds > 0])) if np.any(speeds > 0) else float("nan"),
            "depth_mm": float(depth * 1e3), "peak_fz_n": float(ft[window, 2].max()), "seated": bool(depth * 1e3 >= SEATED_MM)})
    return out["1"], out["test"], {s: {"origin_m": f["origin"].tolist(), "surface_m": f["surface"]} for s, f in frames.items()}


def ring_row(p: dict, offset: np.ndarray, v_down: float) -> list[float]:
    return [p["clearance"], p["chamfer"], p["floor_depth"], p["mu"], p["kp_xy"], RING_FIXED["kp_z"], RING_FIXED["kd"],
            p["f_stop"], v_down, offset[0], offset[1]]


def ultisim_ring(samples: list[list[list[float]]]) -> list[np.ndarray]:
    """samples[a]: rows of ring_row. Returns per attempt (n_samples, 2): deepest point below the surface (m), peak Fz."""
    lines = [" ".join(f"{v:.10g}" for v in [RING_START, RING_HOLD, RING_DT, len(s), *np.ravel(s)]) for s in samples]
    res = []
    for i, line in enumerate(bench("spread_ring", lines)):
        v = np.array(line.split()[1:], float).reshape(-1, 5)
        assert np.all(v[:, 4] > 0.0), f"attempt {i}: penetration {v[:, 4].min()}"
        res.append(v[:, :2])
    return res


def ring_cost(sim: np.ndarray, a: dict) -> float:
    """Depth error in mm plus peak force error in units of 5 N."""
    return abs(sim[0] * 1e3 - a["depth_mm"]) + abs(sim[1] - a["peak_fz_n"]) / 5.0


def ring_score(pred: list[np.ndarray], attempts: list[dict]) -> dict:
    depth = np.array([p[:, 0] * 1e3 for p in pred])
    fz = np.array([p[:, 1] for p in pred])
    p_seat = (depth >= SEATED_MM).mean(axis=1)
    y = np.array([a["seated"] for a in attempts], float)
    by_offset = {}
    for mag in ("0", "1", "2", "3"):
        m = np.array([a["offset_label"][2:] == mag if mag != "0" else a["offset_label"] == "0" for a in attempts])
        if m.any():
            by_offset[f"{mag}mm"] = {"n": int(m.sum()), "real_seated": float(y[m].mean()), "predicted": float(p_seat[m].mean())}
    return {"seated": binary_calibration(p_seat, y), "seated_by_offset": by_offset,
            "depth_mm": interval_coverage(depth, np.array([a["depth_mm"] for a in attempts])),
            "peak_fz_n": interval_coverage(fz, np.array([a["peak_fz_n"] for a in attempts]))}


def run_rings() -> dict:
    t0, c0 = time.perf_counter(), cpu_s()
    rng = np.random.default_rng(SEED + 2)
    train, test, frames = ring_attempts()
    v_train = np.array([a["v_down"] for a in train])
    v_down = float(np.nanmedian(v_train))
    zero = np.zeros(2)
    print(f"Copper rings: train {len(train)} test {len(test)} attempts, v_down {v_down:.4f} m/s", flush=True)

    def per_cost(prms: list[dict]) -> np.ndarray:
        res = ultisim_ring([[ring_row(p, a["target"], v_down)] for p, a in zip(prms, train)])
        return np.array([ring_cost(r[0], a) for r, a in zip(res, train)])

    def pooled_cost(prms: list[dict]) -> np.ndarray:
        res = ultisim_ring([[ring_row(prms[0], a["target"], v_down)] for a in train])
        return np.array([np.mean([ring_cost(r[0], a) for r, a in zip(res, train)])])

    fits = coordinate_search(len(train), RING_START_PRM, RING_GRIDS, per_cost, 2)
    pooled = coordinate_search(1, RING_START_PRM, RING_GRIDS, pooled_cost, 2)[0]
    print("rings pooled fit", pooled, flush=True)
    # Placement noise: scatter of the seated position over slot 1's centred attempts (Franka repeatability).
    with zipfile.ZipFile(DATA / "copper_rings_insertion.zip") as z:
        seat = np.array([(lambda x: x[np.argmin(x[:, 2]), :2])(np.loadtxt(io.BytesIO(z.read(n)), delimiter=","))
                         for n in sorted(z.namelist()) if n.startswith("kd-feb4/1/0/x_1_")])
    sd_xy = seat.std(axis=0, ddof=1)
    tr_point = ultisim_ring([[ring_row(pooled, a["target"], v_down)] for a in train])
    resid = np.array([[a["depth_mm"] - r[0, 0] * 1e3, a["peak_fz_n"] - r[0, 1]] for r, a in zip(tr_point, train)])
    smp = [[ring_row(fits[rng.integers(len(fits))], a["target"] + rng.normal(0.0, 1.0, 2) * sd_xy, v_down)
            for _ in range(RING_SAMPLES)] + [ring_row(pooled, a["target"], v_down)] for a in test]
    res = ultisim_ring(smp)
    spread, point = [r[:-1] for r in res], [r[-1:] for r in res]
    band = [np.column_stack([p[0, 0] + resid[:, 0] * 1e-3, p[0, 1] + resid[:, 1]]) for p in point]
    report = {"n_train": len(train), "n_test": len(test), "samples": RING_SAMPLES, "frames_per_slot": frames,
              "split_rule": "train = every slot 1 attempt (all offsets), test = every attempt on slots 2, 3, 4",
              "outcome_rule": f"seated = deepest point >= {SEATED_MM} mm below the slot surface level; the simulator "
                              "replays a guarded descent (reference at the attempt's pre-contact commanded xy, "
                              "descending until the contact force reaches f_stop), not the recorded reference, "
                              "whose depth already encodes the outcome",
              "assumed": {"sample_rate_hz": RING_HZ, "kp_z_n_per_m": RING_FIXED["kp_z"], "kd_n_s_per_m": RING_FIXED["kd"],
                          "v_down_m_s_train_median": v_down},
              "posterior": {"method": "per-attempt coordinate-search fits on slot 1 (population distribution), "
                            "bootstrap over attempts for the mean; placement noise = std of the seated xy over slot 1's "
                            "centred attempts", "params": posterior_table(fits, RING_KEYS, rng),
                            "pooled_point_estimate": pooled, "placement_sd_xy_mm": (sd_xy * 1e3).tolist(),
                            "train_fit_cost": float(np.mean(per_cost(fits))),
                            "tolerance_note": "the dataset gives no ring or peg dimensions: part-to-part clearance "
                                              "variation is inside the per-attempt clearance and chamfer fits"},
              "ultisim_spread": ring_score(spread, test), "ultisim_point": ring_score(point, test),
              "ultisim_point_plus_train_residuals": {k: v for k, v in ring_score(band, test).items() if k not in ("seated", "seated_by_offset")},
              "train_seated_rate": float(np.mean([a["seated"] for a in train])),
              "cpu_s_ultisim": cpu_s() - c0, "wall_s_ultisim": time.perf_counter() - t0,
              "mujoco": "not run: needs a chamfered-hole collision model and a guarded controller in MuJoCo"}
    print("rings ultisim spread", json.dumps(report["ultisim_spread"]), flush=True)
    return report


# --------------------------------------------------------------------------- results file


def main() -> None:
    """spread.py [regime ...] runs regimes (default all); spread.py --merge only merges the per-regime files."""
    args = sys.argv[1:]
    if args != ["--merge"]:
        assert BIN.is_file(), f"build first: cargo build --release --bin ultisim_bench ({BIN})"
        regimes = {"ur12e": run_ur12e, "push": run_push, "rings": run_rings}
        wanted = args or list(regimes)
        unknown = set(wanted) - set(regimes)
        assert not unknown, f"unknown regimes {unknown}; choose from {list(regimes)}"
        PARTS.mkdir(exist_ok=True)
        for name in wanted:
            print(f"== {name}", flush=True)
            load0 = list(os.getloadavg())
            t0, c0 = time.perf_counter(), cpu_s()
            out = regimes[name]()
            out["hardware"] = {**hardware(load0), "wall_s": time.perf_counter() - t0, "cpu_s": cpu_s() - c0}
            out["seed"] = SEED
            (PARTS / f"{name}.json").write_text(json.dumps(out, indent=1) + "\n")
    merged = {p.stem: json.loads(p.read_text()) for p in sorted(PARTS.glob("*.json"))}
    RESULTS.write_text(json.dumps(merged, indent=1) + "\n")
    print(f"wrote {RESULTS} ({sorted(merged)})")


if __name__ == "__main__":
    main()
