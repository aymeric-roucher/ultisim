"""UltiBench cases of the baselines track. See UltiBench.py for the Case interface and the rules.

Fairness rules applied here:
  - "MuJoCo default": MuJoCo's own default solver settings; physical parameters (friction) fitted on the train
    split with the SAME search as ultisim.
  - "MuJoCo tuned": solver settings (timestep, integrator, cone, impratio, noslip, solref, solimp, condim) AND
    friction tuned on the train split by coordinate descent, then frozen for test and holdout.
  - ultisim: its own default solver settings, friction fitted on train with the same search.
"""
from __future__ import annotations

import functools
import io
import json
import pickle
import posixpath
import re
import math
import os
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from ultibench import Case, Split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BIN = ROOT / "target" / "release" / "ultisim_bench"

MJ_DEFAULT: dict[str, object] = {
    "timestep": 0.002, "integrator": "Euler", "cone": "pyramidal", "impratio": 1.0, "noslip_iterations": 0,
    "solref": (0.02, 1.0), "solimp": (0.9, 0.95, 0.001), "condim": 3,
}
# Candidate values for the coordinate-descent tuning of each MuJoCo solver option.
MJ_TUNE_SPACE: dict[str, list[object]] = {
    "timestep": [0.0005, 0.001, 0.002, 0.005],
    "integrator": ["Euler", "implicitfast", "implicit", "RK4"],
    "cone": ["pyramidal", "elliptic"],
    "impratio": [1.0, 10.0, 20.0, 100.0],
    "noslip_iterations": [0, 5, 20],
    "solref": [(0.001, 1.0), (0.002, 1.0), (0.005, 1.0), (0.01, 1.0), (0.02, 1.0), (0.05, 1.0), (0.01, 0.5),
               (0.01, 2.0)],
    "solimp": [(0.9, 0.95, 0.001), (0.95, 0.99, 0.001), (0.99, 0.999, 0.0005), (0.998, 0.998, 0.001),
               (0.8, 0.9, 0.002)],
    "condim": [3, 4, 6],
}


def ultisim_bin(mode: str, payload: str, options: dict) -> str:
    """Run the ultisim bench binary; options go as key=value args and the binary rejects unknown keys."""
    args = [str(BIN), mode] + [f"{k}={v}" for k, v in sorted(options.items())]
    return subprocess.check_output(args, input=payload, text=True)


# ----------------------------------------------------------------------------------------------------------
# Friction search shared by every simulator: coarse log grid, then two local refinements.
# ----------------------------------------------------------------------------------------------------------
MU_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.40, 0.60, 0.90, 1.35, 2.0, 3.0]


def fit_friction(score: Callable[..., float], grid: list[float] = MU_GRID, ndim: int = 2) -> dict:
    """Minimise score(*mu) over the grid in every dimension, then refine twice with a 5-point local grid per
    dimension in log space. Reports whether the optimum sits on the coarse grid's boundary."""
    import itertools

    best = min((score(*m), *m) for m in itertools.product(grid, repeat=ndim))
    log_step = math.log(grid[1] / grid[0])
    for _ in range(2):
        log_step *= 0.5
        cands = [tuple(best[1 + d] * math.exp(o[d] * log_step) for d in range(ndim))
                 for o in itertools.product((-2, -1, 0, 1, 2), repeat=ndim) if any(o)]
        best = min([best] + [(score(*m), *m) for m in cands])
    lo, hi = grid[0], grid[-1]
    mu = list(best[1:])
    return {"mu": mu, "train_score": best[0], "on_boundary": [not (lo < m < hi) for m in mu], "grid": [lo, hi]}


# ----------------------------------------------------------------------------------------------------------
# Case 1: MIT Push rect1 on plywood (real, https://mcube.mit.edu/push-dataset/)
# ----------------------------------------------------------------------------------------------------------
PUSH_ZIP = DATA / "mit_push_rect1_json.zip"
PUSH_HALF = 0.045
PUSH_HALF_Z = 0.0065
PUSH_MASS = 0.837
PUSH_RADIUS = 0.00475


@functools.cache
def push_trial(name: str) -> dict:
    with zipfile.ZipFile(PUSH_ZIP) as z:
        d = json.loads(z.read(f"rect1_json/{name}"))
    tip = np.asarray(d["tip_pose"], dtype=np.float64)
    obj = np.asarray(d["object_pose"], dtype=np.float64)
    return {"name": name, "dt": float((tip[-1, 0] - tip[0, 0]) / (len(tip) - 1)),
            "obj_init": obj[0, 1:4].copy(), "obj_final": obj[-1, 1:4].copy(), "tip_xy": tip[:, 1:3].copy()}


def push_make_split(n: int = 40) -> Split:
    """UltiBench split. train: rep 0, contact points s in {0,.2,.4,.6,.8} (seeded sample of n); test: ALL valid
    rep 1 pushes with s in {.1,.3,.5,.7,.9,1}; holdout (outside UltiBench's split, never used for anything but
    the final report): seeded sample of n rep 2 pushes with the test s values."""
    rng = np.random.default_rng(0)
    train_s = ("s=0.000", "s=0.200", "s=0.400", "s=0.600", "s=0.800")
    test_s = ("s=0.100", "s=0.300", "s=0.500", "s=0.700", "s=0.900", "s=1.000")
    with zipfile.ZipFile(PUSH_ZIP) as z:
        names = sorted(Path(x).name for x in z.namelist() if x.endswith(".json"))

    def pick(rep: str, svals: tuple[str, ...]) -> list[str]:
        pool = [x for x in names if rep in x and any(f"_{s}_" in x for s in svals)]
        out = []
        for i in rng.permutation(len(pool)):
            tr = push_trial(pool[i])
            if len(tr["tip_xy"]) >= 20 and 0.001 <= tr["dt"] <= 0.02:
                out.append(pool[i])
            if len(out) == n:
                break
        return sorted(out)

    def pick_all(rep: str, svals: tuple[str, ...]) -> list[str]:
        pool = [x for x in names if rep in x and any(f"_{s}_" in x for s in svals)]
        return sorted(x for x in pool if len(push_trial(x)["tip_xy"]) >= 20 and 0.001 <= push_trial(x)["dt"] <= 0.02)

    return {"train": pick("rep=0000", train_s), "test": pick_all("rep=0001", test_s),
            "holdout": pick("rep=0002", test_s)}


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def push_errors(trials: list[dict], finals: list[tuple[float, float, float]]) -> dict:
    pos = [math.hypot(f[0] - t["obj_final"][0], f[1] - t["obj_final"][1]) * 1e3 for t, f in zip(trials, finals)]
    yaw = [abs(math.degrees(wrap_angle(f[2] - t["obj_final"][2]))) for t, f in zip(trials, finals)]
    pos_rmse = float(np.sqrt(np.mean(np.square(pos))))
    yaw_rmse = float(np.sqrt(np.mean(np.square(yaw))))
    sims = []
    for t, f in zip(trials, finals):
        # UltiBench v0.2 SE(2) similarity: 1 - pose error / real displacement (edge-weighted yaw), floor 5 mm
        i, g = t["obj_init"], t["obj_final"]
        d_real = math.hypot(math.hypot(g[0] - i[0], g[1] - i[1]), PUSH_HALF * abs(wrap_angle(g[2] - i[2])))
        err = math.hypot(math.hypot(f[0] - g[0], f[1] - g[1]), PUSH_HALF * abs(wrap_angle(f[2] - g[2])))
        sims.append(100.0 * max(0.0, 1.0 - err / max(d_real, 0.005)))
    return {"pos_rmse_mm": pos_rmse, "yaw_rmse_deg": yaw_rmse, "score": pos_rmse + 0.5 * yaw_rmse,
            "similarity_pct": float(np.mean(sims)), "pos_median_mm": float(np.median(pos)),
            "n_pos_err_over_10mm": int(np.sum(np.asarray(pos) > 10.0))}


def push_xml(s: dict, mu_table: float, mu_pusher: float) -> str:
    sr = " ".join(map(str, s["solref"]))
    si = " ".join(map(str, s["solimp"]))
    return f"""
    <mujoco model="mit_push">
      <option timestep="{s['timestep']}" integrator="{s['integrator']}" cone="{s['cone']}"
              impratio="{s['impratio']}" noslip_iterations="{s['noslip_iterations']}"/>
      <worldbody>
        <geom name="table" type="plane" size="2 2 0.1" contype="0" conaffinity="0"/>
        <body name="rect1" pos="0 0 {PUSH_HALF_Z}">
          <freejoint/>
          <inertial pos="0 0 0" mass="{PUSH_MASS}" diaginertia="0.000576 0.000576 0.001130"/>
          <geom name="rect" type="box" size="{PUSH_HALF} {PUSH_HALF} {PUSH_HALF_Z}" contype="0" conaffinity="0"/>
        </body>
        <body name="pusher" mocap="true" pos="0 0.3 0.01">
          <geom name="pusher" type="cylinder" size="{PUSH_RADIUS} 0.015" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="table" geom2="rect" condim="{s['condim']}" friction="{mu_table} {mu_table} 0.005 0.0001 0.0001"
              solref="{sr}" solimp="{si}"/>
        <pair geom1="pusher" geom2="rect" condim="{s['condim']}" friction="{mu_pusher} {mu_pusher} 0.001 0.0001 0.0001"
              solref="{sr}" solimp="{si}"/>
      </contact>
    </mujoco>"""


def push_mujoco(trials: list[dict], s: dict, mu_table: float, mu_pusher: float) -> dict:
    model = mujoco.MjModel.from_xml_string(push_xml(s, mu_table, mu_pusher))
    data = mujoco.MjData(model)
    mocap = model.body("pusher").mocapid[0]
    pg, rg = model.geom("pusher").id, model.geom("rect").id
    finals = []
    gaps: list[float] = []
    steps = 0
    t0 = time.perf_counter()
    for tr in trials:
        mujoco.mj_resetData(model, data)
        ox, oy, oth = tr["obj_init"]
        data.qpos[:7] = [ox, oy, PUSH_HALF_Z, math.cos(oth / 2), 0.0, 0.0, math.sin(oth / 2)]
        data.mocap_pos[mocap] = [tr["tip_xy"][0, 0], tr["tip_xy"][0, 1], 0.01]
        mujoco.mj_forward(model, data)
        sub = max(1, round(tr["dt"] / model.opt.timestep))
        for k in range(1, len(tr["tip_xy"])):
            p0, p1 = tr["tip_xy"][k - 1], tr["tip_xy"][k]
            for j in range(1, sub + 1):
                f = j / sub
                data.mocap_pos[mocap, :2] = p0 + f * (p1 - p0)
                mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                c = data.contact[ci]
                if {c.geom1, c.geom2} == {pg, rg}:
                    gaps.append(float(c.dist))
            steps += 1
        finals.append((float(data.qpos[0]), float(data.qpos[1]), 2.0 * math.atan2(data.qpos[6], data.qpos[3])))
        check_mujoco_stable(data, tr["name"], s)
    wall = time.perf_counter() - t0
    out = push_errors(trials, finals)
    out.update(push_gap_stats(gaps))
    out["ctrl_steps_per_s"] = steps / wall
    return out


def check_mujoco_stable(data: mujoco.MjData, what: str, s: dict) -> None:
    bad = data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number + data.warning[mujoco.mjtWarning.mjWARN_BADQPOS].number
    if bad or not np.all(np.isfinite(data.qpos)):
        raise FloatingPointError(f"MuJoCo diverged on {what} with {s}")


def push_gap_stats(gaps: list[float]) -> dict:
    """Pusher-object gap while in contact: min (negative = penetration) and median (resting standoff)."""
    if not gaps:
        return {"min_gap_mm": float("nan"), "median_contact_gap_mm": float("nan")}
    return {"min_gap_mm": min(gaps) * 1e3, "median_contact_gap_mm": float(np.median(gaps)) * 1e3}


def push_ultisim(trials: list[dict], options: dict, mu_table: float, mu_pusher: float) -> dict:
    lines = []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        tips = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu_table:.6f} {mu_pusher:.6f} "
                     f"{len(tr['tip_xy'])} {tips}")
    t0 = time.perf_counter()
    out_lines = ultisim_bin("mit_push", "\n".join(lines) + "\n", options).strip().splitlines()
    wall = time.perf_counter() - t0
    assert len(out_lines) == len(trials)
    finals, mins, medians = [], [], []
    for line in out_lines:
        fx, fy, fth, gap, median_gap, _sps, _ms = (float(v) for v in line.split())
        finals.append((fx, fy, fth))
        mins.append(gap)
        if math.isfinite(median_gap):
            medians.append(median_gap)
    out = push_errors(trials, finals)
    out["min_gap_mm"] = min(mins) * 1e3
    out["median_contact_gap_mm"] = float(np.median(medians)) * 1e3 if medians else float("nan")
    out["ctrl_steps_per_s"] = sum(len(t["tip_xy"]) - 1 for t in trials) / wall
    return out


def evaluate_parts(split: Split, run: Callable[[list[dict]], dict]) -> dict:
    return {part: run([push_trial(n) for n in split[part]]) for part in ("train", "test", "holdout")}


def push_run_ultisim(split: Split, options: dict) -> dict:
    train = [push_trial(n) for n in split["train"]]
    fit = fit_friction(lambda a, b: push_ultisim(train, options, a, b)["score"])
    res = evaluate_parts(split, lambda trs: push_ultisim(trs, options, *fit["mu"]))
    res["fitted"] = fit
    return res


# World (monolithic incremental-potential solver, src/world.rs) runners. Options go to the World as key=value
# solver options (`world::SolverOptions::from_kv`, default base=fast). Trials are split over WORLD_JOBS processes.
WORLD_JOBS = int(os.environ.get("ULTIBENCH_WORLD_JOBS", "8"))


def world_bin(scene: str, lines: list[str], options: dict) -> list[str]:
    """Run `ultisim_bench world <scene>` over the lines in WORLD_JOBS parallel processes, outputs in order."""
    from concurrent.futures import ThreadPoolExecutor
    args = [str(BIN), "world", scene] + [f"{k}={v}" for k, v in sorted(options.items())]
    chunks = [lines[i::WORLD_JOBS] for i in range(WORLD_JOBS)]
    with ThreadPoolExecutor(WORLD_JOBS) as ex:
        outs = list(ex.map(lambda c: subprocess.check_output(args, input="\n".join(c) + "\n", text=True).strip().splitlines()
                           if c else [], chunks))
    res: list[str] = [""] * len(lines)
    for j, out in enumerate(outs):
        assert len(out) == len(chunks[j]), f"world {scene}: {len(out)} outputs for {len(chunks[j])} inputs"
        for k, line in enumerate(out):
            res[j + k * WORLD_JOBS] = line
    return res


def push_ultisim_world(trials: list[dict], options: dict, mu_table: float, mu_pusher: float) -> dict:
    lines = []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        tips = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu_table:.6f} {mu_pusher:.6f} "
                     f"{len(tr['tip_xy'])} {tips}")
    t0 = time.perf_counter()
    out_lines = world_bin("push", lines, options)
    wall = time.perf_counter() - t0
    finals, mins, medians, cpu_s = [], [], [], 0.0
    for line in out_lines:
        fx, fy, fth, gap, _sps, ms, _newton, _steps, median_gap = (float(v) for v in line.split())
        finals.append((fx, fy, fth))
        mins.append(gap)
        cpu_s += ms * 1e-3
        if math.isfinite(median_gap):
            medians.append(median_gap)
    out = push_errors(trials, finals)
    out["min_gap_mm"] = min(mins) * 1e3
    out["median_contact_gap_mm"] = float(np.median(medians)) * 1e3 if medians else float("nan")
    # Per-process rate (sum of per-trial wall times), comparable with the single-process legacy runner.
    out["ctrl_steps_per_s"] = sum(len(t["tip_xy"]) - 1 for t in trials) / cpu_s
    out["wall_s"] = wall
    return out


def push_run_ultisim_world(split: Split, options: dict) -> dict:
    """Same friction search on the same train pushes as the legacy runner."""
    train = [push_trial(n) for n in split["train"]]
    fit = fit_friction(lambda a, b: push_ultisim_world(train, options, a, b)["score"])
    res = evaluate_parts(split, lambda trs: push_ultisim_world(trs, options, *fit["mu"]))
    res["fitted"] = fit
    return res


def push_run_mujoco_default(split: Split) -> dict:
    train = [push_trial(n) for n in split["train"]]
    fit = fit_friction(lambda a, b: push_mujoco(train, MJ_DEFAULT, a, b)["score"])
    res = evaluate_parts(split, lambda trs: push_mujoco(trs, MJ_DEFAULT, *fit["mu"]))
    res["fitted"] = {**fit, "settings": MJ_DEFAULT}
    return res


Scorer = Callable[..., dict]  # (settings, *mu) -> {"score": ..., speed_key: ...}


def guarded(scorer: Scorer) -> Scorer:
    """A setting that makes MuJoCo diverge scores +inf, so the tuner rejects it (it is logged, not hidden)."""
    def inner(s: dict, *mu: float) -> dict:
        try:
            return scorer(s, *mu)
        except FloatingPointError:
            return {"score": float("inf")}
    return inner


def tune_mujoco(scorer: Scorer, speed_key: str, mu0: list[float] | None, rounds: int = 2) -> dict:
    """Coordinate descent over MJ_TUNE_SPACE starting from MuJoCo defaults, on the train split only. When mu0 is
    given, friction is refit after every round with the shared search. Every setting tried is logged with its
    train score and speed, so speed can be compared at matched accuracy."""
    s = dict(MJ_DEFAULT)
    mu = list(mu0) if mu0 is not None else []
    tried: list[dict] = []

    def run(settings: dict) -> float:
        r = scorer(settings, *mu)
        tried.append({"settings": settings, "mu": list(mu), "train_score": r["score"], speed_key: r.get(speed_key)})
        return r["score"]

    best = run(s)
    fit: dict = {}
    for _ in range(rounds):
        for key, values in MJ_TUNE_SPACE.items():
            for v in values:
                if v != s[key]:
                    sc = run({**s, key: v})
                    if sc < best:
                        best, s = sc, {**s, key: v}
        if mu0 is not None:
            refit = fit_friction(lambda *m: scorer(s, *m)["score"], ndim=len(mu))
            if refit["train_score"] < best:  # never trade the current optimum for a worse refit
                mu, best = refit["mu"], refit["train_score"]
            fit = {**refit, "mu": list(mu), "train_score": best,
                   "on_boundary": [not (MU_GRID[0] < m < MU_GRID[-1]) for m in mu]}
    return {**fit, "settings": s, "train_score": best, "tried": tried}


def push_run_mujoco_tuned(split: Split) -> dict:
    train = [push_trial(n) for n in split["train"]]
    scorer = guarded(lambda s, a, b: push_mujoco(train, s, a, b))
    fit0 = fit_friction(lambda a, b: scorer(MJ_DEFAULT, a, b)["score"])
    fit = tune_mujoco(scorer, "ctrl_steps_per_s", fit0["mu"])
    res = evaluate_parts(split, lambda trs: push_mujoco(trs, fit["settings"], *fit["mu"]))
    res["fitted"] = fit
    return res


# ----------------------------------------------------------------------------------------------------------
# Case 2: leaning M24x70 bolt, 60 s idle (analytic ground truth: Coulomb static equilibrium, zero drift)
# Geometry for BOTH simulators: the cell's own M24x70 collider (rc_engine manifest.json): hex head prism
# (across flats 36 mm, 15 mm high, flats facing +-z) and shank cylinder (r 12 mm, 70 mm), grey PLA at
# 680 kg/m3, pose from rc_engine tabletop.lean_pose. MuJoCo collides the prism mesh + cylinder; ultisim samples
# the same surfaces with points.
# ----------------------------------------------------------------------------------------------------------
def contestant_pack() -> Path:
    """The Reality Check contestant pack sits beside the ultisim checkout (any worktree depth)."""
    for p in ROOT.parents:
        if (p / "reality-check-contestant-pack").is_dir():
            return p / "reality-check-contestant-pack"
    raise FileNotFoundError(f"reality-check-contestant-pack not found above {ROOT}")


FASTENERS = contestant_pack() / "reality-check-practice" / "engine" / "rc_engine" / "assets" / "fasteners"
BOLT_DENSITY = 680.0  # rc_engine tabletop.PART_DENSITY
BOLT_MU = 1.2  # rc_engine PART_FRICTION (MuJoCo takes the max of part 1.2 and table 1.1)
BOLT_GAP = 0.0005  # rc_engine _LEAN_GAP
BOLT_SETTLE_S = 0.25
BOLT_IDLE_S = 60.0


@functools.cache
def bolt_part() -> dict:
    manifest = json.loads((FASTENERS / "manifest.json").read_text())
    p = next(x for x in manifest["parts"] if x["file"] == "bolt_m24x70.obj")
    head = next(c for c in p["colliders"] if c["name"] == "head")
    shank = next(c for c in p["colliders"] if c["name"] == "shank")
    ipd = np.asarray(p["inertia_per_density"]) * BOLT_DENSITY
    return {"af": p["across_flats"], "length": p["length"], "head_h": p["head_height"], "d": p["diameter"],
            "head": head, "shank": shank, "com": np.asarray(p["com"]), "mass": p["volume_m3"] * BOLT_DENSITY,
            "inertia": ipd}


def bolt_tip_over(b: dict) -> float:
    return math.atan2(0.5 * b["af"], 0.5 * (b["length"] + b["head_h"]) - float(b["com"][0]))


def bolt_pose(b: dict, lean_over_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """rc_engine tabletop.lean_pose for a wall x = 0 (free side +x) and table z = 0: (origin, rotation)."""
    theta = bolt_tip_over(b) + math.radians(lean_over_deg)
    n = np.array([-1.0, 0.0, 0.0])  # horizontal, into the face
    up = np.array([0.0, 0.0, 1.0])
    c, s = math.cos(theta), math.sin(theta)
    x = -c * up - s * n
    z = (n + s * x) / c
    full = b["length"] + b["head_h"]
    out = s * full - c * 0.5 * (b["af"] - b["d"]) + BOLT_GAP
    edge = -out * n + BOLT_GAP * up
    rot = np.column_stack([x, np.cross(z, x), z])
    return edge - 0.5 * full * x - 0.5 * b["af"] * z, rot


def bolt_hex_verts(b: dict) -> np.ndarray:
    h = b["head"]
    r = b["af"] / math.sqrt(3.0)
    return np.array([[h["pos"][0] + sx * h["half_height"], r * math.cos(k * math.pi / 3), r * math.sin(k * math.pi / 3)]
                     for sx in (-1, 1) for k in range(6)])


def bolt_samples(b: dict, n_ring: int = 16) -> np.ndarray:
    """Surface points of the same two colliders: hex corners + edge midpoints on both head faces, shank rims
    at the tip and at the head, and two intermediate shank rings."""
    hv = bolt_hex_verts(b)
    pts = list(hv)
    for f in range(2):
        for k in range(6):
            pts.append(0.5 * (hv[6 * f + k] + hv[6 * f + (k + 1) % 6]))
    sh = b["shank"]
    r = sh["radius"]
    for xs in np.linspace(sh["pos"][0] - sh["half_height"], sh["pos"][0] + sh["half_height"], 4):
        for k in range(n_ring):
            a = 2 * math.pi * k / n_ring
            pts.append([xs, r * math.cos(a), r * math.sin(a)])
    return np.asarray(pts)


def bolt_tilt_deg(rot: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(-rot[2, 0], -1.0, 1.0))))  # body +x points down to the head


def bolt_xml(s: dict, b: dict, origin: np.ndarray, rot: np.ndarray) -> str:
    sr = " ".join(map(str, s["solref"]))
    si = " ".join(map(str, s["solimp"]))
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, rot.ravel())
    hv = " ".join(f"{v:.9f}" for v in bolt_hex_verts(b).ravel())
    sh = b["shank"]
    I = b["inertia"]
    fr = f"{BOLT_MU} {BOLT_MU} 0.04 0.001 0.001"
    return f"""
    <mujoco model="leaning_bolt">
      <option timestep="{s['timestep']}" integrator="{s['integrator']}" cone="{s['cone']}"
              impratio="{s['impratio']}" noslip_iterations="{s['noslip_iterations']}"/>
      <asset><mesh name="hexhead" vertex="{hv}"/></asset>
      <worldbody>
        <geom name="table" type="plane" size="1 1 0.1" contype="0" conaffinity="0"/>
        <geom name="wall" type="box" pos="-0.05 0 0.1" size="0.05 0.2 0.1" contype="0" conaffinity="0"/>
        <body name="bolt" pos="{' '.join(map(str, origin))}" quat="{' '.join(map(str, quat))}">
          <freejoint/>
          <inertial pos="{' '.join(map(str, b['com']))}" mass="{b['mass']}"
                    fullinertia="{I[0]} {I[1]} {I[2]} {I[3]} {I[4]} {I[5]}"/>
          <geom name="head" type="mesh" mesh="hexhead" contype="0" conaffinity="0"/>
          <geom name="shank" type="cylinder" size="{sh['radius']} {sh['half_height']}" pos="{sh['pos'][0]} 0 0"
                quat="0.7071067811865476 0 0.7071067811865476 0" contype="0" conaffinity="0"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="table" geom2="head" condim="{s['condim']}" friction="{fr}" solref="{sr}" solimp="{si}"/>
        <pair geom1="table" geom2="shank" condim="{s['condim']}" friction="{fr}" solref="{sr}" solimp="{si}"/>
        <pair geom1="wall" geom2="head" condim="{s['condim']}" friction="{fr}" solref="{sr}" solimp="{si}"/>
        <pair geom1="wall" geom2="shank" condim="{s['condim']}" friction="{fr}" solref="{sr}" solimp="{si}"/>
      </contact>
    </mujoco>"""


def bolt_mujoco_one(s: dict, lean_over_deg: float) -> dict:
    b = bolt_part()
    origin, rot = bolt_pose(b, lean_over_deg)
    model = mujoco.MjModel.from_xml_string(bolt_xml(s, b, origin, rot))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    table, wall = model.geom("table").id, model.geom("wall").id
    for _ in range(round(BOLT_SETTLE_S / model.opt.timestep)):
        mujoco.mj_step(model, data)
    tilt0 = bolt_tilt_deg(data.xmat[1].reshape(3, 3))
    tip0 = data.xpos[1] + data.xmat[1].reshape(3, 3) @ np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0, 0])
    min_d = float("inf")
    t0 = time.perf_counter()
    n = round(BOLT_IDLE_S / model.opt.timestep)
    for _ in range(n):
        mujoco.mj_step(model, data)
        for ci in range(data.ncon):
            min_d = min(min_d, float(data.contact[ci].dist))
    wall_s = time.perf_counter() - t0
    check_mujoco_stable(data, f"bolt lean {lean_over_deg}", s)
    rot1 = data.xmat[1].reshape(3, 3)
    tip1 = data.xpos[1] + rot1 @ np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0, 0])
    rest = {table: [], wall: []}
    for ci in range(data.ncon):
        c = data.contact[ci]
        for g in (table, wall):
            if g in (c.geom1, c.geom2):
                rest[g].append(float(c.dist))
    return {"drift_deg": abs(bolt_tilt_deg(rot1) - tilt0), "tip_slide_mm": float(np.linalg.norm(tip1 - tip0)) * 1e3,
            "settled_tilt_deg": tilt0, "min_gap_mm": min_d * 1e3,
            "rest_gap_table_mm": min(rest[table]) * 1e3 if rest[table] else float("nan"),
            "rest_gap_wall_mm": min(rest[wall]) * 1e3 if rest[wall] else float("nan"),
            "sim_s_per_wall_s": BOLT_IDLE_S / wall_s}


def bolt_ultisim_one(options: dict, lean_over_deg: float) -> dict:
    b = bolt_part()
    origin, rot = bolt_pose(b, lean_over_deg)
    com_w = origin + rot @ b["com"]
    pts = bolt_samples(b) - b["com"]  # body frame at the centre of mass
    I = b["inertia"]
    j = 0.5 * np.array([I[1] + I[2] - I[0], I[0] + I[2] - I[1], I[0] + I[1] - I[2]])  # second moments
    dt = 0.05
    vals = [*com_w, *rot.ravel(), b["mass"], *j, BOLT_MU, BOLT_MU, dt, BOLT_IDLE_S,
            round(BOLT_SETTLE_S / dt), len(pts), *pts.ravel()]
    t0 = time.perf_counter()
    out = [float(v) for v in ultisim_bin("leaning_body", " ".join(f"{v:.12g}" for v in vals) + "\n", options).split()]
    wall_s = time.perf_counter() - t0
    min_c = out[1]

    def decode(q: list[float]) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(q[:3]), np.column_stack([q[3:6], q[6:9], q[9:12]])

    p0, a0 = decode(out[2:14])
    p1, a1 = decode(out[14:26])
    tip_local = np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0, 0]) - b["com"]
    world = p1 + (a1 @ pts.T).T
    tilt = lambda a: bolt_tilt_deg(a / np.linalg.norm(a, axis=0))
    return {"drift_deg": abs(tilt(a1) - tilt(a0)),
            "tip_slide_mm": float(np.linalg.norm((p1 + a1 @ tip_local) - (p0 + a0 @ tip_local))) * 1e3,
            "settled_tilt_deg": tilt(a0), "min_gap_mm": min_c * 1e3,
            "rest_gap_table_mm": float(world[:, 2].min()) * 1e3, "rest_gap_wall_mm": float(world[:, 0].min()) * 1e3,
            "sim_s_per_wall_s": BOLT_IDLE_S / wall_s}


def bolt_aggregate(per_angle: dict[str, dict]) -> dict:
    rows = list(per_angle.values())
    out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    out["min_gap_mm"] = min(r["min_gap_mm"] for r in rows)
    out["max_drift_deg"] = max(r["drift_deg"] for r in rows)
    out["per_angle"] = per_angle
    return out


def bolt_parts(split: Split, one: Callable[[float], dict]) -> dict:
    return {part: bolt_aggregate({f"+{a:g}deg": one(a) for a in split[part]}) for part in ("train", "test", "holdout")}


def bolt_run_ultisim(split: Split, options: dict) -> dict:
    return bolt_parts(split, lambda a: bolt_ultisim_one(options, a))


def bolt_ultisim_world_one(options: dict, lean_over_deg: float) -> dict:
    """Same part, pose, samples and metrics as bolt_ultisim_one, stepped by the World (adaptive steps)."""
    b = bolt_part()
    origin, rot = bolt_pose(b, lean_over_deg)
    com_w = origin + rot @ b["com"]
    pts = bolt_samples(b) - b["com"]
    I = b["inertia"]
    j = 0.5 * np.array([I[1] + I[2] - I[0], I[0] + I[2] - I[1], I[0] + I[1] - I[2]])
    dt = 0.05
    vals = [*com_w, *rot.ravel(), b["mass"], *j, BOLT_MU, BOLT_MU, dt, BOLT_IDLE_S,
            round(BOLT_SETTLE_S / dt), len(pts), *pts.ravel()]
    t0 = time.perf_counter()
    out = [float(v) for v in world_bin("leaning_body", [" ".join(f"{v:.12g}" for v in vals)], options)[0].split()]
    wall_s = time.perf_counter() - t0
    p0, a0 = np.asarray(out[2:5]), np.column_stack([out[5:8], out[8:11], out[11:14]])
    p1, a1 = np.asarray(out[14:17]), np.column_stack([out[17:20], out[20:23], out[23:26]])
    tip_local = np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0, 0]) - b["com"]
    world = p1 + (a1 @ pts.T).T
    tilt = lambda a: bolt_tilt_deg(a / np.linalg.norm(a, axis=0))
    return {"drift_deg": abs(tilt(a1) - tilt(a0)),
            "tip_slide_mm": float(np.linalg.norm((p1 + a1 @ tip_local) - (p0 + a0 @ tip_local))) * 1e3,
            "settled_tilt_deg": tilt(a0), "min_gap_mm": out[1] * 1e3,
            "rest_gap_table_mm": float(world[:, 2].min()) * 1e3, "rest_gap_wall_mm": float(world[:, 0].min()) * 1e3,
            "sim_s_per_wall_s": BOLT_IDLE_S / wall_s}


def bolt_run_ultisim_world(split: Split, options: dict) -> dict:
    return bolt_parts(split, lambda a: bolt_ultisim_world_one(options, a))


def bolt_run_mujoco_default(split: Split) -> dict:
    res = bolt_parts(split, lambda a: bolt_mujoco_one(MJ_DEFAULT, a))
    res["fitted"] = {"settings": MJ_DEFAULT}
    return res


def bolt_train_score(s: dict, angles: list[float]) -> dict:
    rows = [bolt_mujoco_one(s, a) for a in angles]
    return {"score": float(np.mean([r["drift_deg"] for r in rows])),
            "sim_s_per_wall_s": float(np.mean([r["sim_s_per_wall_s"] for r in rows]))}


def bolt_run_mujoco_tuned(split: Split) -> dict:
    """Solver settings tuned for least drift on the train angles (friction is the cell's, not fitted)."""
    fit = tune_mujoco(guarded(lambda s: bolt_train_score(s, split["train"])), "sim_s_per_wall_s", None)
    res = bolt_parts(split, lambda a: bolt_mujoco_one(fit["settings"], a))
    res["fitted"] = fit
    return res


def bolt_make_split() -> Split:
    return {"train": [8.0], "test": [3.0, 20.0], "holdout": [5.0, 14.0]}


# ----------------------------------------------------------------------------------------------------------
# Case 3: real hexagon peg in a hex socket (Zenodo 22802802, arXiv 2509.12151). A real arm under admittance
# control pushes a 62 mm hex peg tool around and into a hex socket (0.88 mm radial clearance); recorded at
# 100 Hz: tool pose and velocity, the commanded wrench (`ft_seq`, the control input) and the measured F/T
# wrench. Every simulator replays open-loop windows of H steps from the recorded state with the recorded
# commanded wrench, and is scored on the pose after H steps and on the contact force vs the measured one.
# Shared free-space dynamics (same for every simulator, not fitted per simulator): the arm behaves as a
# damper, F_cmd = c v, with c fitted by least squares on the contact-free calibration split
# cylinder_peg/sysid_no_con_10k; gravity is compensated by the controller (no bias in that fit).
# ----------------------------------------------------------------------------------------------------------
PEG_ZIP = DATA / "real_peg_hex_insertion.zip"
PEG_PACK = "real_world_datasets_pack"
PEG_H = 10  # window length in records
PEG_CALIB = "cylinder_peg/sysid_no_con_10k"
# Record t -> t+1 is driven by ft_seq[t + 1]: on the calibration split the displacement q[t+1] - q[t] correlates
# best with qvel[t+1], and ft_seq[t] with qvel[t].
PEG_FT_OFFSET = 1


class _ArrayUnpickler(pickle.Unpickler):
    """The pack stores episodes as pickled dicts of numpy arrays; only those classes may be rebuilt."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar"), ("builtins", "dict")}

    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to unpickle {module}.{name}")
        return super().find_class(module, name)


@functools.cache
def peg_episodes(split: str) -> list[dict]:
    with zipfile.ZipFile(PEG_ZIP) as z:
        with zipfile.ZipFile(io.BytesIO(z.read(f"{PEG_PACK}/{split}/episode.npz"))) as npz:
            raw = npz.read("episodes.npy")
    buf = io.BytesIO(raw)
    version = np.lib.format.read_magic(buf)
    read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    read_header(buf)  # header of an object array: the payload after it is a pickle
    eps = _ArrayUnpickler(buf).load()
    return [dict(e) for e in eps]


@functools.cache
def peg_model_xml(split: str) -> tuple[str, dict[str, bytes]]:
    with zipfile.ZipFile(PEG_ZIP) as z:
        manifest = json.loads(z.read(f"{PEG_PACK}/manifest.json"))
        rel = manifest[split]["abstract"]
        xml = z.read(f"{PEG_PACK}/{rel}").decode()
        base = posixpath.dirname(f"{PEG_PACK}/{rel}")
        assets = {ref: z.read(posixpath.normpath(posixpath.join(base, ref)))
                  for ref in set(re.findall(r'file\s*=\s*"([^"]*)"', xml))}
    return xml, assets


@functools.cache
def peg_damping() -> dict:
    """Least-squares damper F_cmd = c v (+ bias) per axis on the contact-free calibration split, and the record
    interval implied by the data: the pack's `timestep` column says 0.01 s, but q[t+1] - q[t] = qvel * 0.098 s
    (least squares, correlation 0.99), so records are ~10 Hz; positions, the scored quantity, are trusted."""
    eps = peg_episodes(PEG_CALIB)
    dq = np.concatenate([e["qpos"][1:, :3] - e["qpos"][:-1, :3] for e in eps]).ravel()
    vq = np.concatenate([e["qvel"][1:, :3] for e in eps]).ravel()
    record_dt = float(dq @ vq / (vq @ vq))
    v = np.concatenate([e["qvel"] for e in eps])
    f = np.concatenate([e["ft_seq"][:, 1] for e in eps])
    out = {}
    for ax in range(6):
        x = np.stack([v[:, ax], np.ones(len(v))], 1)
        coef, *_ = np.linalg.lstsq(x, f[:, ax], rcond=None)
        out[ax] = (float(coef[0]), float(coef[1]))
    # Isotropic damper (ultisim's AffineBody damping is isotropic; MuJoCo gets the same values).
    c_lin = float(np.mean([out[a][0] for a in range(3)]))
    c_ang = float(np.mean([out[a][0] for a in range(3, 6)]))
    return {"c_lin": c_lin, "record_dt": record_dt, "per_axis": [out[a][0] for a in range(6)], "c_ang": c_ang, "bias": [out[a][1] for a in range(6)], "source": PEG_CALIB}


def peg_xml(split: str, s: dict, mu: float) -> tuple[str, dict[str, bytes]]:
    xml, assets = peg_model_xml(split)
    damp = peg_damping()
    xml = re.sub(r"<option[^>]*/>", f'<option timestep="{s["timestep"]}" integrator="{s["integrator"]}" '
                 f'cone="{s["cone"]}" impratio="{s["impratio"]}" noslip_iterations="{s["noslip_iterations"]}" '
                 f'gravity="0 0 0"/>', xml, count=1)
    joints = "".join(f'<joint name="slide{a}" type="slide" axis="{" ".join("1" if i == a else "0" for i in range(3))}" '
                     f'damping="{damp["c_lin"]}"/>' for a in range(3))
    joints += f'<joint name="rot" type="ball" damping="{damp["c_ang"]}"/>'
    assert xml.count('<joint type="free" />') == 1
    xml = xml.replace('<joint type="free" />', joints)
    xml = re.sub(r'\s(solref|solimp|friction|condim)="[^"]*"', "", xml)
    sr, si = " ".join(map(str, s["solref"])), " ".join(map(str, s["solimp"]))
    default = (f'<default><geom solref="{sr}" solimp="{si}" condim="{s["condim"]}" '
               f'friction="{mu} 0.005 0.0001"/></default>')
    xml = xml.replace("<asset>", default + "<asset>", 1)
    return xml, assets


def peg_windows(eps: list[dict]) -> list[tuple[int, int]]:
    return [(ei, t0) for ei, e in enumerate(eps) for t0 in range(0, len(e["qpos"]) - PEG_H, PEG_H)]


def peg_ids(split: Split, part: str) -> dict[str, list[int]]:
    """Split ids are "<pack split>#<episode>"; grouped by pack split."""
    out: dict[str, list[int]] = {}
    for x in split[part]:
        name, ep = x.split("#")
        out.setdefault(name, []).append(int(ep))
    return out


def quat_angle_deg(qa: np.ndarray, qb: np.ndarray) -> float:
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qa, qb)) / (np.linalg.norm(qa) * np.linalg.norm(qb))))))


def peg_metrics(rows: list[dict], wall_s: float) -> dict:
    """rows: per window {pos_err_mm, rot_err_deg, f_sim (H,3), f_meas (H,3), skipped}. All simulators are scored
    on the windows every simulator could start (a skipped window is counted, not hidden)."""
    used = [r for r in rows if not r["skipped"]]
    if len(used) != len(rows):
        raise RuntimeError(f"{len(rows) - len(used)} windows could not start; every simulator must be scored on "
                           "the same windows")
    f_sim = np.concatenate([r["f_sim"] for r in used])
    f_meas = np.concatenate([r["f_meas"] for r in used])
    contact = np.linalg.norm(f_meas, axis=1) > 2.0
    return {"pos_err_mm": float(np.mean([r["pos_err_mm"] for r in used])),
            "rot_err_deg": float(np.mean([r["rot_err_deg"] for r in used])),
            "force_rmse_N": float(np.sqrt(np.mean(np.sum((f_sim - f_meas) ** 2, axis=1)))),
            "force_rmse_contact_N": float(np.sqrt(np.mean(np.sum((f_sim[contact] - f_meas[contact]) ** 2, axis=1)))),
            "score": float(np.mean([r["pos_err_mm"] for r in used]))
            + float(np.sqrt(np.mean(np.sum((f_sim - f_meas) ** 2, axis=1)))),
            "n_windows": len(used), "window_steps_per_s": len(used) * PEG_H / wall_s,
            "max_start_shift_mm": max((r.get("start_shift_mm", 0.0) for r in used), default=0.0),
            "max_start_turn_deg": max((r.get("start_turn_deg", 0.0) for r in used), default=0.0)}


def peg_mujoco(ids: dict[str, list[int]], s: dict, mu: float) -> dict:
    rows: list[dict] = []
    wall = 0.0
    for split, eps_idx in ids.items():
        xml, assets = peg_xml(split, s, mu)
        model = mujoco.MjModel.from_xml_string(xml, assets)
        data = mujoco.MjData(model)
        body = 1
        p0 = model.body_pos[body].copy()
        sub = max(1, round(peg_damping()["record_dt"] / model.opt.timestep))
        eps = peg_episodes(split)
        for ei in eps_idx:
            e = eps[ei]
            for t0 in range(0, len(e["qpos"]) - PEG_H, PEG_H):
                t_start = time.perf_counter()
                mujoco.mj_resetData(model, data)
                data.qpos[:3] = e["qpos"][t0, :3] - p0
                data.qpos[3:7] = e["qpos"][t0, 3:7]
                rmat = np.zeros(9)
                mujoco.mju_quat2Mat(rmat, e["qpos"][t0, 3:7])
                data.qvel[:3] = e["qvel"][t0, :3]
                data.qvel[3:6] = rmat.reshape(3, 3).T @ e["qvel"][t0, 3:6]
                f_sim = np.zeros((PEG_H, 3))
                for k in range(PEG_H):
                    data.xfrc_applied[body] = e["ft_seq"][t0 + k + PEG_FT_OFFSET, 1]
                    acc = np.zeros(3)
                    for _ in range(sub):
                        mujoco.mj_step(model, data)
                        acc += data.qfrc_constraint[:3]
                    f_sim[k] = acc / sub
                wall += time.perf_counter() - t_start
                check_mujoco_stable(data, f"{split}#{ei}@{t0}", s)
                rows.append({"pos_err_mm": float(np.linalg.norm(data.qpos[:3] + p0 - e["qpos"][t0 + PEG_H, :3])) * 1e3,
                             "rot_err_deg": quat_angle_deg(data.qpos[3:7], e["qpos"][t0 + PEG_H, 3:7]),
                             "f_sim": f_sim, "f_meas": e["wrench_data"][t0 + 1:t0 + PEG_H + 1, :3], "skipped": False,
                             "key": (split, ei, t0)})
    return {"rows": rows, "wall_s": wall}


@functools.cache
def peg_scene(split: str) -> dict:
    """Hex pocket of the split's socket measured on the MuJoCo collision meshes by ray casting, and the tool's
    surface sample points (body frame at the centre of mass) from its collision meshes."""
    xml, assets = peg_xml(split, MJ_DEFAULT, 1.0)
    m = mujoco.MjModel.from_xml_string(xml, assets)
    d = mujoco.MjData(m)
    d.qpos[2] = 2.0  # tool far above the socket
    mujoco.mj_forward(m, d)
    socket = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("socket_")
              and m.geom_contype[g]]
    # mesh geoms are recentred by MuJoCo, so the socket frame origin (the hole axis) is read from the XML
    pos = re.search(r'name="socket_[a-z]+_g0" pos="([^"]+)"', xml)
    assert pos is not None, f"{split}: socket frame not found"
    centre = np.array([float(x) for x in pos.group(1).split()])
    top_z = max(float((m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:m.mesh_vertadr[m.geom_dataid[g]] + m.mesh_vertnum[m.geom_dataid[g]]]
                       @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].max()) for g in socket)
    gid = np.zeros(1, np.int32)
    mid = np.array([centre[0], centre[1], top_z - 0.02])
    assert mujoco.mj_ray(m, d, mid, np.array([0, 0, 1.0]), None, 1, -1, gid) == -1, "ray origin not in the hole"
    angles = np.radians(np.arange(0.0, 360.0, 0.5))
    radii = np.array([mujoco.mj_ray(m, d, mid, np.array([math.cos(a), math.sin(a), 0.0]), None, 1, -1, gid) for a in angles])
    floor = top_z - mujoco.mj_ray(m, d, np.array([centre[0], centre[1], top_z + 0.01]), np.array([0, 0, -1.0]), None, 1, -1, gid) + 0.01
    inradius = float(radii.min())
    yaw = float(angles[radii.argmin()]) % (math.pi / 3)
    # Tool sample points: hex tip prism edges and flat midlines, its chamfered end face, and the base underside.
    body = 1
    com = m.body_ipos[body].copy()
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or not m.geom_contype[g]:
            continue
        mid_ = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid_]:m.mesh_vertadr[mid_] + m.mesh_vertnum[mid_]]
        gm = np.zeros(9)
        mujoco.mju_quat2Mat(gm, m.geom_quat[g])
        vb = v @ gm.reshape(3, 3).T + m.geom_pos[g]  # body frame
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if "tip" in name:
            zs = np.unique(np.round(vb[:, 2], 5))
            rings = {z: vb[np.abs(vb[:, 2] - z) < 1e-5] for z in zs}
            back, front = zs.min(), zs[-2]
            ring_b = sorted(rings[back].tolist(), key=lambda p: math.atan2(p[1], p[0]))
            ring_b = np.unique(np.round(ring_b, 6), axis=0)
            ring_b = np.array(sorted(ring_b.tolist(), key=lambda p: math.atan2(p[1], p[0])))
            for z in np.linspace(back, front, 8):
                for k in range(len(ring_b)):
                    a, b = ring_b[k], ring_b[(k + 1) % len(ring_b)]
                    for f in (0.0, 1 / 3, 2 / 3):
                        pts.append([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), z])
            end = rings[zs.max()]
            pts += end.tolist()
            pts.append([0.0, 0.0, float(zs.max())])
            pts += (0.5 * end).tolist()
        else:
            zmax = vb[:, 2].max()
            pts += vb[vb[:, 2] > zmax - 1e-5].tolist()
    pts = np.unique(np.round(np.asarray(pts), 7), axis=0) - com
    return {"centre": centre[:2].tolist(), "top_z": top_z, "floor_z": float(floor), "depth": top_z - float(floor),
            "inradius": inradius, "corner_radius": float(radii.max()), "yaw": yaw, "points": pts, "com": com,
            "mass": float(m.body_mass[body]), "inertia": m.body_inertia[body].copy(), "body_pos0": m.body_pos[body].copy()}


def peg_ultisim(ids: dict[str, list[int]], options: dict, mu: float) -> dict:
    damp = peg_damping()
    rows: list[dict] = []
    wall = 0.0
    for split, eps_idx in ids.items():
        sc = peg_scene(split)
        I = sc["inertia"]
        j = 0.5 * np.array([I[1] + I[2] - I[0], I[0] + I[2] - I[1], I[0] + I[1] - I[2]])
        head = [*sc["centre"], sc["top_z"], sc["depth"], sc["inradius"], sc["yaw"], sc["floor_z"]]
        pts = sc["points"]
        eps = peg_episodes(split)
        lines, keys = [], []
        for ei in eps_idx:
            e = eps[ei]
            for t0 in range(0, len(e["qpos"]) - PEG_H, PEG_H):
                rmat = np.zeros(9)
                mujoco.mju_quat2Mat(rmat, e["qpos"][t0, 3:7])
                R = rmat.reshape(3, 3)
                r_com = R @ sc["com"]
                p_com = e["qpos"][t0, :3] + r_com
                w = e["qvel"][t0, 3:6]
                v_com = e["qvel"][t0, :3] + np.cross(w, r_com)
                wr = e["ft_seq"][t0 + PEG_FT_OFFSET:t0 + PEG_H + PEG_FT_OFFSET, 1].ravel()
                vals = [*head, *p_com, *R.ravel(), *v_com, *w, sc["mass"], *j, damp["c_lin"], damp["c_ang"], mu,
                        damp["record_dt"], PEG_H, *wr, len(pts), *pts.ravel()]
                lines.append(" ".join(f"{x:.10g}" for x in vals))
                keys.append((split, ei, t0))
        t_start = time.perf_counter()
        out = ultisim_bin("peg_rollout", "\n".join(lines) + "\n", options).strip().splitlines()
        wall += time.perf_counter() - t_start
        assert len(out) == len(keys)
        for (split_, ei, t0), line in zip(keys, out):
            e = eps[ei]
            if line.startswith("infeasible"):
                rows.append({"skipped": True, "key": (split_, ei, t0)})
                continue
            v = [float(x) for x in line.split()]
            shift, turn, q = v[2], v[3], v[4:16]
            f_sim = np.asarray(v[16:16 + 3 * PEG_H]).reshape(PEG_H, 3)
            A = np.column_stack([q[3:6], q[6:9], q[9:12]])
            origin = np.asarray(q[:3]) - A @ sc["com"]
            U, _, Vt = np.linalg.svd(A)
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, (U @ Vt).ravel())
            rows.append({"pos_err_mm": float(np.linalg.norm(origin - e["qpos"][t0 + PEG_H, :3])) * 1e3,
                         "rot_err_deg": quat_angle_deg(quat, e["qpos"][t0 + PEG_H, 3:7]), "f_sim": f_sim,
                         "f_meas": e["wrench_data"][t0 + 1:t0 + PEG_H + 1, :3], "skipped": False,
                         "start_shift_mm": shift * 1e3, "start_turn_deg": turn, "key": (split_, ei, t0)})
    return {"rows": rows, "wall_s": wall}


def peg_eval(run: Callable[[dict[str, list[int]]], dict], ids: dict[str, list[int]]) -> dict:
    r = run(ids)
    return peg_metrics(r["rows"], r["wall_s"])


def peg_parts(split: Split, run: Callable[[dict[str, list[int]]], dict]) -> dict:
    return {part: peg_eval(run, peg_ids(split, part)) for part in ("train", "test", "holdout")}


def peg_run_ultisim(split: Split, options: dict) -> dict:
    train = peg_ids(split, "train")
    fit = fit_friction(lambda mu: peg_eval(lambda i: peg_ultisim(i, options, mu), train)["score"], ndim=1)
    res = peg_parts(split, lambda i: peg_ultisim(i, options, fit["mu"][0]))
    sc = peg_scene("hexagon_peg/test_25k")
    res["fitted"] = {**fit, "damping": peg_damping(),
                     "hex_pocket": {k: sc[k] for k in ("centre", "top_z", "depth", "inradius", "corner_radius", "yaw")},
                     "n_sample_points": len(sc["points"])}
    return res


def peg_run_mujoco_default(split: Split) -> dict:
    train = peg_ids(split, "train")
    fit = fit_friction(lambda mu: peg_eval(lambda i: peg_mujoco(i, MJ_DEFAULT, mu), train)["score"], ndim=1)
    res = peg_parts(split, lambda i: peg_mujoco(i, MJ_DEFAULT, fit["mu"][0]))
    res["fitted"] = {**fit, "settings": MJ_DEFAULT, "damping": peg_damping()}
    return res


def peg_run_mujoco_tuned(split: Split) -> dict:
    train = peg_ids(split, "train")
    scorer = guarded(lambda s, mu: peg_eval(lambda i: peg_mujoco(i, s, mu), train))
    fit0 = fit_friction(lambda mu: scorer(MJ_DEFAULT, mu)["score"], ndim=1)
    fit = tune_mujoco(scorer, "window_steps_per_s", fit0["mu"])
    res = peg_parts(split, lambda i: peg_mujoco(i, fit["settings"], fit["mu"][0]))
    res["fitted"] = {**fit, "damping": peg_damping()}
    return res


def peg_make_split() -> Split:
    """train: the pack's own hexagon sysid split (8 of 20 episodes, socket 5 mm lower); test / holdout: the two
    halves of the hexagon test split."""
    return {"train": [f"hexagon_peg/sysid_10k#{i}" for i in range(8)],
            "test": [f"hexagon_peg/test_25k#{i}" for i in range(25)],
            "holdout": [f"hexagon_peg/test_25k#{i}" for i in range(25, 50)]}


# ----------------------------------------------------------------------------------------------------------
# Shared: coordinate-descent fit over a dict of named grids (physical parameters, and for "MuJoCo tuned" also
# the solver settings), on the train split only. Every point tried is logged with its score and speed.
# ----------------------------------------------------------------------------------------------------------
def fit_cd(score: Callable[[dict], dict], grid: dict[str, list], start: dict, speed_key: str, rounds: int = 2) -> dict:
    cur = dict(start)
    tried: list[dict] = []

    def run(p: dict) -> float:
        r = score(p)
        tried.append({"params": p, "train_score": r["score"], speed_key: r.get(speed_key)})
        return r["score"]

    best = run(cur)
    for _ in range(rounds):
        for key, values in grid.items():
            for v in values:
                if v != cur[key]:
                    sc = run({**cur, key: v})
                    if sc < best:
                        best, cur = sc, {**cur, key: v}
    phys = {k: v for k, v in grid.items() if k not in MJ_TUNE_SPACE}
    on_edge = {k: cur[k] in (vals[0], vals[-1]) for k, vals in phys.items() if isinstance(vals[0], (int, float))}
    # "tried" doubles as the matched-accuracy speed log; it carries the settings under "settings"
    for t in tried:
        t["settings"] = {k: v for k, v in t["params"].items() if k in MJ_TUNE_SPACE}
    return {"params": cur, "train_score": best, "on_grid_edge": on_edge, "tried": tried,
            "settings": {k: v for k, v in cur.items() if k in MJ_TUNE_SPACE} or None}


MJ_INTEGRATORS = {"Euler": mujoco.mjtIntegrator.mjINT_EULER, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
                  "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT, "RK4": mujoco.mjtIntegrator.mjINT_RK4}
MJ_CONES = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}


def apply_mj_settings(model: mujoco.MjModel, s: dict) -> None:
    """Solver settings on a compiled model: options, and solref / solimp / condim on every geom."""
    model.opt.timestep = s["timestep"]
    model.opt.integrator = MJ_INTEGRATORS[s["integrator"]]
    model.opt.cone = MJ_CONES[s["cone"]]
    model.opt.impratio = s["impratio"]
    model.opt.noslip_iterations = s["noslip_iterations"]
    model.geom_solref[:] = s["solref"]
    model.geom_solimp[:, :3] = s["solimp"]
    model.geom_condim[:] = s["condim"]


# ----------------------------------------------------------------------------------------------------------
# Case 4: real Franka copper ring insertion (Zenodo 6364950), UltiBench v0.2 protocol: the ring is a point
# under Cartesian impedance tracking the recorded reference x_ref, in a chamfered hole whose size, impedance
# and friction are fitted on slot 1; scored on the hard (+-2, +-3 mm) misaligned attempts of slots 2, 3, 4
# against the recorded pose and the ATI Nano25 normal force. Each slot's hole centre and floor come from that
# slot's 0-offset attempts (geometric calibration, never scored). Same geometry in both simulators: MuJoCo's
# hole is 48 convex sector meshes of the same chamfered bore, offset outward by the probe sphere's radius so
# the sphere centre's free space equals ultisim's point free space.
# ----------------------------------------------------------------------------------------------------------
RING_ZIP = DATA / "copper_rings_insertion.zip"
RING_HARD = {"x+2", "x-2", "x+3", "x-3", "y+2", "y-2", "y+3", "y-3"}
RING_EASY = {"x+1", "x-1", "y+1", "y-1"}
RING_DEPTH = 0.020
RING_PROBE_R = 0.0005
RING_PHYS_GRID: dict[str, list] = {
    "kp_xy": [200.0, 400.0, 900.0, 1600.0, 3000.0, 6000.0, 12000.0],
    "kp_z": [200.0, 400.0, 900.0, 1600.0, 3000.0, 6000.0, 12000.0],
    "kd": [8.0, 15.0, 30.0, 60.0, 120.0, 240.0], "hole_r": [0.0002, 0.0004, 0.0006, 0.0009, 0.0012, 0.0018, 0.0025, 0.0035],
    "top_z": [0.0015, 0.0025, 0.0035, 0.0045, 0.0055, 0.0065, 0.008, 0.010], "mu": [0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6],
}
RING_START = {"kp_xy": 900.0, "kp_z": 900.0, "kd": 60.0, "hole_r": 0.0012, "top_z": 0.0045, "mu": 0.25}


@functools.cache
def ring_files() -> list[str]:
    with zipfile.ZipFile(RING_ZIP) as z:
        return sorted(n for n in z.namelist() if "/x_" in n and "/x_ref_" not in n and n.endswith(".csv"))


@functools.cache
def ring_csv(name: str) -> np.ndarray:
    with zipfile.ZipFile(RING_ZIP) as z:
        return np.loadtxt(io.BytesIO(z.read(name)), delimiter=",")


@functools.cache
def ring_slot_origin(slot: str) -> tuple[float, float, float]:
    zero = [f for f in ring_files() if f.startswith(f"kd-feb4/{slot}/0/")]
    pts = [ring_csv(f)[int(np.argmin(ring_csv(f)[:, 2])), :3] for f in zero]
    return tuple(np.mean(pts, axis=0).tolist())


@functools.cache
def ring_attempt(name: str) -> dict:
    slot = name.split("/")[1]
    o = np.asarray(ring_slot_origin(slot))
    x = ring_csv(name)[:, :3] - o
    xr = ring_csv(name.replace("/x_", "/x_ref_"))[:, :3] - o
    ft = ring_csv(name.replace("/x_", "/ft_tool_"))[:, :3]
    idx = np.where(xr[:, 2] < 0.025)[0]  # contact-rich window, 2x subsampled (~50 Hz), as UltiBench v0.2
    i0, i1 = int(idx[0]), int(idx[-1]) + 1
    return {"name": name, "dt": 0.02, "x_real": x[i0:i1:2].copy(), "x_ref": xr[i0:i1:2].copy(),
            "fz_real": ft[i0:i1:2, 2].copy()}


def ring_make_split() -> Split:
    def ok(f: str) -> bool:
        return int((ring_csv(f.replace("/x_", "/x_ref_"))[:, 2] - ring_slot_origin(f.split("/")[1])[2] < 0.025).sum()) >= 30
    s1 = [f for f in ring_files() if f.startswith("kd-feb4/1/")]
    train = [f for f in s1[:: max(len(s1) // 24, 1)][:24] if ok(f)]  # UltiBench v0.2 train attempts
    test = [f for f in ring_files() if f.split("/")[1] in "234" and f.split("/")[2] in RING_HARD and ok(f)]
    hold = [f for f in ring_files() if f.split("/")[1] in "234" and f.split("/")[2] in RING_EASY and ok(f)]
    return {"train": train, "test": test, "holdout": hold}


def ring_scores(eps: list[dict], preds: list[tuple[np.ndarray, np.ndarray]], wall_s: float, gaps: list[float]) -> dict:
    pos, fz, sims = [], [], []
    for ep, (x, f) in zip(eps, preds):
        p = float(np.sqrt(np.mean(np.sum((x - ep["x_real"]) ** 2, axis=1))))
        fr = float(np.sqrt(np.mean((np.abs(f) - np.abs(ep["fz_real"])) ** 2)))
        travel = float(np.sqrt(np.mean(np.sum((ep["x_real"] - ep["x_real"][0]) ** 2, axis=1))))
        fref = float(np.sqrt(np.mean(ep["fz_real"] ** 2)))
        sims.append(0.6 * 100 * max(0.0, 1 - p / max(travel, 0.005)) + 0.4 * 100 * max(0.0, 1 - fr / max(fref, 1.5)))
        pos.append(p * 1e3)
        fz.append(fr)
    steps = sum(len(e["x_ref"]) for e in eps)
    return {"pos_rmse_mm": float(np.mean(pos)), "fz_rmse_N": float(np.mean(fz)), "similarity_pct": float(np.mean(sims)),
            "score": 100.0 - float(np.mean(sims)), "min_gap_mm": min(gaps) * 1e3, "ctrl_steps_per_s": steps / wall_s}


def ring_ultisim(eps: list[dict], options: dict, p: dict) -> dict:
    chamfer_r = p["hole_r"] + 0.0012
    lines = [f"{ep['x_real'][0][0]:.6f} {ep['x_real'][0][1]:.6f} {ep['x_real'][0][2]:.6f} {ep['dt']:.4f} "
             f"{p['kp_xy']:.1f} {p['kp_z']:.1f} {p['kd']:.1f} {p['hole_r']:.6f} {chamfer_r:.6f} {p['top_z']:.6f} "
             f"{p['mu']:.3f} {len(ep['x_ref'])} " + " ".join(f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f}" for q in ep["x_ref"])
             for ep in eps]
    t0 = time.perf_counter()
    out = ultisim_bin("insertion_replay", "\n".join(lines) + "\n", options).strip().splitlines()
    wall = time.perf_counter() - t0
    preds, gaps = [], []
    for line in out:
        v = [float(x) for x in line.split()]
        arr = np.asarray(v[2:]).reshape(-1, 4)
        preds.append((arr[:, :3], arr[:, 3]))
        gaps.append(v[1])
    return ring_scores(eps, preds, wall, gaps)


def ring_hole_xml(p: dict, n: int = 48, outer: float = 0.03) -> tuple[str, str]:
    """The ultisim ChamferedHole (bore hole_r, chamfer to hole_r + 1.2 mm over max(1.2 mm, 1 mm) depth, floor
    RING_DEPTH under top_z) as n convex sector prisms, offset outward by the probe radius."""
    hr, top = p["hole_r"], p["top_z"]
    cr = hr + 0.0012
    cd = max(cr - hr, 0.001)
    zc, zf = top - cd, top - RING_DEPTH
    rs = RING_PROBE_R
    # offset the (r, z) profile away from free space by rs: bore r + rs, top z - rs, floor z - rs, cone along -n
    L = math.hypot(cr - hr, cd)
    nr, nz = -cd / L, (cr - hr) / L  # cone normal into free space
    c0 = (hr - rs * nr, zc - rs * nz)  # a point on the offset cone line, direction (cr - hr, cd)
    def cone_at_r(r: float) -> float:
        return c0[1] + (r - c0[0]) * cd / (cr - hr)
    def cone_at_z(z: float) -> float:
        return c0[0] + (z - c0[1]) * (cr - hr) / cd
    rb = hr + rs
    prof = [(rb, zf - rs), (rb, cone_at_r(rb)), (cone_at_z(top - rs), top - rs), (outer, top - rs), (outer, zf - rs)]
    k = 1.0 / math.cos(math.pi / n)
    meshes, geoms = [], []
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        verts = [(r * k * math.cos(a), r * k * math.sin(a), z) for a in (a0, a1) for r, z in prof]
        meshes.append(f'<mesh name="sec{i}" vertex="{" ".join(f"{c:.7f}" for v in verts for c in v)}"/>')
        geoms.append(f'<geom type="mesh" mesh="sec{i}"/>')
    floor = f'<geom type="box" pos="0 0 {zf - rs - 0.005}" size="{outer} {outer} 0.005"/>'
    return "".join(meshes), "".join(geoms) + floor


def ring_mujoco(eps: list[dict], s: dict, p: dict) -> dict:
    meshes, geoms = ring_hole_xml(p)
    xml = f"""
    <mujoco model="copper_ring">
      <option gravity="0 0 0"/>
      <default><geom friction="{p['mu']} 0.005 0.0001"/></default>
      <asset>{meshes}</asset>
      <worldbody>{geoms}
        <body name="ring" pos="0 0 0">
          <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.5" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="probe" type="sphere" size="{RING_PROBE_R}"/>
        </body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    apply_mj_settings(model, s)
    data = mujoco.MjData(model)
    kp = np.array([p["kp_xy"], p["kp_xy"], p["kp_z"]])
    preds, gaps = [], [float("inf")]
    t0 = time.perf_counter()
    for ep in eps:
        mujoco.mj_resetData(model, data)
        data.qpos[:3] = ep["x_real"][0]
        mujoco.mj_forward(model, data)
        sub = max(1, round(ep["dt"] / model.opt.timestep))
        x = np.empty_like(ep["x_real"])
        fz = np.empty(len(ep["x_ref"]))
        for k, xr in enumerate(ep["x_ref"]):
            acc = 0.0
            for _ in range(sub):
                data.qfrc_applied[:3] = kp * (xr - data.qpos[:3]) - p["kd"] * data.qvel[:3]
                mujoco.mj_step(model, data)
                acc += float(data.qfrc_constraint[2])
                for ci in range(data.ncon):
                    gaps.append(float(data.contact[ci].dist))
            x[k] = data.qpos[:3]
            fz[k] = acc / sub
        check_mujoco_stable(data, ep["name"], s)
        preds.append((x, fz))
    return ring_scores(eps, preds, time.perf_counter() - t0, [min(gaps)])


def ring_parts(split: Split, run: Callable[[list[dict]], dict]) -> dict:
    return {part: run([ring_attempt(n) for n in split[part]]) for part in ("train", "test", "holdout")}


def ring_run_ultisim(split: Split, options: dict) -> dict:
    train = [ring_attempt(n) for n in split["train"]]
    fit = fit_cd(lambda p: ring_ultisim(train, options, p), RING_PHYS_GRID, RING_START, "ctrl_steps_per_s")
    res = ring_parts(split, lambda eps: ring_ultisim(eps, options, fit["params"]))
    res["fitted"] = fit
    return res


def ring_run_mujoco_default(split: Split) -> dict:
    train = [ring_attempt(n) for n in split["train"]]
    sc = guarded(lambda p: ring_mujoco(train, MJ_DEFAULT, p))
    fit = fit_cd(sc, RING_PHYS_GRID, RING_START, "ctrl_steps_per_s")
    res = ring_parts(split, lambda eps: ring_mujoco(eps, MJ_DEFAULT, fit["params"]))
    res["fitted"] = {**fit, "settings": MJ_DEFAULT}
    return res


def ring_run_mujoco_tuned(split: Split) -> dict:
    train = [ring_attempt(n) for n in split["train"]]
    sc = guarded(lambda p: ring_mujoco(train, {k: p[k] for k in MJ_TUNE_SPACE}, p))
    fit = fit_cd(sc, {**MJ_TUNE_SPACE, **RING_PHYS_GRID}, {**MJ_DEFAULT, **RING_START}, "ctrl_steps_per_s")
    res = ring_parts(split, lambda eps: ring_mujoco(eps, fit["settings"], fit["params"]))
    res["fitted"] = fit
    return res


# ----------------------------------------------------------------------------------------------------------
# Case 5: real UR12e + Robotiq 2F-140 gripper opening under the recorded command (Reality Check bolt_to_tray,
# https://huggingface.co/datasets/w3joe/reality-check-dataset), UltiBench v0.2 protocol: train = first 15
# sorted episodes over 1 KB with real motion, test = the rest. NOT a like-for-like physics comparison:
# ultisim's side is a 5-parameter rate-limited actuator model (`run_gripper_replay`), MuJoCo's is the cell's
# 2f140.xml tendon linkage with a fitted part-stop opening (and, tuned, its solver settings too).
# ----------------------------------------------------------------------------------------------------------
GRIP_DIR = DATA / "reality_check_real" / "bolt_to_tray"
GRIP_UL_GRID: dict[str, list] = {"vc": [0.2, 0.3, 0.45, 0.6, 1.0, 1.5, 2.2, 3.0], "vo": [0.3, 0.5, 0.8, 1.4, 2.0, 3.0],
                                 "ps": [0.15, 0.18, 0.20, 0.22, 0.25, 0.28], "pc": [0.0, 0.04, 0.10, 0.2],
                                 "lag": [0, 1, 2, 3, 4]}
GRIP_UL_START = {"vc": 1.0, "vo": 0.8, "ps": 0.22, "pc": 0.1, "lag": 2}
GRIP_MJ_GRID: dict[str, list] = {"stop": [0.05, 0.12, 0.15, 0.18, 0.20, 0.21, 0.22, 0.23, 0.26, 0.30, 0.35]}


@functools.cache
def grip_episode(name: str) -> dict:
    d = json.loads((GRIP_DIR / name).read_text())
    st = d["steps"]
    return {"name": name, "dt": float(d.get("step_s", 0.05)),
            "cmds": np.array([x["gripper_command"] for x in st], dtype=np.float64),
            "meas": np.array([x["proprio"]["gripper"] for x in st], dtype=np.float64)}


def grip_make_split() -> Split:
    names = []
    for f in sorted(f for f in GRIP_DIR.glob("*.json") if f.stat().st_size > 1024):
        e = grip_episode(f.name)
        if np.ptp(e["cmds"]) >= 0.2 and np.ptp(e["meas"]) >= 0.2:
            names.append(f.name)
    return {"train": names[:25], "test": names[25:], "holdout": []}  # UltiBench v0.2 split (main f796890)


def grip_scores(eps: list[dict], preds: list[np.ndarray], wall_s: float) -> dict:
    rm, sims = [], []
    for ep, pr in zip(eps, preds):
        r = float(np.sqrt(np.mean((pr - ep["meas"]) ** 2)))
        ref = float(np.sqrt(np.mean((ep["meas"] - ep["meas"][0]) ** 2)))
        rm.append(r)
        sims.append(100.0 * max(0.0, 1.0 - r / max(ref, 0.15)))
    return {"opening_rmse": float(np.mean(rm)), "similarity_pct": float(np.mean(sims)), "score": float(np.mean(rm)),
            "ctrl_steps_per_s": sum(len(e["cmds"]) for e in eps) / wall_s}


def grip_ultisim(eps: list[dict], options: dict, p: dict) -> dict:
    lines = [f"{ep['meas'][0]:.6f} {ep['dt']:.6f} {p['vc']:.4f} {p['vo']:.4f} {p['ps']:.4f} {p['pc']:.4f} {p['lag']} "
             f"{len(ep['cmds'])} " + " ".join(f"{c:.6f}" for c in ep["cmds"]) for ep in eps]
    t0 = time.perf_counter()
    out = ultisim_bin("gripper_replay", "\n".join(lines) + "\n", options).strip().splitlines()
    wall = time.perf_counter() - t0
    return grip_scores(eps, [np.array([float(x) for x in ln.split()[1:]]) for ln in out], wall)


def grip_mujoco(eps: list[dict], s: dict | None, p: dict) -> dict:
    model = mujoco.MjModel.from_xml_path(str(contestant_pack() / "reality-check-practice" / "engine" / "rc_engine"
                                             / "assets" / "robotiq_2f140" / "2f140.xml"))
    if s is not None:
        apply_mj_settings(model, s)
    data = mujoco.MjData(model)
    preds = []
    t0 = time.perf_counter()
    for ep in eps:
        mujoco.mj_resetData(model, data)
        init = 0.8 * (1.0 - float(ep["meas"][0]))
        data.qpos[0], data.qpos[4] = init, init
        mujoco.mj_forward(model, data)
        sub = max(1, round(ep["dt"] / model.opt.timestep))
        pr = np.empty(len(ep["cmds"]))
        for k, c in enumerate(ep["cmds"]):
            data.ctrl[0] = 255.0 * min(1.0, max(0.0, 1.0 - float(c)))
            for _ in range(sub):
                mujoco.mj_step(model, data)
            pr[k] = max(p["stop"], min(1.0, 1.0 - float(data.ten_length[0]) / 0.8))
        check_mujoco_stable(data, ep["name"], s or {})
        preds.append(pr)
    return grip_scores(eps, preds, time.perf_counter() - t0)


def grip_parts(split: Split, run: Callable[[list[dict]], dict]) -> dict:
    return {part: run([grip_episode(n) for n in split[part]]) for part in ("train", "test")}


def grip_run_ultisim(split: Split, options: dict) -> dict:
    train = [grip_episode(n) for n in split["train"]]
    fit = fit_cd(lambda p: grip_ultisim(train, options, p), GRIP_UL_GRID, GRIP_UL_START, "ctrl_steps_per_s")
    res = grip_parts(split, lambda eps: grip_ultisim(eps, options, fit["params"]))
    res["fitted"] = fit
    return res


def grip_run_mujoco_default(split: Split) -> dict:
    """The cell's 2f140.xml with its own solver settings (it is the cell's model, not a MuJoCo default scene)."""
    train = [grip_episode(n) for n in split["train"]]
    fit = fit_cd(guarded(lambda p: grip_mujoco(train, None, p)), GRIP_MJ_GRID, {"stop": 0.21}, "ctrl_steps_per_s")
    res = grip_parts(split, lambda eps: grip_mujoco(eps, None, fit["params"]))
    res["fitted"] = fit
    return res


def grip_run_mujoco_tuned(split: Split) -> dict:
    train = [grip_episode(n) for n in split["train"]]
    sc = guarded(lambda p: grip_mujoco(train, {k: p[k] for k in MJ_TUNE_SPACE}, p))
    fit = fit_cd(sc, {**MJ_TUNE_SPACE, **GRIP_MJ_GRID}, {**MJ_DEFAULT, "stop": 0.21}, "ctrl_steps_per_s")
    res = grip_parts(split, lambda eps: grip_mujoco(eps, fit["settings"], fit["params"]))
    res["fitted"] = fit
    return res


CASES: list[Case] = [
    Case(
        name="mit_push",
        source="MIT Push rect1 plywood, real ABB pushes (https://mcube.mit.edu/push-dataset/)",
        metric="pos_rmse_mm", unit="mm", score_key="score", speed_key="ctrl_steps_per_s",
        extra=("pos_median_mm", "n_pos_err_over_10mm", "yaw_rmse_deg", "similarity_pct", "median_contact_gap_mm"),
        run_ultisim=push_run_ultisim, run_mujoco_default=push_run_mujoco_default,
        run_mujoco_tuned=push_run_mujoco_tuned, run_ultisim_world=push_run_ultisim_world,
        notes="final object pose error after replaying the recorded pusher path; friction fit on train",
    ),
    Case(
        name="leaning_bolt",
        source="analytic: Coulomb static equilibrium of the cell's M24x70 PLA bolt (mu 1.2) leaning on the fixture",
        metric="drift_deg", unit="deg over 60 s", speed_key="sim_s_per_wall_s",
        extra=("tip_slide_mm", "rest_gap_table_mm", "rest_gap_wall_mm", "min_gap_mm"),
        run_ultisim=bolt_run_ultisim, run_mujoco_default=bolt_run_mujoco_default,
        run_mujoco_tuned=bolt_run_mujoco_tuned, run_ultisim_world=bolt_run_ultisim_world, kind="analytic",
        notes="split = lean angles past tip-over; same hex-head + shank geometry in both simulators",
    ),
    Case(
        name="peg_hex_real",
        source="real arm, hex peg into hex socket, 0.88 mm clearance (https://zenodo.org/records/22802802)",
        metric="pos_err_mm", unit="mm after 10 records (~1 s)", score_key="score", speed_key="window_steps_per_s",
        extra=("rot_err_deg", "force_rmse_N", "force_rmse_contact_N", "max_start_shift_mm"),
        run_ultisim=peg_run_ultisim, run_mujoco_default=peg_run_mujoco_default,
        run_mujoco_tuned=peg_run_mujoco_tuned,
        notes="open-loop windows from recorded states under the recorded commanded wrench; also force vs F/T",
    ),
    Case(
        name="copper_rings",
        source="real Franka + ATI Nano25 copper ring insertion (https://zenodo.org/records/6364950)",
        metric="pos_rmse_mm", unit="mm", speed_key="ctrl_steps_per_s",
        extra=("fz_rmse_N", "similarity_pct", "min_gap_mm"),
        run_ultisim=ring_run_ultisim, run_mujoco_default=ring_run_mujoco_default,
        run_mujoco_tuned=ring_run_mujoco_tuned,
        notes="point ring under fitted impedance in a fitted chamfered hole; test = hard offsets of slots 2-4",
    ),
    Case(
        name="ur12e_gripper",
        source="real UR12e + Robotiq 2F-140, Reality Check bolt_to_tray (https://huggingface.co/datasets/w3joe/reality-check-dataset)",
        metric="opening_rmse", unit="normalised opening", extra=("similarity_pct",),
        run_ultisim=grip_run_ultisim, run_mujoco_default=grip_run_mujoco_default,
        run_mujoco_tuned=grip_run_mujoco_tuned,
        notes="ultisim side is a fitted 5-parameter actuator model, not a contact simulation; no holdout",
    ),
]
SPLIT_MAKERS: dict[str, Callable[[], Split]] = {"mit_push": push_make_split, "leaning_bolt": bolt_make_split,
                                                 "peg_hex_real": peg_make_split, "copper_rings": ring_make_split,
                                                 "ur12e_gripper": grip_make_split}
