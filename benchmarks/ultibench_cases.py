"""UltiBench cases: one entry per regime, each with a real data source (or an honest "analytic" label), a fixed
split (benchmarks/ultibench_splits.json), a metric (lower is better) and fit / eval runners for ultisim, MuJoCo
default and MuJoCo tuned. Isaac Sim runners live in benchmarks/isaac_worker.py (Kit must own its process) and use
the same pack, metrics and fitting rules.

Every simulator reads the SAME inputs: benchmarks/ultibench.py --make-pack writes every split item (and the
per-case metadata: peg models and scenes, the bolt part) into one gzipped JSON pack.

Fairness rules:
  - all fitting is on split["train"] only, then frozen for "test" and "holdout";
  - physical parameters (friction, impedance, hole size, Young's modulus...) use the SAME search for every
    simulator: a log grid refined twice, with a flag when the optimum lands on the grid's edge;
  - "MuJoCo default": MuJoCo's own default solver settings (MJ_DEFAULT), physical parameters fitted;
  - "MuJoCo tuned": solver settings (MJ_TUNE_SPACE: timestep, integrator, cone, impratio, noslip, solref,
    solimp, condim) tuned by coordinate descent jointly with the physical parameters, train only;
  - contact cases report penetration (min gap < 0) and standoff (min / median / rest gap > 0) for every simulator;
  - contacts between two MuJoCo geoms are explicit <pair>s with the fitted friction, never MuJoCo's
    max-of-two-geoms combination (bug fix (a), push), and holes have the same chamfered bore on both sides
    (bug fix (b), 48 convex sector meshes in MuJoCo).

Case runner signatures (items are pack entries with numpy arrays; meta is the case's pack metadata):
  fit_ultisim(train, meta, options) -> fitted          eval_ultisim(items, meta, options, fitted) -> metrics
  fit_mujoco(train, meta, tuned) -> fitted             eval_mujoco(items, meta, fitted) -> metrics
metrics hold the case metric, its "score" (train objective), the speed key and "trial_ms" (per-trial wall time).
A tuned MuJoCo fit logs every setting it tried under fitted["tried"] as {"fitted", "train_score", speed_key}.

ultisim options (the plug-in point for variants) are documented in benchmarks/ultibench.py.
"""
from __future__ import annotations

import base64
import functools
import io
import itertools
import json
import math
import os
import pickle
import posixpath
import re
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter as now
from typing import Callable

import mujoco as mj
import numpy as np
from pydantic import BaseModel, Field


class StdoutRow(BaseModel):
    wall_ms: float = Field(ge=0.0)
    min_gap_m: float = 0.0
    head: list[float] = []
    tail: list[float] = []


def parse_row(s: str, lo: int, wall_i: int = 0, gap_i: int | None = None, head: slice = slice(0, 0),
              tail: slice = slice(0, 0), exact: bool = False, mod: int = 0) -> StdoutRow:
    v = [float(x) for x in s.split()]
    t = v[tail]
    if len(v) < lo or (exact and len(v) != lo) or (mod and len(t) % mod):
        raise ValueError(len(v))
    return StdoutRow(wall_ms=v[wall_i], min_gap_m=0.0 if gap_i is None else v[gap_i], head=v[head], tail=t)


def run_rows(mode: str, lines: list[str], opts: dict) -> list[str]:
    out = ultisim_bin(mode, "\n".join(lines) + "\n", opts).strip().splitlines()
    assert len(out) == len(lines), (mode, len(out), len(lines))
    return out


def mj_opt(s: dict) -> str:
    return (f'<option timestep="{s["timestep"]}" integrator="{s["integrator"]}" cone="{s["cone"]}" '
            f'impratio="{s["impratio"]}" noslip_iterations="{s["noslip_iterations"]}"/>')


def mj_sr_si(s: dict) -> tuple[str, str]:
    return " ".join(map(str, s["solref"])), " ".join(map(str, s["solimp"]))

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BIN = Path(os.environ.get("ULTISIM_BENCH", ROOT / "target" / "release" / "ultisim_bench"))

Items = list[dict]
Meta = dict
Fitted = dict
Metrics = dict[str, object]


@dataclass
class Case:
    name: str
    source: str
    metric: str
    unit: str
    speed_key: str
    fit_ultisim: Callable[[Items, Meta, dict], Fitted]
    eval_ultisim: Callable[[Items, Meta, dict, Fitted], Metrics]
    fit_mujoco: Callable[[Items, Meta, bool], Fitted]
    eval_mujoco: Callable[[Items, Meta, Fitted], Metrics]
    pack: Callable[[dict[str, list]], dict]  # split -> {"items": {part: [...]}, "meta": {...}}
    extra: tuple[str, ...] = ()
    kind: str = "real"  # "real" (measured truth) or "analytic" (exact physics answer, not a measurement)
    notes: str = ""
    world: bool = False  # the ultisim side has a World scene (solver=world)
    gap_keys: tuple[str, ...] = field(default=())  # penetration / standoff metrics


# ----------------------------------------------------------------------------------------------------------
# ultisim binary: `ultisim_bench <scene> key=value...`
# ----------------------------------------------------------------------------------------------------------
# A case's scene is its mode name. The ring (insertion_replay), peg (peg_rollout) and leaning bolt (leaning_body)
# scenes run the coupled World and take its SolverOptions keys. mit_push has two scenes: `mit_push` (its own planar
# solver, the default, option profile=...) and `push` (the World, asked with {"solver": "world"});
# parse_push_line gives their two column layouts. The scenes in NO_WORLD_SCENE have their own solver only.
NO_WORLD_SCENE = {"gripper_replay", "biaxial_elastomer"}


def ultisim_command(mode: str, options: dict) -> list[str]:
    opts = dict(options)
    solver = opts.pop("solver", "legacy")
    if solver not in ("legacy", "world"):
        raise ValueError(f"solver must be 'legacy' or 'world', got {solver!r}")
    if solver == "world" and mode in NO_WORLD_SCENE:
        raise ValueError(f"mode {mode} has no World scene")
    scene = "push" if (mode, solver) == ("mit_push", "world") else mode
    return [str(BIN), scene] + [f"{k}={v}" for k, v in sorted(opts.items())]


def ultisim_bin(mode: str, payload: str, options: dict) -> str:
    cmd = ultisim_command(mode, options)
    p = subprocess.run(cmd, input=payload, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:3])} failed ({p.returncode}): {p.stderr.strip()[-2000:]}")
    return p.stdout


# ----------------------------------------------------------------------------------------------------------
# Shared fitting
# ----------------------------------------------------------------------------------------------------------
MU_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.40, 0.60, 0.90, 1.35, 2.0, 3.0]
MJ_DEFAULT: dict[str, object] = {
    "timestep": 0.002, "integrator": "Euler", "cone": "pyramidal", "impratio": 1.0, "noslip_iterations": 0,
    "solref": (0.02, 1.0), "solimp": (0.9, 0.95, 0.001), "condim": 3,
}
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


def fit_log_grid(score: Callable[[dict], float], names: list[str], grid: list[float], pmap: Callable = map) -> dict:
    """Minimise score over the grid in every dimension, then refine twice with a 5-point local grid per dimension
    in log space. Reports whether the optimum sits on the coarse grid's edge. `pmap` evaluates one stage's
    candidates (a parallel map gives the same result: every stage is a plain minimum)."""
    scored = lambda cands: list(zip(pmap(lambda m: score(dict(zip(names, m))), cands), cands))
    best = min(scored(list(itertools.product(grid, repeat=len(names)))))
    step = math.log(grid[1] / grid[0])
    for _ in range(2):
        step *= 0.5
        cands = [tuple(best[1][d] * math.exp(o[d] * step) for d in range(len(names)))
                 for o in itertools.product((-2, -1, 0, 1, 2), repeat=len(names)) if any(o)]
        best = min([best] + scored(cands))
    return {"params": dict(zip(names, best[1])), "train_score": best[0],
            "on_grid_edge": {n: not (grid[0] < v < grid[-1]) for n, v in zip(names, best[1])}}


def fit_cd(score: Callable[[dict], dict], grid: dict[str, list], start: dict, speed_key: str,
           settings_keys: tuple[str, ...] = (), rounds: int = 2, pmap: Callable = map) -> dict:
    """Coordinate descent over named grids (physical parameters, plus solver settings for a tuned fit), train
    only. Every point tried is logged with its train score and speed (the matched-accuracy speed log). `pmap`
    evaluates one coordinate's values (they differ only in that coordinate, so a parallel map gives the same
    descent)."""
    cur = dict(start)
    tried: list[dict] = []

    def split(p: dict) -> dict:
        return {"params": {k: v for k, v in p.items() if k not in settings_keys},
                "settings": {k: v for k, v in p.items() if k in settings_keys} or None}

    def run_all(points: list[dict]) -> list[float]:
        results = list(pmap(score, points))
        tried.extend({"fitted": split(p), "train_score": r["score"], speed_key: r.get(speed_key)}
                     for p, r in zip(points, results))
        return [r["score"] for r in results]

    best = run_all([cur])[0]
    for _ in range(rounds):
        for key, values in grid.items():
            cands = [v for v in values if v != cur[key]]
            for v, sc in zip(cands, run_all([{**cur, key: v} for v in cands])):
                if sc < best:
                    best, cur = sc, {**cur, key: v}
    edge = {k: cur[k] in (vals[0], vals[-1]) for k, vals in grid.items()
            if k not in settings_keys and isinstance(vals[0], (int, float))}
    return {**split(cur), "train_score": best, "on_grid_edge": edge, "tried": tried}


def guarded(score: Callable[..., dict]) -> Callable[..., dict]:
    """A setting that makes MuJoCo diverge scores +inf, so the tuner rejects it (logged, not hidden)."""
    def inner(*a: object) -> dict:
        try:
            return score(*a)
        except FloatingPointError:
            return {"score": float("inf")}
    return inner


def tune_mujoco(score: Callable[[dict, dict], dict], speed_key: str, params0: dict, refit: Callable[[dict], dict] | None,
                rounds: int = 2, space: dict[str, list] | None = None, default: dict | None = None,
                pmap: Callable = map) -> dict:
    """Coordinate descent over MJ_TUNE_SPACE from MJ_DEFAULT with the physical parameters params0, train only;
    with `refit` the physical parameters are refit after every round (kept only if they improve). `space` and
    `default` give another simulator's solver settings the same descent (Isaac); `pmap` evaluates one
    coordinate's values (they differ only in that coordinate, so a parallel map gives the same descent)."""
    space = MJ_TUNE_SPACE if space is None else space
    s = dict(MJ_DEFAULT if default is None else default)
    params = dict(params0)
    tried: list[dict] = []

    def run_all(points: list[dict]) -> list[float]:
        results = list(pmap(lambda settings: score(settings, params), points))
        tried.extend({"fitted": {"settings": p, "params": dict(params)}, "train_score": r["score"],
                      speed_key: r.get(speed_key)} for p, r in zip(points, results))
        return [r["score"] for r in results]

    best = run_all([s])[0]
    edge: dict = {}
    for _ in range(rounds):
        for key, values in space.items():
            cands = [v for v in values if v != s[key]]
            for v, sc in zip(cands, run_all([{**s, key: v} for v in cands])):
                if sc < best:
                    best, s = sc, {**s, key: v}
        if refit is not None:
            r = refit(s)
            if r["train_score"] < best:
                params, best = r["params"], r["train_score"]
            edge = r["on_grid_edge"]
    return {"settings": s, "params": params, "train_score": best, "on_grid_edge": edge, "tried": tried}


def check_mujoco_stable(data: mj.MjData, what: str, s: dict | None) -> None:
    bad = data.warning[mj.mjtWarning.mjWARN_BADQACC].number + data.warning[mj.mjtWarning.mjWARN_BADQPOS].number
    if bad or not np.all(np.isfinite(data.qpos)):
        raise FloatingPointError(f"MuJoCo diverged on {what} with {s}")


MJ_INTEGRATORS = {"Euler": mj.mjtIntegrator.mjINT_EULER, "implicitfast": mj.mjtIntegrator.mjINT_IMPLICITFAST,
                  "implicit": mj.mjtIntegrator.mjINT_IMPLICIT, "RK4": mj.mjtIntegrator.mjINT_RK4}
MJ_CONES = {"pyramidal": mj.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mj.mjtCone.mjCONE_ELLIPTIC}


def apply_mj_settings(model: mj.MjModel, s: dict) -> None:
    """Solver settings on a compiled model: options, and solref / solimp / condim on every geom."""
    model.opt.timestep = s["timestep"]
    model.opt.integrator = MJ_INTEGRATORS[s["integrator"]]
    model.opt.cone = MJ_CONES[s["cone"]]
    model.opt.impratio = s["impratio"]
    model.opt.noslip_iterations = s["noslip_iterations"]
    model.geom_solref[:] = s["solref"]
    model.geom_solimp[:, :3] = s["solimp"]
    model.geom_condim[:] = s["condim"]


def contestant_pack() -> Path:
    """The Reality Check contestant pack sits beside the ultisim checkout (any worktree depth)."""
    for p in ROOT.parents:
        if (p / "reality-check-contestant-pack").is_dir():
            return p / "reality-check-contestant-pack"
    raise FileNotFoundError(f"reality-check-contestant-pack not found above {ROOT}")


def gripper_xml_path() -> Path:
    """The cell's 2f140.xml; ULTIBENCH_GRIPPER_XML points at an uploaded copy (Modal)."""
    if "ULTIBENCH_GRIPPER_XML" in os.environ:
        return Path(os.environ["ULTIBENCH_GRIPPER_XML"])
    return contestant_pack() / "reality-check-practice" / "engine" / "rc_engine" / "assets" / "robotiq_2f140" / "2f140.xml"


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


# ----------------------------------------------------------------------------------------------------------
# Case: MIT Push rect1 on plywood (real, https://mcube.mit.edu/push-dataset/)
# ----------------------------------------------------------------------------------------------------------
PUSH_ZIP = DATA / "mit_push_rect1_json.zip"
PUSH_HALF = 0.045
PUSH_HALF_Z = 0.0065
PUSH_MASS = 0.837
PUSH_RADIUS = 0.00475


def push_pack(split: dict[str, list]) -> dict:
    items: dict[str, list] = {}
    with zipfile.ZipFile(PUSH_ZIP) as z:
        for part, names in split.items():
            items[part] = []
            for name in names:
                d = json.loads(z.read(f"rect1_json/{name}"))
                tip = np.asarray(d["tip_pose"], dtype=np.float64)
                obj = np.asarray(d["object_pose"], dtype=np.float64)
                items[part].append({"id": name, "dt": float((tip[-1, 0] - tip[0, 0]) / (len(tip) - 1)),
                                    "obj_init": obj[0, 1:4], "obj_final": obj[-1, 1:4], "tip_xy": tip[:, 1:3]})
    return {"items": items, "meta": {}}


def push_errors(trials: Items, finals: list[tuple[float, float, float]]) -> dict:
    pos = [math.hypot(f[0] - t["obj_final"][0], f[1] - t["obj_final"][1]) * 1e3 for t, f in zip(trials, finals)]
    yaw = [abs(math.degrees(wrap_angle(f[2] - t["obj_final"][2]))) for t, f in zip(trials, finals)]
    sims = []
    for t, f in zip(trials, finals):
        # UltiBench SE(2) similarity: 1 - pose error / real displacement (edge-weighted yaw), floor 5 mm
        i, g = t["obj_init"], t["obj_final"]
        d_real = math.hypot(math.hypot(g[0] - i[0], g[1] - i[1]), PUSH_HALF * abs(wrap_angle(g[2] - i[2])))
        err = math.hypot(math.hypot(f[0] - g[0], f[1] - g[1]), PUSH_HALF * abs(wrap_angle(f[2] - g[2])))
        sims.append(100.0 * max(0.0, 1.0 - err / max(d_real, 0.005)))
    pos_rmse = float(np.sqrt(np.mean(np.square(pos))))
    yaw_rmse = float(np.sqrt(np.mean(np.square(yaw))))
    return {"pos_rmse_mm": pos_rmse, "yaw_rmse_deg": yaw_rmse, "score": pos_rmse + 0.5 * yaw_rmse,
            "similarity_pct": sum(sims) / len(sims), "pos_median_mm": float(np.median(pos)),
            "n_pos_err_over_10mm": sum(p > 10.0 for p in pos), "trial_err": pos}


def push_xml(s: dict, p: dict) -> str:
    sr, si = mj_sr_si(s)
    mt, mp = p["mu_table"], p["mu_pusher"]
    return (f'<mujoco model="mit_push">{mj_opt(s)}<worldbody>'
            f'<geom name="table" type="plane" size="2 2 0.1" contype="0" conaffinity="0"/>'
            f'<body name="rect1" pos="0 0 {PUSH_HALF_Z}"><freejoint/>'
            f'<inertial pos="0 0 0" mass="{PUSH_MASS}" diaginertia="0.000576 0.000576 0.001130"/>'
            f'<geom name="rect" type="box" size="{PUSH_HALF} {PUSH_HALF} {PUSH_HALF_Z}" contype="0" conaffinity="0"/></body>'
            f'<body name="pusher" mocap="true" pos="0 0.3 0.01">'
            f'<geom name="pusher" type="cylinder" size="{PUSH_RADIUS} 0.015" contype="0" conaffinity="0"/></body></worldbody>'
            f'<contact><pair geom1="table" geom2="rect" condim="{s["condim"]}" friction="{mt} {mt} 0.005 0.0001 0.0001" solref="{sr}" solimp="{si}"/>'
            f'<pair geom1="pusher" geom2="rect" condim="{s["condim"]}" friction="{mp} {mp} 0.001 0.0001 0.0001" solref="{sr}" solimp="{si}"/></contact></mujoco>')


def gap_stats(gaps: list[float]) -> dict:
    """Gap while in contact: min (negative = penetration) and median (resting standoff), mm."""
    if not gaps:
        return {"min_gap_mm": float("nan"), "median_contact_gap_mm": float("nan")}
    return {"min_gap_mm": min(gaps) * 1e3, "median_contact_gap_mm": float(np.median(gaps)) * 1e3}


def push_eval_mujoco(trials: Items, meta: Meta, f: Fitted) -> Metrics:
    s = f["settings"]
    model = mj.MjModel.from_xml_string(push_xml(s, f["params"]))
    data = mj.MjData(model)
    mocap = model.body("pusher").mocapid[0]
    pg, rg = model.geom("pusher").id, model.geom("rect").id
    finals, gaps, trial_ms = [], [], []
    steps = 0
    for tr in trials:
        t0 = now()
        mj.mj_resetData(model, data)
        ox, oy, oth = tr["obj_init"]
        data.qpos[:7] = [ox, oy, PUSH_HALF_Z, math.cos(oth / 2), 0.0, 0.0, math.sin(oth / 2)]
        data.mocap_pos[mocap] = [tr["tip_xy"][0, 0], tr["tip_xy"][0, 1], 0.01]
        mj.mj_forward(model, data)
        sub = max(1, round(tr["dt"] / model.opt.timestep))
        for k in range(1, len(tr["tip_xy"])):
            p0, p1 = tr["tip_xy"][k - 1], tr["tip_xy"][k]
            for j in range(1, sub + 1):
                data.mocap_pos[mocap, :2] = p0 + (j / sub) * (p1 - p0)
                mj.mj_step(model, data)
            for ci in range(data.ncon):
                c = data.contact[ci]
                if {c.geom1, c.geom2} == {pg, rg}:
                    gaps.append(float(c.dist))
            steps += 1
        trial_ms.append((now() - t0) * 1e3)
        finals.append((float(data.qpos[0]), float(data.qpos[1]), 2.0 * math.atan2(data.qpos[6], data.qpos[3])))
        check_mujoco_stable(data, tr["id"], s)
    out = push_errors(trials, finals)
    out.update(gap_stats(gaps))
    out["ctrl_steps_per_s"] = steps / (sum(trial_ms) * 1e-3)
    out["trial_ms"] = trial_ms
    return out


def parse_push_line(line: str, solver: str) -> tuple[float, float, float, float, float, float]:
    w = solver == "world"
    r = parse_row(line, 9 if w else 7, wall_i=5 if w else 6, gap_i=3, head=slice(0, 3), tail=slice(8 if w else 4, 9 if w else 5), exact=True)
    return r.head[0], r.head[1], r.head[2], r.min_gap_m, r.tail[0], r.wall_ms


def push_eval_ultisim(trials: Items, meta: Meta, options: dict, f: Fitted) -> Metrics:
    p = f["params"]
    lines = [f"{tr['obj_init'][0]:.8f} {tr['obj_init'][1]:.8f} {tr['obj_init'][2]:.8f} {tr['dt']:.8f} "
             f"{p['mu_table']:.6f} {p['mu_pusher']:.6f} {len(tr['tip_xy'])} "
             + " ".join(f"{q[0]:.8f} {q[1]:.8f}" for q in tr["tip_xy"]) for tr in trials]
    rows = [parse_push_line(ln, options.get("solver", "legacy")) for ln in run_rows("mit_push", lines, options)]
    out = push_errors(trials, [r[:3] for r in rows])
    medians = [r[4] for r in rows if math.isfinite(r[4])]
    out["min_gap_mm"] = min(r[3] for r in rows) * 1e3
    out["median_contact_gap_mm"] = float(np.median(medians)) * 1e3 if medians else float("nan")
    out["trial_ms"] = [r[5] for r in rows]
    out["ctrl_steps_per_s"] = sum(len(t["tip_xy"]) - 1 for t in trials) / (sum(out["trial_ms"]) * 1e-3)
    return out


def push_fit_ultisim(train: Items, meta: Meta, options: dict) -> Fitted:
    with ThreadPoolExecutor(len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()) as pool:
        fit = fit_log_grid(lambda p: push_eval_ultisim(train, meta, options, {"params": p})["score"],
                           ["mu_table", "mu_pusher"], MU_GRID, pool.map)  # one simulator process per grid point
    return {**fit, "settings": None}


def push_fit_mujoco(train: Items, meta: Meta, tuned: bool) -> Fitted:
    score = guarded(lambda s, p: push_eval_mujoco(train, meta, {"settings": s, "params": p}))
    refit = lambda s: fit_log_grid(lambda p: score(s, p)["score"], ["mu_table", "mu_pusher"], MU_GRID)
    fit0 = refit(MJ_DEFAULT)
    if not tuned:
        return {**fit0, "settings": MJ_DEFAULT}
    return tune_mujoco(score, "ctrl_steps_per_s", fit0["params"], refit)


# ----------------------------------------------------------------------------------------------------------
# Case: leaning M24x70 bolt, 60 s idle (ANALYTIC truth: Coulomb static equilibrium, zero drift). Both
# simulators use the cell's own M24x70 collider (rc_engine manifest.json) and pose (rc_engine lean_pose).
# ----------------------------------------------------------------------------------------------------------
BOLT_DENSITY = 680.0
BOLT_MU = 1.2
BOLT_GAP = 0.0005
BOLT_SETTLE_S = 0.25
BOLT_IDLE_S = 60.0


def bolt_pack(split: dict[str, list]) -> dict:
    fasteners = contestant_pack() / "reality-check-practice" / "engine" / "rc_engine" / "assets" / "fasteners"
    manifest = json.loads((fasteners / "manifest.json").read_text())
    p = next(x for x in manifest["parts"] if x["file"] == "bolt_m24x70.obj")
    part = {"af": p["across_flats"], "length": p["length"], "head_h": p["head_height"], "d": p["diameter"],
            "head": next(c for c in p["colliders"] if c["name"] == "head"),
            "shank": next(c for c in p["colliders"] if c["name"] == "shank"), "com": p["com"],
            "mass": p["volume_m3"] * BOLT_DENSITY, "inertia": (np.asarray(p["inertia_per_density"]) * BOLT_DENSITY)}
    return {"items": {part_: [{"id": f"+{a:g}deg", "lean_deg": a} for a in angles] for part_, angles in split.items()},
            "meta": {"bolt": part}}


def bolt_pose(b: dict, lean_over_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """rc_engine tabletop.lean_pose for a wall x = 0 (free side +x) and table z = 0: (origin, rotation)."""
    tip_over = math.atan2(0.5 * b["af"], 0.5 * (b["length"] + b["head_h"]) - float(b["com"][0]))
    theta = tip_over + math.radians(lean_over_deg)
    n = np.array([-1.0, 0.0, 0.0])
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
    """Surface points of the same two colliders: hex corners + edge midpoints on both head faces, shank rings."""
    hv = bolt_hex_verts(b)
    pts = list(hv)
    for f in range(2):
        for k in range(6):
            pts.append(0.5 * (hv[6 * f + k] + hv[6 * f + (k + 1) % 6]))
    sh = b["shank"]
    for xs in np.linspace(sh["pos"][0] - sh["half_height"], sh["pos"][0] + sh["half_height"], 4):
        for k in range(n_ring):
            a = 2 * math.pi * k / n_ring
            pts.append([xs, sh["radius"] * math.cos(a), sh["radius"] * math.sin(a)])
    return np.asarray(pts)


def bolt_tilt_deg(rot: np.ndarray) -> float:
    return math.degrees(math.acos(float(np.clip(-rot[2, 0], -1.0, 1.0))))


def bolt_xml(s: dict, b: dict, origin: np.ndarray, rot: np.ndarray) -> str:
    sr, si = mj_sr_si(s)
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, rot.ravel())
    hv = " ".join(f"{v:.9f}" for v in bolt_hex_verts(b).ravel())
    sh, I = b["shank"], b["inertia"]
    fr = f"{BOLT_MU} {BOLT_MU} 0.04 0.001 0.001"
    pairs = "".join(f'<pair geom1="{g1}" geom2="{g2}" condim="{s["condim"]}" friction="{fr}" solref="{sr}" solimp="{si}"/>'
                    for g1 in ("table", "wall") for g2 in ("head", "shank"))
    return (f'<mujoco model="leaning_bolt">{mj_opt(s)}<asset><mesh name="hexhead" vertex="{hv}"/></asset><worldbody>'
            f'<geom name="table" type="plane" size="1 1 0.1" contype="0" conaffinity="0"/>'
            f'<geom name="wall" type="box" pos="-0.05 0 0.1" size="0.05 0.2 0.1" contype="0" conaffinity="0"/>'
            f'<body name="bolt" pos="{" ".join(map(str, origin))}" quat="{" ".join(map(str, quat))}"><freejoint/>'
            f'<inertial pos="{" ".join(map(str, b["com"]))}" mass="{b["mass"]}" fullinertia="{I[0]} {I[1]} {I[2]} {I[3]} {I[4]} {I[5]}"/>'
            f'<geom name="head" type="mesh" mesh="hexhead" contype="0" conaffinity="0"/>'
            f'<geom name="shank" type="cylinder" size="{sh["radius"]} {sh["half_height"]}" pos="{sh["pos"][0]} 0 0" '
            f'quat="0.7071067811865476 0 0.7071067811865476 0" contype="0" conaffinity="0"/></body></worldbody>'
            f'<contact>{pairs}</contact></mujoco>')


def bolt_mujoco_one(s: dict, b: dict, lean_over_deg: float) -> dict:
    origin, rot = bolt_pose(b, lean_over_deg)
    model = mj.MjModel.from_xml_string(bolt_xml(s, b, origin, rot))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    table, wall = model.geom("table").id, model.geom("wall").id
    t0 = now()
    for _ in range(round(BOLT_SETTLE_S / model.opt.timestep)):
        mj.mj_step(model, data)
    tip = np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0, 0])
    tilt0 = bolt_tilt_deg(data.xmat[1].reshape(3, 3))
    tip0 = data.xpos[1] + data.xmat[1].reshape(3, 3) @ tip
    min_d = float("inf")
    for _ in range(round(BOLT_IDLE_S / model.opt.timestep)):
        mj.mj_step(model, data)
        for ci in range(data.ncon):
            min_d = min(min_d, float(data.contact[ci].dist))
    wall_ms = (now() - t0) * 1e3
    check_mujoco_stable(data, f"bolt lean {lean_over_deg}", s)
    rot1 = data.xmat[1].reshape(3, 3)
    rest: dict[int, list[float]] = {table: [], wall: []}
    for ci in range(data.ncon):
        c = data.contact[ci]
        for g in (table, wall):
            if g in (c.geom1, c.geom2):
                rest[g].append(float(c.dist))
    return {"drift_deg": abs(bolt_tilt_deg(rot1) - tilt0),
            "tip_slide_mm": float(np.linalg.norm(data.xpos[1] + rot1 @ tip - tip0)) * 1e3,
            "min_gap_mm": min_d * 1e3,
            "rest_gap_table_mm": min(rest[table]) * 1e3 if rest[table] else float("nan"),
            "rest_gap_wall_mm": min(rest[wall]) * 1e3 if rest[wall] else float("nan"), "wall_ms": wall_ms}


def bolt_ultisim_one(options: dict, b: dict, lean_over_deg: float) -> dict:
    origin, rot = bolt_pose(b, lean_over_deg)
    com_w = origin + rot @ b["com"]
    pts = bolt_samples(b) - b["com"]
    I = b["inertia"]
    j = 0.5 * np.array([I[1] + I[2] - I[0], I[0] + I[2] - I[1], I[0] + I[1] - I[2]])
    dt = 0.05
    vals = [*com_w, *rot.ravel(), b["mass"], *j, BOLT_MU, BOLT_MU, dt, BOLT_IDLE_S,
            round(BOLT_SETTLE_S / dt), len(pts), *pts.ravel()]
    r = parse_row(ultisim_bin("leaning_body", " ".join(f"{v:.12g}" for v in vals) + "\n", options), 26, gap_i=1, head=slice(2, 14), tail=slice(14, 26))
    out = [r.wall_ms, r.min_gap_m, *r.head, *r.tail]

    def decode(q: list[float]) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(q[:3]), np.column_stack([q[3:6], q[6:9], q[9:12]])

    p0, a0 = decode(out[2:14])
    p1, a1 = decode(out[14:26])
    tip_local = np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0, 0]) - b["com"]
    world = p1 + (a1 @ pts.T).T
    tilt = lambda a: bolt_tilt_deg(a / np.linalg.norm(a, axis=0))
    return {"drift_deg": abs(tilt(a1) - tilt(a0)),
            "tip_slide_mm": float(np.linalg.norm((p1 + a1 @ tip_local) - (p0 + a0 @ tip_local))) * 1e3,
            "min_gap_mm": out[1] * 1e3, "rest_gap_table_mm": float(world[:, 2].min()) * 1e3,
            "rest_gap_wall_mm": float(world[:, 0].min()) * 1e3, "wall_ms": out[0]}


def bolt_aggregate(rows: list[dict]) -> Metrics:
    out: dict = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "wall_ms"}
    out["min_gap_mm"] = min(r["min_gap_mm"] for r in rows)
    out["max_drift_deg"] = max(r["drift_deg"] for r in rows)
    out["score"] = out["drift_deg"]
    out["trial_ms"] = [r["wall_ms"] for r in rows]
    out["trial_err"] = [r["drift_deg"] for r in rows]
    out["sim_s_per_wall_s"] = BOLT_IDLE_S * len(rows) / (sum(out["trial_ms"]) * 1e-3)
    return out


def bolt_eval_ultisim(items: Items, meta: Meta, options: dict, f: Fitted) -> Metrics:
    return bolt_aggregate([bolt_ultisim_one(options, meta["bolt"], it["lean_deg"]) for it in items])


def bolt_eval_mujoco(items: Items, meta: Meta, f: Fitted) -> Metrics:
    return bolt_aggregate([bolt_mujoco_one(f["settings"], meta["bolt"], it["lean_deg"]) for it in items])


def bolt_fit_ultisim(train: Items, meta: Meta, options: dict) -> Fitted:
    return {"params": {}, "settings": None, "note": "friction is the cell's (1.2), nothing fitted"}


def bolt_fit_mujoco(train: Items, meta: Meta, tuned: bool) -> Fitted:
    if not tuned:
        return {"params": {}, "settings": MJ_DEFAULT}
    score = guarded(lambda s, p: bolt_eval_mujoco(train, meta, {"settings": s, "params": p}))
    return tune_mujoco(score, "sim_s_per_wall_s", {}, None)


# ----------------------------------------------------------------------------------------------------------
# Case: real hexagon peg into a hex socket (Zenodo 22802802, arXiv 2509.12151), 0.88 mm radial clearance. Every
# simulator replays open-loop windows of PEG_H records from the recorded state under the recorded commanded wrench;
# scored on the pose after PEG_H records and on contact force vs the measured F/T. Shared free-space dynamics
# (not fitted per simulator): a damper F_cmd = c v fitted by least squares on the contact-free calibration split.
# ----------------------------------------------------------------------------------------------------------
PEG_ZIP = DATA / "real_peg_hex_insertion.zip"
PEG_PACK = "real_world_datasets_pack"
PEG_H = 10
PEG_CALIB = "cylinder_peg/sysid_no_con_10k"
PEG_FT_OFFSET = 1  # record t -> t+1 is driven by ft_seq[t + 1] (best correlation on the calibration split)


class _ArrayUnpickler(pickle.Unpickler):
    """The peg pack stores episodes as pickled dicts of numpy arrays; only those classes may be rebuilt."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
               ("numpy._core.multiarray", "scalar"), ("builtins", "dict")}

    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to unpickle {module}.{name}")
        return super().find_class(module, name)


def peg_raw_episodes(split: str) -> list[dict]:
    with zipfile.ZipFile(PEG_ZIP) as z:
        with zipfile.ZipFile(io.BytesIO(z.read(f"{PEG_PACK}/{split}/episode.npz"))) as npz:
            raw = npz.read("episodes.npy")
    buf = io.BytesIO(raw)
    version = np.lib.format.read_magic(buf)
    (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(buf)
    return [dict(e) for e in _ArrayUnpickler(buf).load()]


def peg_raw_model(split: str) -> dict:
    with zipfile.ZipFile(PEG_ZIP) as z:
        rel = json.loads(z.read(f"{PEG_PACK}/manifest.json"))[split]["abstract"]
        xml = z.read(f"{PEG_PACK}/{rel}").decode()
        base = posixpath.dirname(f"{PEG_PACK}/{rel}")
        assets = {ref: base64.b64encode(z.read(posixpath.normpath(posixpath.join(base, ref)))).decode()
                  for ref in set(re.findall(r'file\s*=\s*"([^"]*)"', xml))}
    return {"xml": xml, "assets": assets}


def peg_damping_fit(eps: list[dict]) -> dict:
    """Least-squares damper F_cmd = c v per axis on the contact-free calibration split, and the record interval
    implied by the data (q[t+1] - q[t] = qvel * record_dt; the pack's `timestep` column says 0.01 s but the
    positions imply ~0.098 s)."""
    dq = np.concatenate([e["qpos"][1:, :3] - e["qpos"][:-1, :3] for e in eps]).ravel()
    vq = np.concatenate([e["qvel"][1:, :3] for e in eps]).ravel()
    v = np.concatenate([e["qvel"] for e in eps])
    f = np.concatenate([e["ft_seq"][:, 1] for e in eps])
    per_axis = [float(np.linalg.lstsq(np.stack([v[:, a], np.ones(len(v))], 1), f[:, a], rcond=None)[0][0])
                for a in range(6)]
    return {"c_lin": float(np.mean(per_axis[:3])), "c_ang": float(np.mean(per_axis[3:])), "per_axis": per_axis,
            "record_dt": float(dq @ vq / (vq @ vq)), "source": PEG_CALIB}


def peg_xml(model: dict, damp: dict, s: dict, mu: float) -> tuple[str, dict[str, bytes]]:
    xml = re.sub(r"<option[^>]*/>", f'<option timestep="{s["timestep"]}" integrator="{s["integrator"]}" '
                 f'cone="{s["cone"]}" impratio="{s["impratio"]}" noslip_iterations="{s["noslip_iterations"]}" '
                 f'gravity="0 0 0"/>', model["xml"], count=1)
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
    return xml, {k: base64.b64decode(v) for k, v in model["assets"].items()}


def peg_scene(model: dict, damp: dict) -> dict:
    """Hex pocket of the split's socket measured on the MuJoCo collision meshes by ray casting, and the tool's
    surface sample points from its collision meshes, in the body frame at its origin: the point the arm's
    admittance controller drives and damps (the recorded pose and velocity, and the damper fit, are that point's).
    The tool's centre of mass is 35 mm away and its 30 g do not matter next to the 927 N s/m damper."""
    xml, assets = peg_xml(model, damp, MJ_DEFAULT, 1.0)
    m = mj.MjModel.from_xml_string(xml, assets)
    d = mj.MjData(m)
    d.qpos[2] = 2.0
    mj.mj_forward(m, d)
    socket = [g for g in range(m.ngeom) if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or "").startswith("socket_")
              and m.geom_contype[g]]
    pos = re.search(r'name="socket_[a-z]+_g0" pos="([^"]+)"', xml)
    assert pos is not None, "socket frame not found"
    centre = np.array([float(x) for x in pos.group(1).split()])

    def verts(g: int) -> np.ndarray:
        did = m.geom_dataid[g]
        return m.mesh_vert[m.mesh_vertadr[did]:m.mesh_vertadr[did] + m.mesh_vertnum[did]]

    top_z = max(float((verts(g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].max()) for g in socket)
    gid = np.zeros(1, np.int32)
    mid = np.array([centre[0], centre[1], top_z - 0.02])
    assert mj.mj_ray(m, d, mid, np.array([0, 0, 1.0]), None, 1, -1, gid) == -1, "ray origin not in the hole"
    angles = np.radians(np.arange(0.0, 360.0, 0.5))
    radii = np.array([mj.mj_ray(m, d, mid, np.array([math.cos(a), math.sin(a), 0.0]), None, 1, -1, gid) for a in angles])
    floor = top_z - mj.mj_ray(m, d, np.array([centre[0], centre[1], top_z + 0.01]), np.array([0, 0, -1.0]), None, 1, -1, gid) + 0.01
    flat = np.array([math.cos(angles[radii.argmin()]), math.sin(angles[radii.argmin()]), 0.0])
    # Mouth chamfer: how far past the wall, along a flat's normal, the surface under a vertical ray is below the top.
    chamfer = 5e-5 * sum(mj.mj_ray(m, d, mid + flat * (radii.min() + k * 5e-5) + [0, 0, 0.03], np.array([0, 0, -1.0]), None, 1, -1, gid)
                         > 0.01 + 1e-5 for k in range(1, 200))
    body = 1
    pts: list = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] != body or not m.geom_contype[g]:
            continue
        gm = np.zeros(9)
        mj.mju_quat2Mat(gm, m.geom_quat[g])
        vb = verts(g) @ gm.reshape(3, 3).T + m.geom_pos[g]
        if "tip" in mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g):
            zs = np.unique(np.round(vb[:, 2], 5))
            rings = {z: vb[np.abs(vb[:, 2] - z) < 1e-5] for z in zs}
            back, front = zs.min(), zs[-2]
            ring_b = np.unique(np.round(rings[back], 6), axis=0)
            ring_b = np.array(sorted(ring_b.tolist(), key=lambda p: math.atan2(p[1], p[0])))
            for z in np.linspace(back, front, 8):
                for k in range(len(ring_b)):
                    a, b = ring_b[k], ring_b[(k + 1) % len(ring_b)]
                    for f in (0.0, 1 / 3, 2 / 3):
                        pts.append([a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), z])
            end = rings[zs.max()]
            pts += end.tolist() + [[0.0, 0.0, float(zs.max())]] + (0.5 * end).tolist()
        else:
            pts += vb[vb[:, 2] > vb[:, 2].max() - 1e-5].tolist()
    return {"centre": centre[:2], "top_z": top_z, "floor_z": float(floor), "depth": top_z - float(floor),
            "inradius": float(radii.min()), "chamfer": float(chamfer), "corner_radius": float(radii.max()),
            "yaw": float(angles[radii.argmin()]) % (math.pi / 3), "points": np.unique(np.round(np.asarray(pts), 7), axis=0),
            "mass": float(m.body_mass[body]), "inertia": m.body_inertia[body].copy()}


def peg_pack(split: dict[str, list]) -> dict:
    damp = peg_damping_fit(peg_raw_episodes(PEG_CALIB))
    splits = sorted({x.split("#")[0] for ids in split.values() for x in ids})
    raw = {s: peg_raw_episodes(s) for s in splits}
    models = {s: peg_raw_model(s) for s in splits}
    items = {part: [{"id": x, "split": x.split("#")[0],
                     **{k: raw[x.split("#")[0]][int(x.split("#")[1])][k] for k in ("qpos", "qvel")},
                     "ft": raw[x.split("#")[0]][int(x.split("#")[1])]["ft_seq"][:, 1],
                     "wrench": raw[x.split("#")[0]][int(x.split("#")[1])]["wrench_data"][:, :3]} for x in ids]
             for part, ids in split.items()}
    return {"items": items, "meta": {"damping": damp, "models": models,
                                     "scenes": {s: peg_scene(models[s], damp) for s in splits}}}


def quat_angle_deg(qa: np.ndarray, qb: np.ndarray) -> float:
    return math.degrees(2.0 * math.acos(min(1.0, abs(float(np.dot(qa, qb)) / (np.linalg.norm(qa) * np.linalg.norm(qb))))))


def peg_metrics(rows: list[dict], gaps: list[float]) -> Metrics:
    """Every simulator is scored on the same windows: a window a simulator cannot start is an error, not skipped."""
    bad = [r["key"] for r in rows if r["skipped"]]
    if bad:
        raise RuntimeError(f"{len(bad)} windows could not start ({bad[:3]})")
    f_sim, f_meas = np.concatenate([r["f_sim"] for r in rows]), np.concatenate([r["f_meas"] for r in rows])
    contact = np.linalg.norm(f_meas, axis=1) > 2.0
    pos = sum(r["pos_err_mm"] for r in rows) / len(rows)
    frmse = float(np.sqrt(np.mean(np.sum((f_sim - f_meas) ** 2, axis=1))))
    eps: dict[object, list[dict]] = {}
    for r in rows:
        k = r["key"]
        eps.setdefault(k[0] if type(k) is tuple else k, []).append(r)
    ms = [sum(r["wall_ms"] for r in g) for g in eps.values()]
    return {"pos_err_mm": pos, "rot_err_deg": sum(r["rot_err_deg"] for r in rows) / len(rows), "force_rmse_N": frmse,
            "force_rmse_contact_N": float(np.sqrt(np.mean(np.sum((f_sim[contact] - f_meas[contact]) ** 2, axis=1)))),
            "score": pos + frmse, "n_windows": len(rows), "min_gap_mm": min(gaps) * 1e3 if gaps else float("nan"),
            "max_start_shift_mm": max(r.get("start_shift_mm", 0.0) for r in rows),
            "window_steps_per_s": len(rows) * PEG_H / (sum(ms) * 1e-3), "trial_ms": ms,
            "trial_err": [sum(r["pos_err_mm"] for r in g) / len(g) for g in eps.values()]}


def peg_windows(e: dict) -> range:
    return range(0, len(e["qpos"]) - PEG_H, PEG_H)


def peg_eval_mujoco(items: Items, meta: Meta, f: Fitted) -> Metrics:
    s, mu = f["settings"], f["params"]["mu"]
    damp = meta["damping"]
    rows: list[dict] = []
    gaps: list[float] = []
    for split in sorted({it["split"] for it in items}):
        xml, assets = peg_xml(meta["models"][split], damp, s, mu)
        model = mj.MjModel.from_xml_string(xml, assets)
        data = mj.MjData(model)
        p0 = model.body_pos[1].copy()
        sub = max(1, round(damp["record_dt"] / model.opt.timestep))
        for e in (it for it in items if it["split"] == split):
            for t0 in peg_windows(e):
                t_start = now()
                mj.mj_resetData(model, data)
                data.qpos[:3] = e["qpos"][t0, :3] - p0
                data.qpos[3:7] = e["qpos"][t0, 3:7]
                rmat = np.zeros(9)
                mj.mju_quat2Mat(rmat, e["qpos"][t0, 3:7])
                data.qvel[:3] = e["qvel"][t0, :3]
                data.qvel[3:6] = rmat.reshape(3, 3).T @ e["qvel"][t0, 3:6]
                f_sim = np.zeros((PEG_H, 3))
                for k in range(PEG_H):
                    data.xfrc_applied[1] = e["ft"][t0 + k + PEG_FT_OFFSET]
                    acc = np.zeros(3)
                    for _ in range(sub):
                        mj.mj_step(model, data)
                        acc += data.qfrc_constraint[:3]
                        gaps.extend(float(data.contact[ci].dist) for ci in range(data.ncon))
                    f_sim[k] = acc / sub
                wall_ms = (now() - t_start) * 1e3
                check_mujoco_stable(data, f"{e['id']}@{t0}", s)
                rows.append({"pos_err_mm": float(np.linalg.norm(data.qpos[:3] + p0 - e["qpos"][t0 + PEG_H, :3])) * 1e3,
                             "rot_err_deg": quat_angle_deg(data.qpos[3:7], e["qpos"][t0 + PEG_H, 3:7]), "f_sim": f_sim,
                             "f_meas": e["wrench"][t0 + 1:t0 + PEG_H + 1], "skipped": False, "key": (e["id"], t0),
                             "wall_ms": wall_ms})
    return peg_metrics(rows, gaps)


def peg_eval_ultisim(items: Items, meta: Meta, options: dict, f: Fitted) -> Metrics:
    damp, mu = meta["damping"], f["params"]["mu"]
    rows: list[dict] = []
    gaps: list[float] = []
    for split in sorted({it["split"] for it in items}):
        sc = meta["scenes"][split]
        I = sc["inertia"]
        j = 0.5 * np.array([I[1] + I[2] - I[0], I[0] + I[2] - I[1], I[0] + I[1] - I[2]])
        head = [*sc["centre"], sc["top_z"], sc["depth"], sc["inradius"], sc["yaw"], sc["chamfer"], sc["floor_z"]]
        pts = sc["points"]
        lines, keys = [], []
        for e in (it for it in items if it["split"] == split):
            for t0 in peg_windows(e):
                rmat = np.zeros(9)
                mj.mju_quat2Mat(rmat, e["qpos"][t0, 3:7])
                R = rmat.reshape(3, 3)
                w = e["qvel"][t0, 3:6]
                wr = e["ft"][t0 + PEG_FT_OFFSET:t0 + PEG_H + PEG_FT_OFFSET].ravel()
                vals = [*head, *e["qpos"][t0, :3], *R.ravel(), *e["qvel"][t0, :3], *w,
                        sc["mass"], *j, damp["c_lin"], damp["c_ang"], mu, damp["record_dt"], PEG_H, *wr, len(pts), *pts.ravel()]
                lines.append(" ".join(f"{x:.10g}" for x in vals))
                keys.append((e, t0))
        out = run_rows("peg_rollout", lines, options)
        for (e, t0), line in zip(keys, out):
            if line.startswith("infeasible"):
                rows.append({"skipped": True, "key": (e["id"], t0)})
                continue
            r = parse_row(line, 16 + 3 * PEG_H, gap_i=1, head=slice(2, 16), tail=slice(16, 16 + 3 * PEG_H))
            q = r.head[2:]
            A = np.column_stack([q[3:6], q[6:9], q[9:12]])
            U, _, Vt = np.linalg.svd(A)
            quat = np.empty(4)
            mj.mju_mat2Quat(quat, (U @ Vt).ravel())
            gaps.append(r.min_gap_m)
            rows.append({"pos_err_mm": float(np.linalg.norm(np.asarray(q[:3]) - e["qpos"][t0 + PEG_H, :3])) * 1e3,
                         "rot_err_deg": quat_angle_deg(quat, e["qpos"][t0 + PEG_H, 3:7]),
                         "f_sim": np.asarray(r.tail).reshape(PEG_H, 3),
                         "f_meas": e["wrench"][t0 + 1:t0 + PEG_H + 1], "skipped": False, "start_shift_mm": r.head[0] * 1e3,
                         "key": (e["id"], t0), "wall_ms": r.wall_ms})
    return peg_metrics(rows, gaps)


def peg_fit_ultisim(train: Items, meta: Meta, options: dict) -> Fitted:
    fit = fit_log_grid(lambda p: peg_eval_ultisim(train, meta, options, {"params": p})["score"], ["mu"], MU_GRID)
    return {**fit, "settings": None, "damping": meta["damping"]}


def peg_fit_mujoco(train: Items, meta: Meta, tuned: bool) -> Fitted:
    score = guarded(lambda s, p: peg_eval_mujoco(train, meta, {"settings": s, "params": p}))
    refit = lambda s: fit_log_grid(lambda p: score(s, p)["score"], ["mu"], MU_GRID)
    fit0 = refit(MJ_DEFAULT)
    if not tuned:
        return {**fit0, "settings": MJ_DEFAULT}
    return tune_mujoco(score, "window_steps_per_s", fit0["params"], refit)


# ----------------------------------------------------------------------------------------------------------
# Case: real Franka copper ring insertion (Zenodo 6364950): the ring is a point under Cartesian impedance tracking
# the recorded x_ref, in a chamfered hole whose size, impedance and friction are fitted on slot 1; scored on the hard
# (+-2, +-3 mm) misaligned attempts of slots 2-4 (holdout: the +-1 mm attempts) against the recorded pose and the
# ATI Nano25 normal force. Same chamfered bore in both simulators (48 convex sector meshes in MuJoCo, offset by
# the probe radius so the sphere centre's free space equals ultisim's point free space).
# ----------------------------------------------------------------------------------------------------------
RING_ZIP = DATA / "copper_rings_insertion.zip"
RING_DEPTH = 0.020
RING_PROBE_R = 0.0005
RING_PHYS_GRID: dict[str, list] = {
    "kp_xy": [200.0, 400.0, 900.0, 1600.0, 3000.0, 6000.0, 12000.0],
    "kp_z": [200.0, 400.0, 900.0, 1600.0, 3000.0, 6000.0, 12000.0],
    "kd": [8.0, 15.0, 30.0, 60.0, 120.0, 240.0],
    "hole_r": [0.0002, 0.0004, 0.0006, 0.0009, 0.0012, 0.0018, 0.0025, 0.0035],
    "top_z": [0.0015, 0.0025, 0.0035, 0.0045, 0.0055, 0.0065, 0.008, 0.010],
    "mu": [0.02, 0.05, 0.1, 0.15, 0.25, 0.4, 0.6],
}
RING_START = {"kp_xy": 900.0, "kp_z": 900.0, "kd": 60.0, "hole_r": 0.0012, "top_z": 0.0045, "mu": 0.25}


def ring_pack(split: dict[str, list]) -> dict:
    with zipfile.ZipFile(RING_ZIP) as z:
        csv = functools.cache(lambda n: np.loadtxt(io.BytesIO(z.read(n)), delimiter=","))
        files = sorted(n for n in z.namelist() if "/x_" in n and "/x_ref_" not in n and n.endswith(".csv"))

        @functools.cache
        def origin(slot: str) -> np.ndarray:
            zero = [f for f in files if f.startswith(f"kd-feb4/{slot}/0/")]
            return np.mean([csv(f)[int(np.argmin(csv(f)[:, 2])), :3] for f in zero], axis=0)

        def attempt(name: str) -> dict:
            o = origin(name.split("/")[1])
            x = csv(name)[:, :3] - o
            xr = csv(name.replace("/x_", "/x_ref_"))[:, :3] - o
            ft = csv(name.replace("/x_", "/ft_tool_"))[:, :3]
            idx = np.where(xr[:, 2] < 0.025)[0]  # contact-rich window, 2x subsampled (~50 Hz)
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            return {"id": name, "dt": 0.02, "x_real": x[i0:i1:2], "x_ref": xr[i0:i1:2], "fz_real": ft[i0:i1:2, 2]}

        return {"items": {part: [attempt(n) for n in names] for part, names in split.items()}, "meta": {}}


def ring_scores(eps: Items, preds: list[tuple[np.ndarray, np.ndarray]], trial_ms: list[float], gaps: list[float]) -> Metrics:
    pos, fz, sims = [], [], []
    for ep, (x, f) in zip(eps, preds):
        p = float(np.sqrt(np.mean(np.sum((x - ep["x_real"]) ** 2, axis=1))))
        fr = float(np.sqrt(np.mean((np.abs(f) - np.abs(ep["fz_real"])) ** 2)))
        travel = float(np.sqrt(np.mean(np.sum((ep["x_real"] - ep["x_real"][0]) ** 2, axis=1))))
        fref = float(np.sqrt(np.mean(ep["fz_real"] ** 2)))
        sims.append(0.6 * 100 * max(0.0, 1 - p / max(travel, 0.005)) + 0.4 * 100 * max(0.0, 1 - fr / max(fref, 1.5)))
        pos.append(p * 1e3)
        fz.append(fr)
    return {k: sum(v) / len(v) for k, v in (("pos_rmse_mm", pos), ("fz_rmse_N", fz), ("similarity_pct", sims))} | {
        "score": 100.0 - sum(sims) / len(sims), "min_gap_mm": min(gaps) * 1e3 if math.isfinite(min(gaps)) else float("nan"),
        "ctrl_steps_per_s": sum(len(e["x_ref"]) for e in eps) / (sum(trial_ms) * 1e-3), "trial_ms": trial_ms, "trial_err": pos}


def ring_eval_ultisim(eps: Items, meta: Meta, options: dict, f: Fitted) -> Metrics:
    p = f["params"]
    lines = [f"{ep['x_real'][0][0]:.6f} {ep['x_real'][0][1]:.6f} {ep['x_real'][0][2]:.6f} {ep['dt']:.4f} "
             f"{p['kp_xy']:.1f} {p['kp_z']:.1f} {p['kd']:.1f} {p['hole_r']:.6f} {p['hole_r'] + 0.0012:.6f} "
             f"{p['top_z']:.6f} {p['mu']:.3f} {len(ep['x_ref'])} "
             + " ".join(f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f}" for q in ep["x_ref"]) for ep in eps]
    rows = [parse_row(ln, 6, gap_i=1, tail=slice(2, None), mod=4) for ln in run_rows("insertion_replay", lines, options)]
    preds = [(a[:, :3], a[:, 3]) for a in (np.asarray(r.tail).reshape(-1, 4) for r in rows)]
    return ring_scores(eps, preds, [r.wall_ms for r in rows], [r.min_gap_m for r in rows])


def ring_hole_xml(p: dict, n: int = 48, outer: float = 0.03) -> tuple[str, str]:
    """ultisim's ChamferedHole (bore hole_r, chamfer to hole_r + 1.2 mm over max(1.2 mm, 1 mm) depth, floor
    RING_DEPTH under top_z) as n convex sector prisms, offset outward by the probe radius."""
    hr, top = p["hole_r"], p["top_z"]
    cr = hr + 0.0012
    cd = max(cr - hr, 0.001)
    zc, zf = top - cd, top - RING_DEPTH
    rs = RING_PROBE_R
    L = math.hypot(cr - hr, cd)
    nr, nz = -cd / L, (cr - hr) / L
    c0 = (hr - rs * nr, zc - rs * nz)
    cone_at_r = lambda r: c0[1] + (r - c0[0]) * cd / (cr - hr)
    cone_at_z = lambda z: c0[0] + (z - c0[1]) * (cr - hr) / cd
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


def ring_eval_mujoco(eps: Items, meta: Meta, f: Fitted) -> Metrics:
    s, p = f["settings"], f["params"]
    meshes, geoms = ring_hole_xml(p)
    xml = (f'<mujoco model="copper_ring"><option gravity="0 0 0"/>'
           f'<default><geom friction="{p["mu"]} 0.005 0.0001"/></default><asset>{meshes}</asset>'
           f'<worldbody>{geoms}<body name="ring" pos="0 0 0">'
           f'<joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/>'
           f'<inertial pos="0 0 0" mass="0.5" diaginertia="1e-4 1e-4 1e-4"/>'
           f'<geom name="probe" type="sphere" size="{RING_PROBE_R}"/></body></worldbody></mujoco>')
    model = mj.MjModel.from_xml_string(xml)
    apply_mj_settings(model, s)
    data = mj.MjData(model)
    kp = np.array([p["kp_xy"], p["kp_xy"], p["kp_z"]])
    preds, gaps, trial_ms = [], [float("inf")], []
    for ep in eps:
        t0 = now()
        mj.mj_resetData(model, data)
        data.qpos[:3] = ep["x_real"][0]
        mj.mj_forward(model, data)
        sub = max(1, round(ep["dt"] / model.opt.timestep))
        x = np.empty_like(ep["x_real"])
        fz = np.empty(len(ep["x_ref"]))
        for k, xr in enumerate(ep["x_ref"]):
            acc = 0.0
            for _ in range(sub):
                data.qfrc_applied[:3] = kp * (xr - data.qpos[:3]) - p["kd"] * data.qvel[:3]
                mj.mj_step(model, data)
                acc += float(data.qfrc_constraint[2])
                gaps.extend(float(data.contact[ci].dist) for ci in range(data.ncon))
            x[k] = data.qpos[:3]
            fz[k] = acc / sub
        trial_ms.append((now() - t0) * 1e3)
        check_mujoco_stable(data, ep["id"], s)
        preds.append((x, fz))
    return ring_scores(eps, preds, trial_ms, [min(gaps)])


def ring_fit_ultisim(train: Items, meta: Meta, options: dict) -> Fitted:
    return fit_cd(lambda p: ring_eval_ultisim(train, meta, options, {"params": p}), RING_PHYS_GRID, RING_START,
                  "ctrl_steps_per_s")


def ring_fit_mujoco(train: Items, meta: Meta, tuned: bool) -> Fitted:
    keys = tuple(MJ_TUNE_SPACE) if tuned else ()
    sc = guarded(lambda p: ring_eval_mujoco(train, meta, {"settings": {k: p[k] for k in MJ_TUNE_SPACE} if tuned else MJ_DEFAULT,
                                                          "params": {k: p[k] for k in RING_PHYS_GRID}}))
    grid = {**MJ_TUNE_SPACE, **RING_PHYS_GRID} if tuned else RING_PHYS_GRID
    start = {**MJ_DEFAULT, **RING_START} if tuned else RING_START
    fit = fit_cd(sc, grid, start, "ctrl_steps_per_s", keys)
    if not tuned:
        fit["settings"] = MJ_DEFAULT
        for t in fit["tried"]:
            t["fitted"]["settings"] = MJ_DEFAULT
    return fit


# ----------------------------------------------------------------------------------------------------------
# Case: real UR12e + Robotiq 2F-140 gripper opening under the recorded command (Reality Check, all three tasks,
# https://huggingface.co/datasets/w3joe/reality-check-dataset). ultisim: its 8-DOF four-bar linkage drive
# (gripper_replay) with a fitted drive rate, part stop, pad compliance and bus lag; MuJoCo: the cell's 2f140.xml
# tendon linkage with a fitted part-stop opening (and, tuned, its solver settings).
# ----------------------------------------------------------------------------------------------------------
GRIP_DIR = DATA / "reality_check_real" / "bolt_to_tray"
GRIP_UL_GRID: dict[str, list] = {"vc": [0.2, 0.3, 0.45, 0.6, 1.0, 1.5, 2.2, 3.0], "vo": [0.3, 0.5, 0.8, 1.4, 2.0, 3.0],
                                 "ps": [0.15, 0.18, 0.20, 0.22, 0.25, 0.28], "pc": [0.0, 0.04, 0.10, 0.2],
                                 "lag": [0, 1, 2, 3, 4]}
GRIP_UL_START = {"vc": 1.0, "vo": 0.8, "ps": 0.22, "pc": 0.1, "lag": 2}
GRIP_MJ_GRID: dict[str, list] = {"stop": [0.05, 0.12, 0.15, 0.18, 0.20, 0.21, 0.22, 0.23, 0.26, 0.30, 0.35]}


GRIP_RC = DATA / "reality_check_real"
STROKE = 0.140  # m of pad gap per unit of opening (Robotiq 2F-140 datasheet)
# Kit width between the pads (m) where the part is documented: the M30 shank of the tray bolt and the M30 nut across
# flats. The fixture bolt (gripped by its head, M24 or M30, flats or corners) and the small tray parts are not.
GRIP_KIT_WIDTH = {"tray_bolt": 0.030, "nut": 0.046}


def grip_part(task: str, observed: str) -> str:
    if task == "bolt_to_tray":
        return "tray_bolt" if observed == "bolt" else "tray_small_part"
    return "nut" if task == "nut_to_fixture" else "fixture_bolt"


def grip_plateau(meas: np.ndarray, cmds: np.ndarray) -> float | None:
    """Median opening while the gripper is commanded further closed and has stopped on a part; None without a stall."""
    k = np.flatnonzero((cmds[1:-1] < meas[1:-1] - 0.02) & (meas[1:-1] > 0.05) & (np.abs(meas[2:] - meas[:-2]) < 2 / 227))
    return float(np.median(meas[1:-1][k])) if len(k) >= 4 else None


@functools.cache
def rc_annotations() -> dict[str, dict]:
    """Recording path -> the dataset's audit of it (task, observed object and outcome), plus our part label."""
    return {r["path"]: {**r, "part": grip_part(r["task_id"], r["observed_object"])}
            for t in ("bolt_to_tray", "bolt_to_fixture", "nut_to_fixture")
            for r in json.loads((GRIP_RC / "annotations" / "tasks" / f"{t}.json").read_text())["recordings"]}


@functools.cache
def rc_episodes() -> dict[int, dict]:
    """The dataset's LeRobot episodes: source recording, part, and the state and action rows in frame order."""
    import pyarrow.parquet as pq  # needed where the data is read (pack building, the real replay), not in the containers

    t = pq.ParquetDataset(GRIP_RC / "data" / "chunk-000").read()
    ep, frame = np.asarray(t["episode_index"]), np.asarray(t["frame_index"])
    st, ac = (np.stack(t[k].to_numpy(zero_copy_only=False)).astype(float) for k in ("observation.state", "action"))
    out = {}
    for p in json.loads((GRIP_RC / "conversion_provenance.json").read_text()):
        m = np.flatnonzero(ep == p["episode_index"])
        m = m[np.argsort(frame[m])]
        assert np.all(np.diff(frame[m]) == 1), f"episode {p['episode_index']}: frames not contiguous"
        a = rc_annotations()[p["source_path"]]
        out[p["episode_index"]] = {"source": p["source_path"], "part": a["part"], "outcome": a["observed_outcome"],
                                   "state": st[m], "action": ac[m]}
    return out


def grip_pack(split: dict[str, list]) -> dict:
    """Ids: a JSON recording name (train, test), or episode_<n> of the LeRobot parquet (holdout: the policy-rollout
    recordings, which exist only as MCAP). Each episode carries its part and `shift`, the part stop relative to the
    train part (the tray bolt) in opening units: from the kit widths where the part is documented, read from the
    real stall where it is not."""
    def episode(name: str) -> dict:
        if name.startswith("episode_"):
            r = rc_episodes()[int(name.removeprefix("episode_"))]
            return {"id": name, "dt": 0.05, "cmds": r["action"][:, 6], "meas": r["state"][:, 6], "part": r["part"]}
        d = json.loads((GRIP_DIR / name).read_text())
        return {"id": name, "dt": float(d.get("step_s", 0.05)), "part": rc_annotations()[f"bolt_to_tray/{name}"]["part"],
                "cmds": np.array([x["gripper_command"] for x in d["steps"]], dtype=np.float64),
                "meas": np.array([x["proprio"]["gripper"] for x in d["steps"]], dtype=np.float64)}

    items = {part: [episode(n) for n in names] for part, names in split.items()}
    stalls = {e["id"]: grip_plateau(e["meas"], e["cmds"]) for eps in items.values() for e in eps}
    train_stall = float(np.median([stalls[e["id"]] for e in items["train"] if e["part"] == "tray_bolt"]))
    for e in (e for eps in items.values() for e in eps):
        if e["part"] in GRIP_KIT_WIDTH:
            e["shift"] = (GRIP_KIT_WIDTH[e["part"]] - GRIP_KIT_WIDTH["tray_bolt"]) / STROKE
        else:  # no stall: nothing stops the pads
            e["shift"] = -1.0 if stalls[e["id"]] is None else stalls[e["id"]] - train_stall
    return {"items": items, "meta": {}}


def grip_scores(eps: Items, preds: list[np.ndarray], trial_ms: list[float]) -> Metrics:
    rm, sims = [], []
    for ep, pr in zip(eps, preds):
        r = float(np.sqrt(np.mean((pr - ep["meas"]) ** 2)))
        ref = float(np.sqrt(np.mean((ep["meas"] - ep["meas"][0]) ** 2)))
        rm.append(r)
        sims.append(100.0 * max(0.0, 1.0 - r / max(ref, 0.15)))
    by_part = {f"rmse_{p}": float(np.mean([r for e, r in zip(eps, rm) if e["part"] == p])) for p in {e["part"] for e in eps}}
    return {"opening_rmse": sum(rm) / len(rm), "similarity_pct": sum(sims) / len(sims), "score": sum(rm) / len(rm),
            "ctrl_steps_per_s": sum(len(e["cmds"]) for e in eps) / (sum(trial_ms) * 1e-3), "trial_ms": trial_ms,
            "trial_err": rm, **by_part}


def grip_eval_ultisim(eps: Items, meta: Meta, options: dict, f: Fitted) -> Metrics:
    p = f["params"]
    lines = [f"{ep['meas'][0]:.6f} {ep['dt']:.6f} {p['vc']:.4f} {p['vo']:.4f} {p['ps'] + ep['shift']:.4f} {p['pc']:.4f} {p['lag']} "
             f"{len(ep['cmds'])} " + " ".join(f"{c:.6f}" for c in ep["cmds"]) for ep in eps]
    rows = [parse_row(ln, 2, tail=slice(1, None)) for ln in run_rows("gripper_replay", lines, options)]
    return grip_scores(eps, [np.asarray(r.tail) for r in rows], [r.wall_ms for r in rows])


def grip_eval_mujoco(eps: Items, meta: Meta, f: Fitted) -> Metrics:
    model = mj.MjModel.from_xml_path(str(gripper_xml_path()))
    s = f["settings"]
    if s is not None:
        apply_mj_settings(model, s)
    data = mj.MjData(model)
    preds, trial_ms = [], []
    for ep in eps:
        t0 = now()
        mj.mj_resetData(model, data)
        init = 0.8 * (1.0 - float(ep["meas"][0]))
        data.qpos[0], data.qpos[4] = init, init
        mj.mj_forward(model, data)
        sub = max(1, round(ep["dt"] / model.opt.timestep))
        pr = np.empty(len(ep["cmds"]))
        for k, c in enumerate(ep["cmds"]):
            data.ctrl[0] = 255.0 * min(1.0, max(0.0, 1.0 - float(c)))
            for _ in range(sub):
                mj.mj_step(model, data)
            pr[k] = max(f["params"]["stop"] + ep["shift"], min(1.0, 1.0 - float(data.ten_length[0]) / 0.8))
        trial_ms.append((now() - t0) * 1e3)
        check_mujoco_stable(data, ep["id"], s)
        preds.append(pr)
    return grip_scores(eps, preds, trial_ms)


def grip_fit_ultisim(train: Items, meta: Meta, options: dict) -> Fitted:
    return fit_cd(lambda p: grip_eval_ultisim(train, meta, options, {"params": p}), GRIP_UL_GRID, GRIP_UL_START,
                  "ctrl_steps_per_s")


def grip_fit_mujoco(train: Items, meta: Meta, tuned: bool) -> Fitted:
    """Default: the cell's 2f140.xml with its own solver settings (settings None: the file's, not MJ_DEFAULT)."""
    if not tuned:
        return fit_cd(guarded(lambda p: grip_eval_mujoco(train, meta, {"settings": None, "params": p})), GRIP_MJ_GRID,
                      {"stop": 0.21}, "ctrl_steps_per_s")
    sc = guarded(lambda p: grip_eval_mujoco(train, meta, {"settings": {k: p[k] for k in MJ_TUNE_SPACE},
                                                          "params": {"stop": p["stop"]}}))
    return fit_cd(sc, {**MJ_TUNE_SPACE, **GRIP_MJ_GRID}, {**MJ_DEFAULT, "stop": 0.21}, "ctrl_steps_per_s",
                  tuple(MJ_TUNE_SPACE))


# ----------------------------------------------------------------------------------------------------------
# Case: real silicone biaxial stretch (Zenodo 15187640, 5 materials x 4 specimens): the first specimen (sorted
# name) of each material is train (fits Young's modulus E per material), the other 15 are test. ultisim: its 3D
# stable Neo-Hookean FEM (biaxial_elastomer); MuJoCo: native <flexcomp> 3D elasticity with a free z-thinning
# relaxation. Not a contact case. MuJoCo "tuned" tunes the discretisation (mesh count, relaxation steps and gain),
# since this scene never calls the contact solver.
# ----------------------------------------------------------------------------------------------------------
ELASTO_ZIP = DATA / "real_elastomer_biaxial.zip"
ELASTO_THICKNESS = {"Elastosil_11": 0.002, "Elastosil_21": 0.002, "Elastosil_85": 0.002, "Sylgard": 0.002,
                    "VHB": 0.0005}
E_GRID = [2e4, 4e4, 7e4, 1.2e5, 2.0e5, 3.5e5, 6.0e5, 1.0e6, 1.6e6, 2.5e6, 4.0e6]
MJ_FLEX_DEFAULT = {"n_xy": 4, "relax_steps": 10, "relax_gain": 1e-5}
MJ_FLEX_SPACE: dict[str, list] = {"n_xy": [3, 4, 5, 6], "relax_steps": [4, 10, 20, 35], "relax_gain": [3e-6, 1e-5, 3e-5]}
# relax_gain caps a stiffness-scaled step: step = min(gain,
# 0.08 h / max(E, 1e4)), each move clamped to a quarter of the thickness, so stiff materials do not diverge.


def elasto_material(name: str) -> str:
    return next(m for m in ELASTO_THICKNESS if name.startswith(m + "_"))


def elasto_pack(split: dict[str, list]) -> dict:
    def specimen(z: zipfile.ZipFile, name: str) -> dict:
        arr = np.loadtxt(io.BytesIO(z.read(name)))
        sub = arr[: max(int(np.argmax(arr[:, 2])) + 1, 20)]  # loading curve up to peak force on axis 1
        pts = sub[np.linspace(0, max(len(sub) - 1, 1), 16, dtype=int)]
        mat = elasto_material(name)
        return {"id": name, "material": mat, "length_m": 0.085, "thickness_m": ELASTO_THICKNESS[mat],
                "dx_m": pts[:, 1] * 1e-3, "fx_n": pts[:, 2], "dy_m": pts[:, 3] * 1e-3, "fy_n": pts[:, 4]}
    with zipfile.ZipFile(ELASTO_ZIP) as z:
        return {"items": {part: [specimen(z, n) for n in names] for part, names in split.items()}, "meta": {}}


def elasto_scores(specs: Items, preds: list[tuple[np.ndarray, np.ndarray]], trial_ms: list[float]) -> Metrics:
    sims, rel = [], []
    for sp, (fx, fy) in zip(specs, preds):
        pred, real = np.concatenate([fx, fy]), np.concatenate([sp["fx_n"], sp["fy_n"]])
        rmse = float(np.sqrt(np.mean((pred - real) ** 2)))
        rms_r = float(np.sqrt(np.mean(real ** 2)))
        if not math.isfinite(rmse):  # MuJoCo's flex relaxation diverges at high E: scored as a failure
            rmse = float("inf")
        sims.append(100.0 * max(0.0, 1.0 - rmse / max(rms_r, 0.5)))
        rel.append(rmse / rms_r)
    return {"force_rel_rmse": sum(rel) / len(rel), "n_diverged": sum(not math.isfinite(r) for r in rel),
            "similarity_pct": sum(sims) / len(sims), "score": sum(rel) / len(rel),
            "points_per_s": sum(len(s["dx_m"]) for s in specs) / (sum(trial_ms) * 1e-3), "trial_ms": trial_ms, "trial_err": rel}


def elasto_eval_ultisim(specs: Items, meta: Meta, options: dict, f: Fitted) -> Metrics:
    lines = [f"{sp['length_m']:.5f} {sp['thickness_m']:.5f} {f['params'][sp['material']]:.1f} 0.45 {len(sp['dx_m'])} "
             + " ".join(f"{dx:.6f} {dy:.6f}" for dx, dy in zip(sp["dx_m"], sp["dy_m"])) for sp in specs]
    rows = [parse_row(ln, 3, tail=slice(1, None), mod=2) for ln in run_rows("biaxial_elastomer", lines, options)]
    preds = [(a[:, 0], a[:, 1]) for a in (np.asarray(r.tail).reshape(-1, 2) for r in rows)]
    return elasto_scores(specs, preds, [r.wall_ms for r in rows])


def elasto_eval_mujoco(specs: Items, meta: Meta, f: Fitted) -> Metrics:
    s = f["settings"]
    preds, trial_ms = [], []
    for sp in specs:
        L, h, n_xy = sp["length_m"], sp["thickness_m"], s["n_xy"]
        sp_xy = L / (n_xy - 1)
        xml = (f'<mujoco model="biaxial"><option timestep="0.0005" integrator="Euler" gravity="0 0 0"/><worldbody>'
               f'<flexcomp name="sheet" type="box" count="{n_xy} {n_xy} 2" spacing="{sp_xy:.6f} {sp_xy:.6f} {h:.6f}" '
               f'radius="{min(h * 0.25, sp_xy * 0.1):.6f}" pos="0 0 0" dim="3" mass="0.015" dof="full">'
               f'<elasticity young="{f["params"][sp["material"]]:.1f}" poisson="0.45" damping="0.02"/></flexcomp></worldbody></mujoco>')
        m = mj.MjModel.from_xml_string(xml)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        x0 = d.flexvert_xpos.copy()
        x_pos = [i for i in range(m.nflexvert) if abs(x0[i, 0] - 0.5 * L) < 1e-4]
        y_pos = [i for i in range(m.nflexvert) if abs(x0[i, 1] - 0.5 * L) < 1e-4]
        fx, fy = np.empty(len(sp["dx_m"])), np.empty(len(sp["dy_m"]))
        t0 = now()
        for k, (dx, dy) in enumerate(zip(sp["dx_m"], sp["dy_m"])):
            sx, sy = 1.0 + dx / L, 1.0 + dy / L
            sz = 1.0 / max(sx * sy, 0.2)
            mj.mj_resetData(m, d)
            d.qpos[0::3] = (sx - 1.0) * x0[:, 0]
            d.qpos[1::3] = (sy - 1.0) * x0[:, 1]
            d.qpos[2::3] = (sz - 1.0) * x0[:, 2]
            step_z = min(s["relax_gain"], 0.08 * h / max(f["params"][sp["material"]], 1e4))
            for _ in range(s["relax_steps"]):  # relax the free thickness under fixed x, y clamps
                mj.mj_forward(m, d)
                d.qpos[2::3] += np.clip(step_z * d.qfrc_passive[2::3], -0.25 * h, 0.25 * h)
            mj.mj_forward(m, d)
            fx[k] = -float(d.qfrc_passive[[3 * i for i in x_pos]].sum())
            fy[k] = -float(d.qfrc_passive[[3 * i + 1 for i in y_pos]].sum())
        trial_ms.append((now() - t0) * 1e3)
        preds.append((fx, fy))
    return elasto_scores(specs, preds, trial_ms)


def elasto_fit_e(score: Callable[[str, float], float], train: Items) -> dict:
    """Young's modulus per material, each on its own train specimen, same log search for every simulator."""
    fits = {sp["material"]: fit_log_grid(lambda p: score(sp["material"], p["E"]), ["E"], E_GRID) for sp in train}
    return {"params": {m: f["params"]["E"] for m, f in fits.items()}, "train_score": float(np.mean([f["train_score"] for f in fits.values()])),
            "on_grid_edge": {m: f["on_grid_edge"]["E"] for m, f in fits.items()}}


def elasto_fit_ultisim(train: Items, meta: Meta, options: dict) -> Fitted:
    by = {sp["material"]: sp for sp in train}
    fit = elasto_fit_e(lambda m, e: elasto_eval_ultisim([by[m]], meta, options, {"params": {m: e}})["score"], train)
    return {**fit, "settings": None}


def elasto_fit_mujoco(train: Items, meta: Meta, tuned: bool) -> Fitted:
    by = {sp["material"]: sp for sp in train}
    fit_e = lambda s: elasto_fit_e(lambda m, e: elasto_eval_mujoco([by[m]], meta, {"settings": s, "params": {m: e}})["score"], train)
    fit0 = fit_e(MJ_FLEX_DEFAULT)
    if not tuned:
        return {**fit0, "settings": MJ_FLEX_DEFAULT}
    s, params, best = dict(MJ_FLEX_DEFAULT), fit0["params"], fit0["train_score"]
    tried = []
    for key, values in MJ_FLEX_SPACE.items():
        for v in values:
            if v != s[key]:
                cand = {**s, key: v}
                r = elasto_eval_mujoco(train, meta, {"settings": cand, "params": params})
                tried.append({"fitted": {"settings": cand, "params": params}, "train_score": r["score"],
                              "points_per_s": r["points_per_s"]})
                if r["score"] < best:
                    s, best = cand, r["score"]
    refit = fit_e(s)
    if refit["train_score"] < best:
        params, best = refit["params"], refit["train_score"]
    return {"settings": s, "params": params, "train_score": best, "on_grid_edge": refit["on_grid_edge"], "tried": tried}


# ----------------------------------------------------------------------------------------------------------
CASES: list[Case] = [
    Case(name="mit_push", source="MIT Push rect1 plywood, real ABB pushes (https://mcube.mit.edu/push-dataset/)",
         metric="pos_rmse_mm", unit="mm", speed_key="ctrl_steps_per_s",
         extra=("pos_median_mm", "yaw_rmse_deg", "similarity_pct", "min_gap_mm", "median_contact_gap_mm"),
         fit_ultisim=push_fit_ultisim, eval_ultisim=push_eval_ultisim, fit_mujoco=push_fit_mujoco,
         eval_mujoco=push_eval_mujoco, pack=push_pack, world=True, gap_keys=("min_gap_mm", "median_contact_gap_mm"),
         notes="final object pose after replaying the recorded pusher path; friction fit on train"),
    Case(name="copper_rings", source="real Franka + ATI Nano25 copper ring insertion (https://zenodo.org/records/6364950)",
         metric="pos_rmse_mm", unit="mm", speed_key="ctrl_steps_per_s",
         extra=("fz_rmse_N", "similarity_pct", "min_gap_mm"),
         fit_ultisim=ring_fit_ultisim, eval_ultisim=ring_eval_ultisim, fit_mujoco=ring_fit_mujoco,
         eval_mujoco=ring_eval_mujoco, pack=ring_pack, world=True, gap_keys=("min_gap_mm",),
         notes="point ring under fitted impedance in a fitted chamfered hole; test = hard offsets of slots 2-4"),
    Case(name="ur12e_gripper",
         source="real UR12e + Robotiq 2F-140, the three Reality Check tasks (https://huggingface.co/datasets/w3joe/reality-check-dataset)",
         metric="opening_rmse", unit="normalised opening", speed_key="ctrl_steps_per_s",
         extra=("similarity_pct", "rmse_tray_bolt", "rmse_nut", "rmse_fixture_bolt", "rmse_tray_small_part"),
         fit_ultisim=grip_fit_ultisim, eval_ultisim=grip_eval_ultisim, fit_mujoco=grip_fit_mujoco,
         eval_mujoco=grip_eval_mujoco, pack=grip_pack,
         notes="ultisim: 8-DOF linkage drive with fitted rate, part stop, pad compliance and lag; MuJoCo: the cell's "
               "2f140.xml with a fitted stop. Train = tray bolts; test = nuts, fixture bolts, small tray parts; holdout = "
               "the policy-rollout recordings, all three tasks. Every simulator gets the same part width: kit value "
               "(tray bolt, nut) or the real stall (fixture bolt, small parts: part undocumented)"),
    Case(name="silicone_biaxial", source="real silicone biaxial stretch, 5 materials (https://zenodo.org/records/15187640)",
         metric="force_rel_rmse", unit="force RMSE / RMS force", speed_key="points_per_s",
         extra=("similarity_pct", "n_diverged"),
         fit_ultisim=elasto_fit_ultisim, eval_ultisim=elasto_eval_ultisim, fit_mujoco=elasto_fit_mujoco,
         eval_mujoco=elasto_eval_mujoco, pack=elasto_pack,
         notes="E fit per material on its train specimen; not a contact case; MuJoCo tuned = flexcomp discretisation"),
    Case(name="peg_hex_real", source="real arm, hex peg into hex socket, 0.88 mm clearance (https://zenodo.org/records/22802802)",
         metric="pos_err_mm", unit="mm after 10 records (~1 s)", speed_key="window_steps_per_s",
         extra=("rot_err_deg", "force_rmse_N", "force_rmse_contact_N", "min_gap_mm", "max_start_shift_mm"),
         fit_ultisim=peg_fit_ultisim, eval_ultisim=peg_eval_ultisim, fit_mujoco=peg_fit_mujoco,
         eval_mujoco=peg_eval_mujoco, pack=peg_pack, world=True, gap_keys=("min_gap_mm",),
         notes="open-loop windows from recorded states under the recorded commanded wrench; damping from the "
               "contact-free calibration split, shared by every simulator"),
    Case(name="leaning_bolt",
         source="ANALYTIC: Coulomb static equilibrium of the cell's M24x70 PLA bolt (mu 1.2) leaning on the fixture",
         metric="drift_deg", unit="deg over 60 s", speed_key="sim_s_per_wall_s",
         extra=("tip_slide_mm", "min_gap_mm", "rest_gap_table_mm", "rest_gap_wall_mm"),
         fit_ultisim=bolt_fit_ultisim, eval_ultisim=bolt_eval_ultisim, fit_mujoco=bolt_fit_mujoco,
         eval_mujoco=bolt_eval_mujoco, pack=bolt_pack, kind="analytic", world=True,
         gap_keys=("min_gap_mm", "rest_gap_table_mm", "rest_gap_wall_mm"),
         notes="analytic truth, not a measurement; split = lean angles past tip-over"),
]
