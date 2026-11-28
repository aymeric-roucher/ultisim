"""ultisuite cases of the baselines track. See ultisuite.py for the Case interface and the rules.

Fairness rules applied here:
  - "MuJoCo default": MuJoCo's own default solver settings; physical parameters (friction) fitted on the train
    split with the SAME search as ultisim.
  - "MuJoCo tuned": solver settings (timestep, integrator, cone, impratio, noslip, solref, solimp, condim) AND
    friction tuned on the train split by coordinate descent, then frozen for test and holdout.
  - ultisim: its own default solver settings, friction fitted on train with the same search.
"""
from __future__ import annotations

import functools
import json
import math
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Callable

import mujoco
import numpy as np

from ultisuite import Case, Split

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
    "impratio": [1.0, 10.0, 100.0],
    "noslip_iterations": [0, 5, 20],
    "solref": [(0.002, 1.0), (0.005, 1.0), (0.01, 1.0), (0.02, 1.0), (0.05, 1.0), (0.01, 0.5), (0.01, 2.0)],
    "solimp": [(0.9, 0.95, 0.001), (0.95, 0.99, 0.001), (0.99, 0.999, 0.0005), (0.8, 0.9, 0.002)],
    "condim": [3, 4, 6],
}


def ultisim_bin(mode: str, payload: str, options: dict) -> str:
    """Run the ultisim bench binary; options go as key=value args and the binary rejects unknown keys."""
    args = [str(BIN), mode] + [f"{k}={v}" for k, v in sorted(options.items())]
    return subprocess.check_output(args, input=payload, text=True)


# ----------------------------------------------------------------------------------------------------------
# Friction search shared by every simulator: coarse log grid, then two local refinements.
# ----------------------------------------------------------------------------------------------------------
MU_GRID = [0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.40, 0.60, 0.90, 1.35, 2.0, 3.0]


def fit_friction(score: Callable[[float, float], float], grid: list[float] = MU_GRID) -> dict:
    """Minimise score(mu_a, mu_b) over grid x grid, then refine twice with a 5x5 local grid in log space."""
    best = min(((score(a, b), a, b) for a in grid for b in grid))
    log_step = math.log(grid[1] / grid[0])
    for _ in range(2):
        log_step *= 0.5
        cands = [(best[1] * math.exp(i * log_step), best[2] * math.exp(j * log_step))
                 for i in (-2, -1, 0, 1, 2) for j in (-2, -1, 0, 1, 2)]
        best = min([best] + [(score(a, b), a, b) for a, b in cands if (a, b) != (best[1], best[2])])
    lo, hi = grid[0], grid[-1]
    return {"mu": [best[1], best[2]], "train_score": best[0],
            "on_boundary": [not (lo < best[1] < hi), not (lo < best[2] < hi)], "grid": [lo, hi]}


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
    """train: rep 0, contact points s in {0,.2,.4,.6,.8}; test: rep 1, s in {.1,.3,.5,.7,.9,1}; holdout: rep 2,
    test s values (never looked at while developing). Seeded sample, valid trajectories only."""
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

    return {"train": pick("rep=0000", train_s), "test": pick("rep=0001", test_s),
            "holdout": pick("rep=0002", test_s)}


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def push_errors(trials: list[dict], finals: list[tuple[float, float, float]]) -> dict:
    pos = [math.hypot(f[0] - t["obj_final"][0], f[1] - t["obj_final"][1]) * 1e3 for t, f in zip(trials, finals)]
    yaw = [abs(math.degrees(wrap_angle(f[2] - t["obj_final"][2]))) for t, f in zip(trials, finals)]
    pos_rmse = float(np.sqrt(np.mean(np.square(pos))))
    yaw_rmse = float(np.sqrt(np.mean(np.square(yaw))))
    return {"pos_rmse_mm": pos_rmse, "yaw_rmse_deg": yaw_rmse, "score": pos_rmse + 0.5 * yaw_rmse}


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


def push_run_mujoco_default(split: Split) -> dict:
    train = [push_trial(n) for n in split["train"]]
    fit = fit_friction(lambda a, b: push_mujoco(train, MJ_DEFAULT, a, b)["score"])
    res = evaluate_parts(split, lambda trs: push_mujoco(trs, MJ_DEFAULT, *fit["mu"]))
    res["fitted"] = {**fit, "settings": MJ_DEFAULT}
    return res


Scorer = Callable[[dict, float, float], dict]  # (settings, mu_a, mu_b) -> {"score": ..., speed_key: ...}


def guarded(scorer: Scorer) -> Scorer:
    """A setting that makes MuJoCo diverge scores +inf, so the tuner rejects it (it is logged, not hidden)."""
    def inner(s: dict, a: float, b: float) -> dict:
        try:
            return scorer(s, a, b)
        except FloatingPointError:
            return {"score": float("inf")}
    return inner


def tune_mujoco(scorer: Scorer, speed_key: str, mu0: list[float] | None, rounds: int = 2) -> dict:
    """Coordinate descent over MJ_TUNE_SPACE starting from MuJoCo defaults, on the train split only. When mu0 is
    given, friction is refit after every round with the shared search. Every setting tried is logged with its
    train score and speed, so speed can be compared at matched accuracy."""
    s = dict(MJ_DEFAULT)
    mu = mu0 if mu0 is not None else [0.0, 0.0]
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
            fit = fit_friction(lambda a, b: scorer(s, a, b)["score"])
            mu, best = fit["mu"], fit["train_score"]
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
    fit = tune_mujoco(guarded(lambda s, _a, _b: bolt_train_score(s, split["train"])), "sim_s_per_wall_s", None)
    res = bolt_parts(split, lambda a: bolt_mujoco_one(fit["settings"], a))
    res["fitted"] = fit
    return res


def bolt_make_split() -> Split:
    return {"train": [8.0], "test": [3.0, 20.0], "holdout": [5.0, 14.0]}


CASES: list[Case] = [
    Case(
        name="mit_push",
        source="MIT Push rect1 plywood, real ABB pushes (https://mcube.mit.edu/push-dataset/)",
        metric="pos_rmse_mm", unit="mm", score_key="score", speed_key="ctrl_steps_per_s",
        run_ultisim=push_run_ultisim, run_mujoco_default=push_run_mujoco_default,
        run_mujoco_tuned=push_run_mujoco_tuned,
        notes="final object pose error after replaying the recorded pusher path; friction fit on train",
    ),
    Case(
        name="leaning_bolt",
        source="analytic: Coulomb static equilibrium of the cell's M24x70 PLA bolt (mu 1.2) leaning on the fixture",
        metric="drift_deg", unit="deg over 60 s", speed_key="sim_s_per_wall_s",
        run_ultisim=bolt_run_ultisim, run_mujoco_default=bolt_run_mujoco_default,
        run_mujoco_tuned=bolt_run_mujoco_tuned, kind="analytic",
        notes="split = lean angles past tip-over; same hex-head + shank geometry in both simulators",
    ),
]
SPLIT_MAKERS: dict[str, Callable[[], Split]] = {"mit_push": push_make_split, "leaning_bolt": bolt_make_split}
