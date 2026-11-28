"""Reality Check real-episode replay: ultisim vs MuJoCo (organisers' rc_engine cell model) vs the REAL UR12e + 2F-140.

    cargo build --release --bin ultisim_bench
    env -u PYTHONPATH .venv/bin/python benchmarks/real_reality_check.py                  # full benchmark
    env -u PYTHONPATH .venv/bin/python benchmarks/real_reality_check.py --write-fixtures # MuJoCo truth for Rust tests

Writes benchmarks/results_real_reality_check.json and benchmarks/real_reality_check_splits.json.
Also an UltiBench regime (benchmarks/ultibench.py on main): load_reality_check_cell() and
eval_reality_check_cell(train, test) -> (ultisim points, MuJoCo points, fit info), split mapped from UltiBench's
regime 3 recordings (train = its first 25 bolt_to_tray recordings, the only data anything is fitted on).

Each real episode replays the measured arm joints (prescribed, 20 Hz, linear in between) and the real
gripper command (0 closed .. 1 open, zero-order hold) in
  (a) ultisim: UR12e kinematics (src/arm.rs), exact 2F-140 linkage and identified drive (src/gripper.rs),
      quasi-static friction hold (src/replay.rs);
  (b) MuJoCo default: rc_engine's robot_spec() and its gripper convention (ctrl = 255 (1 - cmd), opening =
      driver angle / 0.8), with the part as rc_engine builds it (_add_part, grey PLA);
  (c) MuJoCo tuned: same physics, command and opening mapped through the pad gap (datasheet stroke), the
      pads moved out by PAD_OUTSET as in ultisim, plus the transport delay and drive damping fitted on the
      train split.
The real data has no object poses or forces. ESTIMATED, not measured: the part identity per task (from the
rc_engine task files), the part pose (pad midpoint from FK at the real stop frame), the moment the table
stops supporting the part (fingertip 5 mm above its stop height), friction (ultisim mu 0.5) and grip force.
"""
from __future__ import annotations

import argparse
import functools
import json
import subprocess
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import mujoco
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "ultisim_bench"
FIXTURES = ROOT / "tests" / "fixtures"
# The Reality Check engine: $RC_ENGINE, else the contestant pack beside the ultisim checkout (any worktree depth).
ENGINE = (Path(os.environ["RC_ENGINE"]) if "RC_ENGINE" in os.environ else
          next(p / "reality-check-contestant-pack" for p in ROOT.parents
               if (p / "reality-check-contestant-pack").is_dir()) / "reality-check-practice" / "engine")
sys.path.insert(0, str(ENGINE))


def hardware(machine: str, jobs: int) -> dict:
    """Where the numbers come from: machine label, CPU model, cores, GPU (unused by the simulators here), load."""
    import platform
    import shutil
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        label = machine or f"{cpu} laptop"
    else:
        cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                    if ln.startswith("model name")), platform.processor())
        label = machine or f"Linux {cpu}"
    gpu = (subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
           if shutil.which("nvidia-smi") else "none")
    return {"machine": label, "cpu": cpu, "cpu_count": os.cpu_count(), "gpu_present": gpu,
            "simulators_run_on": "CPU", "case_processes": jobs, "load_average_start": list(os.getloadavg())}


from rc_engine import cell as CELL  # noqa: E402
from rc_engine import embodiment as E  # noqa: E402
from rc_engine.tasks.tabletop import KIT, PART_DENSITY, Spawn, TaskPart, _add_part  # noqa: E402

DATA = ROOT / "data" / "reality_check_real"
RESULTS = ROOT / "benchmarks" / "results_real_reality_check.json"
SPLITS = ROOT / "benchmarks" / "real_reality_check_splits.json"
CASE_NAME = "reality_check_gripper_replay"
FPS = 20.0
COUNT = 1.0 / 227.0  # the real opening register quantum (observed in the data)
STROKE = 0.140  # Robotiq 2F-140 datasheet stroke: register 1.0 = 140 mm pad gap
# src/gripper.rs PAD_OUTSET: the URDF pads sit this far inside Robotiq's drawing (128.67 mm open, not 140).
PAD_OUTSET = 0.0056668
# Part per task group (ASSUMED from rc_engine/assets/tasks: P1 tray bolt M30x100, P2 nut M30), with the
# grasped dimension and the collider point that sits between the pads. Width in metres.
# Both lie on the table as rc_engine spawns them: the bolt on a head flat, axis along the gripper's lateral
# axis; the nut flat, a flat normal along the closing axis. `rest_z`: body origin above the table.
PARTS = {
    "tray_bolt": dict(part="bolt_m30x100", width=0.030, ref=(-0.00935, 0.0, 0.0), rest_z=0.023, yaw_axis=0,
                      half_height=0.015),
    "nut": dict(part="nut_m30", width=0.046, ref=(0.0, 0.0, 0.0), rest_z=0.0128, yaw_axis=1, half_height=0.0128),
}
TABLE_Z = float(CELL.CELL["table_z_in_base"])  # table top in the UR base frame (scanned cell)
EXCLUDED_GROUPS = {
    "tray_small_part": "annotated washer_or_small_nut: part identity and size undocumented",
    "fixture_bolt": "bolt size undocumented (real stops at 39-50 mm fit no single kit bolt)",
    "tray_bolt_inconsistent": "a real stall more than 6 mm from the assumed 30 mm shank (e.g. gripped by the head)",
    "nut_inconsistent": "a real stall more than 6 mm from the assumed 46 mm across flats",
}
IDENTITY_TOL = 0.006  # m, real stall gap (datasheet map) vs the assumed grasp width
ARM_KV_OVER_KP = np.array(E.ARM_KV) / np.array(E.ARM_KP)
MJ_TRACKING_ERR: dict[int, float] = {}
WALL_MS: dict[tuple[str, int], float] = {}  # (simulator, episode) -> wall time of the last replay  # largest MuJoCo arm joint error vs the measured joints, rad
STOCK_SPLIT_DAMPING = 4.0  # 2f140.xml tendon "split" damping (checked in mj_model)
STOCK_PAD_Z = -0.0272203  # 2f140.xml pad_box1 pos z in the follower frame (checked in mj_model)
ULTISIM_MU = 0.5  # PLA on silicone, assumed
GRIP_FORCE_N = 46.0  # per pad at stall, rc_engine's value (real setting unknown)

ARM_BODY = "tool0"
GRIPPER_BASE = "gripper/base"
PADS = ("gripper/right_pad1", "gripper/left_pad1")


def robot_model() -> mujoco.MjModel:
    return E.robot_spec().compile()


def body_pose(d: mujoco.MjData, bid: int) -> tuple[np.ndarray, np.ndarray]:
    return d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()


ARM_LINK_BODIES = ("base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link",
                   "wrist_2_link", "wrist_3_link", "flange", "tool0", "gripper/base_mount", "gripper/base")


def write_link_fixture(n: int = 20, seed: int = 1) -> None:
    """MuJoCo world poses of every rigid arm body (base_link at the origin) for random joint vectors."""
    m = robot_model()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    ids = [m.body(b).id for b in ARM_LINK_BODIES]
    lines = []
    for _ in range(n):
        q = rng.uniform(-np.pi, np.pi, 6)
        d.qpos[:] = 0.0
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        row = list(q)
        for b in ids:
            p_b, r_b = body_pose(d, b)
            row += [*p_b, *r_b.ravel()]
        lines.append(" ".join(f"{v:.17g}" for v in row))
    (FIXTURES / "ur12e_links_mujoco.txt").write_text(
        f"# q[6] then per body ({' '.join(ARM_LINK_BODIES)}): pos[3] rot[9 row-major]\n" + "\n".join(lines) + "\n")


def write_fixtures(n_fk: int = 40, seed: int = 0) -> None:
    """MuJoCo forward kinematics, body Jacobian and settled 2F-140 linkage, as plain text for tests."""
    write_link_fixture()
    m = robot_model()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    tool, gbase = m.body(ARM_BODY).id, m.body(GRIPPER_BASE).id
    lines = []
    for _ in range(n_fk):
        q = rng.uniform(-np.pi, np.pi, 6)
        d.qpos[:] = 0.0
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jacp, jacr, tool)
        p_t, r_t = body_pose(d, tool)
        p_g, r_g = body_pose(d, gbase)
        row = [*q, *p_t, *r_t.ravel(), *p_g, *r_g.ravel(), *jacp[:, :6].ravel(), *jacr[:, :6].ravel()]
        lines.append(" ".join(f"{v:.17g}" for v in row))
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "ur12e_fk_mujoco.txt").write_text(
        "# q[6] tool0_pos[3] tool0_rot[9 row-major] gripper_base_pos[3] gripper_base_rot[9] jacp[3x6] jacr[3x6]\n"
        + "\n".join(lines) + "\n")

    # Linkage: zero gravity, drive to a set of commands, settle, read the driver angle and pad poses
    # in the gripper base frame. MuJoCo's loop closure is soft (solref 0.005): the stock spring-link
    # preload (stiffness 0.05, springref -25.62, about 1.3 N m) stretches it by up to ~1 mm, so the
    # preload is zeroed here to compare geometry, not compliance.
    m.opt.gravity[:] = 0.0
    for side in ("right", "left"):
        m.jnt_stiffness[m.joint(f"gripper/{side}_spring_link_joint").id] = 0.0
    act = m.actuator(E.GRIPPER_ACTUATOR).id
    jd = m.joint(E.GRIPPER_JOINT).id
    pads = [m.geom(p).id for p in PADS]
    glines = []
    for ctrl in np.linspace(0.0, 200.0, 11):
        mujoco.mj_resetData(m, d)
        d.ctrl[act] = ctrl
        for _ in range(4000):
            mujoco.mj_step(m, d)
        assert d.ncon == 0, f"pads touched at ctrl {ctrl}"
        p_g, r_g = body_pose(d, gbase)
        row = [float(d.qpos[m.jnt_qposadr[jd]])]
        for g in pads:
            p = r_g.T @ (d.geom_xpos[g] - p_g)
            r = r_g.T @ d.geom_xmat[g].reshape(3, 3)
            row += [*p, *r.ravel()]
        glines.append(" ".join(f"{v:.17g}" for v in row))
    (FIXTURES / "robotiq_2f140_linkage_mujoco.txt").write_text(
        "# driver_q right_pad_pos[3] right_pad_rot[9] left_pad_pos[3] left_pad_rot[9] (gripper base frame, MuJoCo settled)\n"
        + "\n".join(glines) + "\n")
    print(f"wrote {FIXTURES}")


# ----------------------------------------------------------------------------- real data

@dataclass
class Event:
    """The real gripper stalled on a part at `stop` and held its register until `end` (open onset)."""
    stop: int
    end: int
    plateau: float
    held: bool  # never collapsed toward closed-on-nothing before reopening
    release_cmd: int  # first frame the command asks to open past the stall (held is judged here)


@dataclass
class Episode:
    idx: int
    group: str
    q: np.ndarray  # (N, 6) measured joints
    opening: np.ndarray  # (N,) measured register
    cmd: np.ndarray  # (N,) gripper command
    events: list[Event] = field(default_factory=list)


def detect_events(g: np.ndarray, c: np.ndarray) -> list[Event]:
    out, k, n = [], 1, len(g)
    while k < n - 3:
        stalled = (c[k] < g[k] - 0.02 and g[k] > 0.05 and g[k - 1] - g[k] > 0.5 * COUNT
                   and all(abs(g[k + j] - g[k]) <= 1.5 * COUNT for j in (1, 2, 3)))
        if not stalled:
            k += 1
            continue
        j = k
        while j < n - 1 and g[j + 1] <= g[k] + 1.5 * COUNT:
            j += 1
        seg = g[k:j + 1]
        plateau = float(np.median(seg))
        release = next((r for r in range(k, j + 1) if c[r] > plateau + 0.01), j)
        out.append(Event(k, j + 1, plateau, bool(seg.min() > 0.05), release))
        k = j + 1
    return out


def group_of(prov: dict, ann: dict) -> str:
    obj, task = ann["observed_object"], prov["task_id"]
    if task == "bolt_to_tray":
        return "tray_bolt" if obj == "bolt" else "tray_small_part"
    return "nut" if task == "nut_to_fixture" else "fixture_bolt"


@functools.cache
def load_episodes() -> dict[int, Episode]:
    tables = [pq.read_table(f) for f in sorted((DATA / "data" / "chunk-000").glob("*.parquet"))]
    ep = np.concatenate([np.asarray(t["episode_index"]) for t in tables])
    st = np.concatenate([np.stack(np.asarray(t["observation.state"])) for t in tables]).astype(float)
    ac = np.concatenate([np.stack(np.asarray(t["action"])) for t in tables]).astype(float)
    frame = np.concatenate([np.asarray(t["frame_index"]) for t in tables])
    prov = {p["episode_index"]: p for p in json.loads((DATA / "conversion_provenance.json").read_text())}
    ann = {}
    for task in ("bolt_to_tray", "bolt_to_fixture", "nut_to_fixture"):
        for r in json.loads((DATA / "annotations" / "tasks" / f"{task}.json").read_text())["recordings"]:
            ann[r["path"]] = r
    out = {}
    for e in np.unique(ep):
        m = ep == e
        order = np.argsort(frame[m])
        assert np.all(np.diff(frame[m][order]) == 1), f"episode {e}: frames not contiguous"
        g, c = st[m][order, 6], ac[m][order, 6]
        p = prov[int(e)]
        group, events = group_of(p, ann[p["source_path"]]), detect_events(g, c)
        if group in PARTS and any(abs(ev.plateau * STROKE - PARTS[group]["width"]) > IDENTITY_TOL for ev in events):
            group += "_inconsistent"
        out[int(e)] = Episode(int(e), group, st[m][order, :6], g, c, events)
    return out


def pad_tip_min_above_table_mm() -> float:
    """Lowest pad tip (pad box end along the approach) above the scanned table over every episode, every
    second frame, with the linkage at the real gap: a check of FK + tool chain + table height (should be >= 0)."""
    lowest = float("inf")
    for e in load_episodes().values():
        for k in range(0, len(e.q), 2):
            pos, rot = gripper_base_world(e.q[k])
            mid = linkage_at_gap(round(max(e.opening[k] * STROKE, 0.0) * 1e5))
            lowest = min(lowest, float((pos + rot @ (mid + [0.0, 0.0, 0.0325]))[2] - TABLE_Z))
    return lowest * 1e3


def ultibench_split(n_train: int = 25) -> tuple[list[str], list[str]]:
    """UltiBench regime 3 (benchmarks/ultibench.py on main): bolt_to_tray JSON recordings over 1 KB whose
    command and measured opening both span 0.2, sorted; train = the first n_train (25: main f796890), test = all the
    others."""
    names = []
    for f in sorted(f for f in (DATA / "bolt_to_tray").glob("*.json") if f.stat().st_size > 1024):
        steps = json.loads(f.read_text())["steps"]
        cmd = np.array([st["gripper_command"] for st in steps], float)
        meas = np.array([st["proprio"]["gripper"] for st in steps], float)
        if cmd.max() - cmd.min() >= 0.2 and meas.max() - meas.min() >= 0.2:
            names.append(f.name)
    return names[:n_train], names[n_train:]


def recording_spans() -> dict[int, tuple[str, float, float]]:
    """Episode -> (source recording name, start, end) in epoch seconds, from the conversion provenance."""
    out = {}
    for p in json.loads((DATA / "conversion_provenance.json").read_text()):
        name = Path(p["source_path"]).name
        if p["source_kind"] == "json":  # native 20 Hz; the raw file itself can be empty (episode 8)
            t0 = datetime.fromisoformat(p["resampling"]["source_start_utc"]).timestamp()
            out[p["episode_index"]] = (name, t0, t0 + (p["frames"] + 1) / FPS)
        else:
            r = p["resampling"]
            out[p["episode_index"]] = (name, r["source_start_epoch_s"], r["source_end_epoch_s"])
    return out


def make_split(n_train: int = 25) -> dict[str, list[int]]:
    """train: episodes of UltiBench's 25 train recordings (the only ones anything is fitted on); test:
    episodes of UltiBench's test recordings; holdout: the rest (policy-rollout MCAPs and JSONs UltiBench
    skips), minus any whose time span overlaps a train recording. Restricted to the PARTS groups."""
    ub_train, ub_test = ultibench_split(n_train)
    spans = recording_spans()
    eps = load_episodes()
    ids = sorted(i for i, e in eps.items() if e.group in PARTS)
    train = [i for i in ids if spans[i][0] in ub_train]
    test = [i for i in ids if spans[i][0] in ub_test]
    train_spans = [spans[i][1:] for i in spans if spans[i][0] in ub_train]
    overlaps = {i for i in ids if any(spans[i][1] < b and a < spans[i][2] for a, b in train_spans)}
    holdout = [i for i in ids if i not in train and i not in test and i not in overlaps]
    assert not set(train) & set(test) and not set(holdout) & (set(train) | set(test))
    assert not {spans[i][0] for i in train} & set(ub_test), "an UltiBench test recording leaked into train"
    return {"train": train, "test": test, "holdout": holdout}


# ----------------------------------------------------------------------------- shared estimates

@functools.cache
def linkage_at_gap(gap_mm_x100: int) -> np.ndarray:
    """ultisim 2F-140 pad midpoint (gripper base frame) at a gap given in 0.01 mm units."""
    out = subprocess.run([str(BIN), "linkage"], input=f"{gap_mm_x100 * 1e-5}\n", text=True,
                         capture_output=True, check=True).stdout.split()
    return np.array([float(v) for v in out[1:4]])


@functools.cache
def fk_model() -> tuple[mujoco.MjModel, mujoco.MjData]:
    m = robot_model()
    return m, mujoco.MjData(m)


def gripper_base_world(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """UR base frame pose of the gripper `base` body (MuJoCo FK; equals src/arm.rs to 1e-15 m)."""
    m, d = fk_model()
    d.qpos[:] = 0.0
    d.qpos[:6] = q
    mujoco.mj_kinematics(m, d)
    return body_pose(d, m.body(GRIPPER_BASE).id)


@dataclass
class Placement:
    """ESTIMATED from the real trace: where the part was and when the table stopped carrying it."""
    width: np.ndarray  # (N,) part width between the pads, 0 = no part
    part_pos: np.ndarray  # (N, 3) part reference point (on the table under the real pad midpoint at the stall)
    supported: np.ndarray  # (N,) bool
    pose: list[tuple[np.ndarray, np.ndarray, int, int]]  # per event: (body pos, rot, window start, window end)
    centre_above_table_mm: list[float]  # the real pad midpoint at the stall, above the table top


def placement(e: Episode) -> Placement:
    n = len(e.opening)
    width, supported, part_pos = np.zeros(n), np.zeros(n, bool), np.zeros((n, 3))
    poses, heights = [], []
    if e.group not in PARTS:
        return Placement(width, part_pos, supported, poses, heights)
    spec = PARTS[e.group]
    start = 0
    for ev in e.events:
        # The part stays until the real gripper has opened 5 mm past the stall (released into the goal).
        end = next((k for k in range(ev.end, n) if e.opening[k] > ev.plateau + 0.005 / STROKE), n)
        pos_g, rot_g = gripper_base_world(e.q[ev.stop])
        mid = pos_g + rot_g @ linkage_at_gap(round(ev.plateau * STROKE * 1e5))
        axis = rot_g[:, spec["yaw_axis"]]
        yaw = float(np.arctan2(axis[1], axis[0]))
        rot = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
        pos = np.array([*mid[:2], TABLE_Z + spec["rest_z"]]) - rot @ np.asarray(spec["ref"])
        ref_world = pos + rot @ np.asarray(spec["ref"])
        z_stop = mid[2]
        lift = next((k for k in range(ev.stop, ev.end)
                     if (gripper_base_world(e.q[k])[0] + gripper_base_world(e.q[k])[1]
                         @ linkage_at_gap(round(ev.plateau * STROKE * 1e5)))[2] > z_stop + 0.005), ev.end)
        width[start:end] = spec["width"]
        part_pos[start:end] = ref_world
        supported[start:lift] = True
        poses.append((pos, rot, start, end))
        heights.append(float((mid[2] - TABLE_Z) * 1e3))
        start = end
    return Placement(width, part_pos, supported, poses, heights)


@functools.cache
def placements() -> dict[int, Placement]:
    return {i: placement(e) for i, e in load_episodes().items() if e.group in PARTS}


def part_mass(group: str) -> float:
    return float(KIT[PARTS[group]["part"]].volume * PART_DENSITY)


# ----------------------------------------------------------------------------- metrics

def crossing(x: np.ndarray, start: int, level: float, below: bool) -> float:
    """First time (s, linear interpolation) at or after frame `start` where x crosses `level`."""
    for k in range(max(start, 1), len(x)):
        a, b = x[k - 1], x[k]
        hit = b <= level if below else b >= level
        if hit:
            prev_ok = a > level if below else a < level
            t = (k - 1) + ((a - level) / (a - b) if prev_ok and a != b else 1.0)
            return t / FPS
    return float("nan")


def episode_metrics(e: Episode, sim: np.ndarray, held: list[bool]) -> dict:
    """Against the real trace. `held[i]`: the sim still holds event i's part at the real open onset."""
    out = {"sq_err": float(np.sum((sim - e.opening) ** 2)), "n": len(sim),
           "stop_err": [], "close_err": [], "open_err": [], "held_agree": []}
    for i, ev in enumerate(e.events):
        p_sim = float(np.median(sim[ev.stop + 2:ev.end])) if ev.end - ev.stop > 3 else float(sim[ev.stop])
        out["stop_err"].append(p_sim - ev.plateau)
        s0 = max((k for k in range(ev.stop) if e.opening[k] >= ev.plateau + 0.1), default=0)
        t_real = crossing(e.opening, s0, ev.plateau + 0.01, True)
        t_sim = crossing(sim, s0, p_sim + 0.01, True)
        out["close_err"].append(t_sim - t_real)
        t_real = crossing(e.opening, ev.stop + 1, ev.plateau + 0.02, False)
        t_sim = crossing(sim, ev.stop + 1, p_sim + 0.02, False)
        out["open_err"].append(t_sim - t_real)
        out["held_agree"].append(bool(held[i] == ev.held))
    return out


def aggregate(per: dict[int, dict]) -> dict:
    sq = sum(v["sq_err"] for v in per.values())
    n = sum(v["n"] for v in per.values())
    flat = {k: [x for v in per.values() for x in v[k]] for k in ("stop_err", "close_err", "open_err", "held_agree")}
    stop = np.abs(np.array(flat["stop_err"])) * STROKE * 1e3
    close, opn = (np.array(flat[k]) * 1e3 for k in ("close_err", "open_err"))
    return {
        "opening_rmse": float(np.sqrt(sq / n)),
        "opening_rmse_mm": float(np.sqrt(sq / n) * STROKE * 1e3),
        "stop_width_mae_mm": float(stop.mean()),
        "stop_width_bias_mm": float(np.mean(flat["stop_err"]) * STROKE * 1e3),
        "close_timing_mae_ms": float(np.nanmean(np.abs(close))),
        "open_timing_mae_ms": float(np.nanmean(np.abs(opn))),
        "timing_missing": int(np.isnan(close).sum() + np.isnan(opn).sum()),
        "grasp_held_agreement": float(np.mean(flat["held_agree"])),
        "n_episodes": len(per), "n_frames": n, "n_grasps": len(flat["held_agree"]),
    }


# ----------------------------------------------------------------------------- ultisim

ULTI_KEYS = ("delay_s", "v_close", "v_open", "accel", "squeeze_m")
ULTI_DEFAULT = dict(delay_s=0.05, v_close=0.10, v_open=0.10, accel=2.0, squeeze_m=0.002)


def run_ultisim(ids: list[int], prm: dict, substeps: int = 50) -> dict[int, tuple[np.ndarray, list[bool]]]:
    eps, pls = load_episodes(), placements()
    lines = []
    for i in ids:
        e, pl = eps[i], pls[i]
        n = len(e.opening)
        head = [prm["delay_s"], prm["v_close"], prm["v_open"], prm["accel"], STROKE, prm["squeeze_m"],
                GRIP_FORCE_N, part_mass(e.group), ULTISIM_MU, PARTS[e.group]["half_height"], substeps,
                e.opening[0], 0, n]
        body = np.column_stack([e.q, e.cmd, pl.width, pl.part_pos, pl.supported.astype(float)]).ravel()
        lines.append(" ".join(f"{v:.9g}" for v in [*head, *body]))
    out = subprocess.run([str(BIN), "real_replay"], input="\n".join(lines) + "\n", text=True,
                         capture_output=True, check=True).stdout.strip().split("\n")
    res = {}
    for i, line in zip(ids, out):
        v = np.array(line.split(), float)
        n = len(eps[i].opening)
        WALL_MS[("ultisim", i)] = float(v[0])
        opening, held = v[1:n + 1], v[n + 1:2 * n + 1] > 0.5
        res[i] = (opening, [bool(held[ev.release_cmd]) for ev in eps[i].events])
    return res


def score(ids: list[int], runs: dict[int, tuple[np.ndarray, list[bool]]]) -> dict:
    eps = load_episodes()
    return aggregate({i: episode_metrics(eps[i], *runs[i]) for i in ids})


def fit_ultisim(train: list[int]) -> dict:
    """Coordinate search on train opening RMSE (register), then the squeeze on train stop error."""
    grids = dict(delay_s=np.arange(0.0, 0.201, 0.025), v_close=np.arange(0.06, 0.201, 0.01),
                 v_open=np.arange(0.06, 0.201, 0.01), accel=np.array([0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0]),
                 squeeze_m=np.arange(0.0, 0.0061, 0.0005))
    prm = dict(ULTI_DEFAULT)
    best = score(train, run_ultisim(train, prm, 20))["opening_rmse"]
    for _ in range(3):
        for k in ULTI_KEYS:
            for v in grids[k]:
                trial = {**prm, k: float(v)}
                r = score(train, run_ultisim(train, trial, 20))["opening_rmse"]
                if r < best - 1e-9:
                    best, prm = r, trial
    return prm


# ----------------------------------------------------------------------------- ultisim World (coupled)

PART_MESH = {"tray_bolt": "bolt_m30x100.obj", "nut": "nut_m30.obj"}
WORLD_SUBSTEPS = 10
WORLD_PART_SPACING = 0.004
# Pad elastomer Young's modulus (Pa), fitted on train stop error. A first episode at 3 MPa stalled 2.2 mm inside the
# real stop (26.1 vs 28.4 mm), so the grid starts there and goes stiffer.
WORLD_PAD_E_GRID = (3.0e6, 10.0e6, 30.0e6)
WORLD_OPTS: list[str] = []  # key=value World solver options passed to the binary


def world_line(i: int, prm: dict, pad_e: float) -> str:
    e, pl = load_episodes()[i], placements()[i]
    wins = []
    for pos, rot, start, end in pl.pose:
        wins += [start, end, *pos, float(np.arctan2(rot[1, 0], rot[0, 0]))]
    head = [prm["delay_s"], prm["v_close"], prm["v_open"], prm["accel"], STROKE, GRIP_FORCE_N, pad_e, ULTISIM_MU,
            TABLE_Z, PART_DENSITY, WORLD_PART_SPACING, WORLD_SUBSTEPS, e.opening[0], len(pl.pose), len(e.opening)]
    body = np.column_stack([e.q, e.cmd, pl.width]).ravel()
    return " ".join([PART_MESH[e.group], *(f"{v:.9g}" for v in [*head, *wins, *body])])


def run_world_one(i: int, prm: dict, pad_e: float) -> tuple[int, str]:
    out = subprocess.run([str(BIN), "real_replay_world", *WORLD_OPTS], input=world_line(i, prm, pad_e) + "\n", text=True,
                         capture_output=True, check=True).stdout.strip()
    return i, out


WORLD_STATS: dict[int, dict] = {}


def run_ultisim_world(ids: list[int], prm: dict, pad_e: float, jobs: int) -> dict[int, tuple[np.ndarray, list[bool]]]:
    """One process per episode, `jobs` in parallel (episodes are independent forks of the same setup)."""
    from concurrent.futures import ThreadPoolExecutor
    eps = load_episodes()
    with ThreadPoolExecutor(jobs) as ex:
        outs = dict(ex.map(lambda i: run_world_one(i, prm, pad_e), ids))
    res = {}
    for i in ids:
        v = np.array(outs[i].split(), float)
        n = len(eps[i].opening)
        WALL_MS[("ultisim_world", i)] = float(v[0])
        WORLD_STATS[i] = {"world_s": float(v[1]), "world_frames": int(v[2]), "world_steps": int(v[3]), "frames": n}
        opening, held = v[4:n + 4], v[n + 4:2 * n + 4] > 0.5
        res[i] = (opening, [bool(held[ev.release_cmd]) for ev in eps[i].events])
    return res


def fit_world(train: list[int], prm: dict, jobs: int) -> tuple[float, dict]:
    """Pad modulus on train stop-width error, drive parameters fixed at the ultisim drive fit (train)."""
    scores = {}
    for pad_e in WORLD_PAD_E_GRID:
        scores[pad_e] = score(train, run_ultisim_world(train, prm, pad_e, jobs))["stop_width_mae_mm"]
        print(f"world fit pad_e {pad_e:.1e}: train stop MAE {scores[pad_e]:.3f} mm", flush=True)
    return min(scores, key=scores.get), scores


def world_main(jobs: int, only: list[int] | None, machine: str, fit_n: int) -> None:
    hw = hardware(machine, jobs)
    split = make_split()
    prm = fitted_ultisim(tuple(split["train"]))
    if only:
        t0 = time.perf_counter()
        runs = run_ultisim_world(only, prm, WORLD_PAD_E_GRID[1], jobs)
        for i in only:
            print(i, WORLD_STATS[i], score([i], {i: runs[i]}), "ultisim old:", score([i], run_ultisim([i], prm)), flush=True)
        print(f"wall {time.perf_counter() - t0:.1f} s")
        return
    # Each World episode costs minutes of CPU (contact-rich implicit steps); the pad fit may use the first fit_n
    # train episodes only (the drive parameters are fitted on all of train by the legacy model's fit).
    fit_ids = split["train"][:fit_n] if fit_n > 0 else split["train"]
    pad_e, fit_scores = fit_world(fit_ids, prm, jobs)
    out = {"hardware": hw, "fitted": {**prm, "pad_e": pad_e}, "fit_train_stop_mae_mm": {f"{k:.1e}": v for k, v in fit_scores.items()},
           "pad_fit_episodes": fit_ids, "substeps_per_frame": WORLD_SUBSTEPS, "part_spacing_m": WORLD_PART_SPACING, "solver_options": WORLD_OPTS}
    for part in ("test", "holdout"):
        t0 = time.perf_counter()
        out[part] = score(split[part], run_ultisim_world(split[part], prm, pad_e, jobs))
        out[part]["wall_s"] = time.perf_counter() - t0
        out[part]["world_stats"] = {str(i): WORLD_STATS[i] for i in split[part]}
        print("ultisim_world", part, json.dumps({k: v for k, v in out[part].items() if k != "world_stats"}), flush=True)
    hw["load_average_end"] = list(os.getloadavg())
    report = json.loads(RESULTS.read_text())
    report["results"]["ultisim_world"] = out
    RESULTS.write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote {RESULTS}")


# ----------------------------------------------------------------------------- MuJoCo

@functools.cache
def mj_model(group: str) -> mujoco.MjModel:
    spec = E.robot_spec()
    _add_part(spec, TaskPart("obj", KIT[PARTS[group]["part"]], Spawn(xy=(0.0, 0.0))), z=0.5)
    # The real table top (rc_engine's table friction); the part rests on it until the pads lift it.
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0.0, 0.0, TABLE_Z],
                            size=[2.0, 2.0, 0.01], friction=[1.1, 0.005, 0.0001])
    m = spec.compile()
    assert m.tendon_damping[m.tendon("gripper/split").id] == STOCK_SPLIT_DAMPING
    assert all(m.geom_pos[m.geom(p).id, 2] == STOCK_PAD_Z for p in PADS)
    return m


@functools.cache
def ctrl_for_gap_table() -> tuple[np.ndarray, np.ndarray]:
    """Tuned mapping: register -> target pad gap (datasheet stroke) -> driver angle (exact linkage) -> ctrl."""
    regs = np.linspace(0.0, 1.0, 101)
    txt = "\n".join(f"{r * STROKE}" for r in regs) + "\n"
    out = subprocess.run([str(BIN), "linkage"], input=txt, text=True, capture_output=True, check=True).stdout
    drivers = np.array([float(line.split()[0]) for line in out.strip().split("\n")])
    return regs, 255.0 * (-drivers) / 0.8


def run_mujoco(i: int, tuned: dict | None) -> tuple[np.ndarray, list[bool]]:
    """Replay one episode in rc_engine's MuJoCo cell. tuned=None: stock convention; else {delay_s, damping}."""
    e, pl = load_episodes()[i], placements()[i]
    m = mj_model(e.group)
    m.tendon_damping[m.tendon("gripper/split").id] = STOCK_SPLIT_DAMPING if tuned is None else tuned["damping"]
    pads = [m.geom(p).id for p in PADS]
    m.geom_pos[pads, 2] = STOCK_PAD_Z + (0.0 if tuned is None else PAD_OUTSET)  # local z: outward normal
    d = mujoco.MjData(m)
    sub = int(round(1.0 / FPS / m.opt.timestep))
    act = m.actuator(E.GRIPPER_ACTUATOR).id
    qadr = int(m.jnt_qposadr[m.joint(E.GRIPPER_JOINT).id])
    padr = int(m.jnt_qposadr[m.joint("part_obj_free").id])
    vadr = int(m.jnt_dofadr[m.joint("part_obj_free").id])
    pbody = m.body("part_obj").id
    regs, ctrls = ctrl_for_gap_table()
    delay = 0.0 if tuned is None else tuned["delay_s"]

    def ctrl_of(cmd: float) -> float:
        return 255.0 * (1.0 - cmd) if tuned is None else float(np.interp(cmd, regs, ctrls))

    def gap() -> float:
        r, l = d.geom_xpos[pads[0]], d.geom_xpos[pads[1]]
        nrm = d.geom_xmat[pads[0]].reshape(3, 3)[:, 2]
        return float((r - l) @ nrm - 0.0075)

    def reading() -> float:
        if tuned is None:
            return float(np.clip((d.qpos[qadr] + 0.8) / 0.8, 0.0, 1.0))
        return gap() / STROKE

    def put(pos: np.ndarray, rot: np.ndarray) -> None:
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, rot.ravel())
        d.qpos[padr:padr + 3] = pos
        d.qpos[padr + 3:padr + 7] = quat
        d.qvel[vadr:vadr + 6] = 0.0

    def window_start(k: int) -> tuple[np.ndarray, np.ndarray] | None:
        return next(((pos, rot) for pos, rot, s, _ in pl.pose if s == k), None)

    def pinched() -> bool:
        touching = set()
        for c in d.contact[:d.ncon]:
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if m.geom_bodyid[a] == pbody and b in pads:
                    touching.add(b)
        return len(touching) == 2

    t_start = time.perf_counter()
    n = len(e.opening)
    parked = (np.array([5.0, 5.0, TABLE_Z + 0.1]), np.eye(3))  # off the table's reach of the arm
    put(*(window_start(0) or parked))
    d.qpos[:6] = e.q[0]
    # Start at the real initial opening: settle the drive at that command with the arm held.
    d.ctrl[act] = ctrl_of(float(e.opening[0]))
    d.ctrl[:6] = e.q[0]
    for _ in range(400):
        mujoco.mj_step(m, d)
    readings, held_at = np.zeros(n), {}
    track_err = 0.0
    for k in range(n):
        if k > 0 and (start := window_start(k)) is not None:
            put(*start)  # the next grasp: the part is back where the real stall says it was
        q0, q1 = e.q[k], e.q[min(k + 1, n - 1)]
        for s in range(sub):
            a = s / sub
            t = (k + a) / FPS - delay
            ki = 0 if t <= 0 else min(int(t * FPS), n - 1)
            d.ctrl[act] = ctrl_of(float(e.cmd[ki]))
            # The arm follows the measured joints through rc_engine's own servo (PD + velocity feed-forward,
            # embodiment.py gains), as the scoring sim drives it. Overwriting qpos instead breaks MuJoCo's
            # contact solve at the pads (a pinched part is launched; checked in tmp diagnostics).
            d.ctrl[:6] = q0 + a * (q1 - q0) + ARM_KV_OVER_KP * (q1 - q0) * FPS
            mujoco.mj_step(m, d)
        track_err = max(track_err, float(np.abs(d.qpos[:6] - q1).max()))
        readings[k] = reading()
        held_at[k] = pinched()
    MJ_TRACKING_ERR[i] = track_err
    WALL_MS[("mujoco", i)] = (time.perf_counter() - t_start) * 1e3
    return readings, [held_at[ev.release_cmd] for ev in e.events]


def run_mujoco_set(ids: list[int], tuned: dict | None) -> dict[int, tuple[np.ndarray, list[bool]]]:
    return {i: run_mujoco(i, tuned) for i in ids}


def fit_mujoco(train: list[int]) -> dict:
    best, prm = float("inf"), {}
    for damping in (4.0, 6.0, 8.0, 11.0, 15.0):
        for delay in (0.0, 0.05, 0.1, 0.15):
            trial = dict(delay_s=delay, damping=damping)
            r = score(train, run_mujoco_set(train, trial))["opening_rmse"]
            print(f"  mujoco tuned trial {trial}: train rmse {r:.4f}", flush=True)
            if r < best:
                best, prm = r, trial
    return prm


def mujoco_stock_loop_violation_mm() -> float:
    """Largest connect-constraint violation in the stock rc_engine gripper, settled open to closed (no load)."""
    m = robot_model()
    m.opt.gravity[:] = 0.0
    d = mujoco.MjData(m)
    act = m.actuator(E.GRIPPER_ACTUATOR).id
    worst = 0.0
    for ctrl in np.linspace(0.0, 200.0, 11):
        mujoco.mj_resetData(m, d)
        d.ctrl[act] = ctrl
        for _ in range(4000):
            mujoco.mj_step(m, d)
        for j in range(m.neq):
            if m.eq_type[j] == mujoco.mjtEq.mjEQ_CONNECT:
                b1, b2 = m.eq_obj1id[j], m.eq_obj2id[j]
                p1 = d.xpos[b1] + d.xmat[b1].reshape(3, 3) @ m.eq_data[j, 0:3]
                p2 = d.xpos[b2] + d.xmat[b2].reshape(3, 3) @ m.eq_data[j, 3:6]
                worst = max(worst, float(np.linalg.norm(p1 - p2)))
    return worst * 1e3


# ----------------------------------------------------------------------------- entry points

@functools.cache
def fitted_ultisim(train: tuple[int, ...]) -> dict:
    return fit_ultisim(list(train))


@functools.cache
def fitted_mujoco(train: tuple[int, ...]) -> dict:
    return fit_mujoco(list(train))


def evaluate(split: dict[str, list[int]], runner) -> dict:
    return {part: score(split[part], runner(split[part])) for part in ("train", "test", "holdout")}


def ultisim_case(split: dict[str, list[int]], options: dict) -> dict:
    assert not options, f"real_reality_check ultisim runner takes no options, got {options}"
    prm = fitted_ultisim(tuple(split["train"]))
    out = evaluate(split, lambda ids: run_ultisim(ids, prm))
    out["fitted"] = prm
    return out


def mujoco_default_case(split: dict[str, list[int]]) -> dict:
    return evaluate(split, lambda ids: run_mujoco_set(ids, None))


def mujoco_tuned_case(split: dict[str, list[int]]) -> dict:
    prm = fitted_mujoco(tuple(split["train"]))
    out = evaluate(split, lambda ids: run_mujoco_set(ids, prm))
    out["fitted"] = prm
    return out


# ----------------------------------------------------------------------------- UltiBench plug-in

UB_CATEGORY = "rc_cell_replay"


def ultibench_similarity_pct(pred: np.ndarray, real: np.ndarray) -> float:
    """UltiBench regime 3's trajectory score: 100 (1 - rmse / max(rms excursion from the start, 0.15))."""
    rmse = float(np.sqrt(np.mean((pred - real) ** 2)))
    ref = float(np.sqrt(np.mean((real - real[0]) ** 2)))
    return 100.0 * max(0.0, 1.0 - rmse / max(ref, 0.15))


def ultibench_points(sim: str, ids: list[int], runs: dict[int, tuple[np.ndarray, list[bool]]]) -> list[dict]:
    eps, spans = load_episodes(), recording_spans()
    pts = []
    for i in ids:
        e, (opening, held) = eps[i], runs[i]
        mt = episode_metrics(e, opening, held)
        pts.append({
            "category": UB_CATEGORY, "id": spans[i][0], "episode_index": i, "group": e.group,
            "wall_ms": WALL_MS[(sim, i)], "similarity_pct": ultibench_similarity_pct(opening, e.opening),
            "opening_rmse_mm": float(np.sqrt(mt["sq_err"] / mt["n"]) * STROKE * 1e3),
            "stop_err_mm": [x * STROKE * 1e3 for x in mt["stop_err"]],
            "close_err_ms": [x * 1e3 for x in mt["close_err"]], "open_err_ms": [x * 1e3 for x in mt["open_err"]],
            "grasp_held_agree": mt["held_agree"],
        })
    return pts


def load_reality_check_cell() -> tuple[list[int], list[int]]:
    """UltiBench-style loader: (train, test) parquet episode ids, mapped from UltiBench's recording split."""
    split = make_split()
    return split["train"], split["test"]


def eval_reality_check_cell(train: list[int], test: list[int]) -> tuple[list[dict], list[dict], dict]:
    """UltiBench regime: full cell replay (measured arm, real gripper command, part on the scanned table).
    Fits on `train` only. MuJoCo points are the tuned rc_engine cell (delay and drive damping fitted on train);
    the stock convention's test numbers are in the fit dict."""
    prm = fitted_ultisim(tuple(train))
    mj = fitted_mujoco(tuple(train))
    ul_pts = ultibench_points("ultisim", test, run_ultisim(test, prm))
    mj_pts = ultibench_points("mujoco", test, run_mujoco_set(test, mj))
    stock = score(test, run_mujoco_set(test, None))
    return ul_pts, mj_pts, {"ultisim_params": prm, "mujoco_params": mj, "mujoco_stock_test": stock}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-fixtures", action="store_true")
    ap.add_argument("--world", action="store_true", help="add the coupled World replay to the existing results")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", type=int, nargs="*", help="--world on these episodes only, print and write nothing")
    ap.add_argument("--world-fit-n", type=int, default=0, help="--world: fit the pad modulus on the first N train episodes (0 = all)")
    ap.add_argument("--machine", default="", help="hardware label for the results, e.g. 'Modal A10G' (default: detected)")
    args = ap.parse_args()
    if args.write_fixtures:
        write_fixtures()
        return
    if args.world:
        world_main(args.jobs, args.only, args.machine, args.world_fit_n)
        return
    assert BIN.is_file(), f"build first: cargo build --release --bin ultisim_bench ({BIN})"
    hw = hardware(args.machine, 1)
    eps = load_episodes()
    split = make_split()
    SPLITS.write_text(json.dumps({CASE_NAME: split}, indent=1) + "\n")
    print(f"split sizes: { {k: len(v) for k, v in split.items()} }", flush=True)
    ub_train, ub_test = ultibench_split()
    results = {}
    for name, fn in (("ultisim", lambda: ultisim_case(split, {})), ("mujoco_default", lambda: mujoco_default_case(split)),
                     ("mujoco_tuned", lambda: mujoco_tuned_case(split))):
        t0 = time.perf_counter()
        results[name] = fn()
        results[name]["wall_s_fit_and_eval"] = time.perf_counter() - t0
        print(name, "fitted", results[name].get("fitted"), flush=True)
    ul_pts, mj_pts, _ = eval_reality_check_cell(split["train"], split["test"])
    ultibench = {sim: {"mean_similarity_pct": float(np.mean([p["similarity_pct"] for p in pts])),
                       "median_wall_ms": float(np.median([p["wall_ms"] for p in pts])), "points": pts}
                 for sim, pts in (("ultisim", ul_pts), ("mujoco_tuned", mj_pts))}
    pls = placements()
    heights = {g: [h for i, p in pls.items() if eps[i].group == g for h in p.centre_above_table_mm] for g in PARTS}
    report = {
        "hardware": {**hw, "load_average_end": list(os.getloadavg())},
        "case": CASE_NAME,
        "split": split,
        "split_rule": "train = episodes of UltiBench regime 3's 25 train recordings; test = its test recordings; "
                      "holdout = remaining episodes (policy MCAPs, JSONs UltiBench skips) not overlapping train in time",
        "ultibench_recordings": {"train": ub_train, "test": ub_test},
        "results": results,
        "ultibench_regime": ultibench,
        "estimated_not_measured": [
            "part identity per task group (rc_engine task files: tray bolt M30x100 shank 30 mm, nut M30 across flats 46 mm)",
            "part pose: pad midpoint from forward kinematics at the real stop frame",
            "table support: until the fingertip rises 5 mm above its stop height",
            "register to pad gap: linear, Robotiq 2F-140 datasheet stroke 140 mm",
            f"ultisim friction mu {ULTISIM_MU} and grip force {GRIP_FORCE_N} N per pad (not identifiable from this data)",
        ],
        "measured": ["arm joints (prescribed)", "gripper command", "gripper opening register (ground truth)"],
        "excluded_groups": {g: {"reason": r, "episodes": sorted(i for i, e in eps.items() if e.group == g)}
                            for g, r in EXCLUDED_GROUPS.items()},
        "estimated_part_centre_above_table_mm": {g: {"median": float(np.median(h)), "min": float(np.min(h)),
                                                     "max": float(np.max(h))} for g, h in heights.items()},
        "real_grasps_dropped": [(i, k) for i, e in eps.items() if e.group in PARTS
                                for k, ev in enumerate(e.events) if not ev.held],
        "mujoco_stock_loop_closure_violation_mm": mujoco_stock_loop_violation_mm(),
        "pad_tip_min_above_table_mm": pad_tip_min_above_table_mm(),
        "mujoco_arm_tracking_err_mrad_max": 1e3 * max(MJ_TRACKING_ERR.values()),
        "units": {"opening_rmse": "register (0 closed, 1 open)", "*_mm": "pad gap mm (register x 140 mm)",
                  "*_ms": "milliseconds", "grasp_held_agreement": "fraction of real grasps"},
    }
    RESULTS.write_text(json.dumps(report, indent=1) + "\n")
    for name, r in results.items():
        print(name, json.dumps(r["test"]))
    for sim, r in ultibench.items():
        print(f"UltiBench {UB_CATEGORY} {sim}: {r['mean_similarity_pct']:.1f} %, median {r['median_wall_ms']:.2f} ms")
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
