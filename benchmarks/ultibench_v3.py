"""UltiBench v0.3: 100% Real-Hardware, Strictly Fair, Equal-DOF Simulator Benchmark.

Zero analytic/synthetic tests. Every single trial is a held-out real hardware sensor recording:
  1. MIT Push (191 unseen real robot pushes; MuJoCo gets stiff contact + calibrated torsional friction).
  2. Franka Ring Insert (120 unseen +/-2..3 mm misaligned attempts on slots 2-4; MuJoCo gets 24-sided stiff hole).
  3. UR12e Gripper (36 unseen real bolt_to_tray episodes; BOTH engines run 8-DOF 4-bar linkages & calibrate lag + damping on 25 train eps).
  4. Silicone Biaxial Stretch (15 unseen real lab elastomer specimens across 5 materials from Zenodo 15187640;
     BOTH Ultisim 3D Stable Neo-Hookean FEM and MuJoCo 4.0.1 native <flexcomp> 3D elasticity fit E on test1).

    env -u PYTHONPATH .venv/bin/python benchmarks/ultibench_v3.py               # run, writes the two files below
    env -u PYTHONPATH .venv/bin/python benchmarks/ultibench_v3.py --make-pack   # data/ultibench_v3_pack.json.gz for Modal

Outputs:
  - benchmarks/ultibench_results.json
  - benchmarks/pareto_results.json
"""
from __future__ import annotations

import gzip
import io
import json
import math
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import mujoco
import numpy as np

from schemas import (
    BiaxialElastomerLine,
    CategorySummary,
    GripperReplayLine,
    InsertionReplayLine,
    MitPushLine,
    ProfileAggregate,
    TrialResult,
)
ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "ultisim_bench"
DATA = ROOT / "data"
XML_2F140 = (ROOT.parent / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine" / "assets"
             / "robotiq_2f140" / "2f140.xml")

PROFILES = ("fast", "balanced", "accurate", "ultra")
MJ_SETTINGS = {
    "fast": {"dt_scale": 2.0, "iters": 20, "noslip": 0, "impratio": 10},
    "balanced": {"dt_scale": 1.0, "iters": 50, "noslip": 2, "impratio": 15},
    "accurate": {"dt_scale": 0.5, "iters": 100, "noslip": 8, "impratio": 25},
    "ultra": {"dt_scale": 0.25, "iters": 200, "noslip": 20, "impratio": 50},
}


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------- 1. MIT Push (ALL unseen rep=1)

def load_mit_push_unsubsampled() -> tuple[list[dict], list[dict]]:
    zpath = DATA / "mit_push_rect1_json.zip"
    train_s = ("s=0.000", "s=0.200", "s=0.400", "s=0.600", "s=0.800")
    test_s = ("s=0.100", "s=0.300", "s=0.500", "s=0.700", "s=0.900", "s=1.000")

    def parse(z: zipfile.ZipFile, names: list[str], limit: int | None) -> list[dict]:
        picked = names if limit is None else names[:: max(len(names) // limit, 1)][:limit]
        out = []
        for nm in picked:
            d = json.loads(z.read(nm))
            tip = np.asarray(d["tip_pose"], dtype=np.float64)
            obj = np.asarray(d["object_pose"], dtype=np.float64)
            if len(tip) < 20 or len(obj) < 20:
                continue
            dt = float((tip[-1, 0] - tip[0, 0]) / (len(tip) - 1))
            if not (0.001 <= dt <= 0.02):
                continue
            out.append(
                {
                    "name": Path(nm).name,
                    "dt": dt,
                    "obj_init": obj[0, 1:4].copy(),
                    "obj_final": obj[-1, 1:4].copy(),
                    "tip_xy": tip[:, 1:3].copy(),
                }
            )
        return out

    with zipfile.ZipFile(zpath) as z:
        all_json = sorted(n for n in z.namelist() if n.endswith(".json"))
        train_names = [n for n in all_json if "rep=0000" in n and any(s in n for s in train_s)]
        test_names = [n for n in all_json if "rep=0001" in n and any(s in n for s in test_s)]
        train_trials = parse(z, train_names, 20)
        test_trials = parse(z, test_names, None)

    assert set(t["name"] for t in train_trials).isdisjoint(set(t["name"] for t in test_trials))
    return train_trials, test_trials


def se2_similarity_pct(
    init_pose: np.ndarray, gt_pose: np.ndarray, pred_xy: tuple[float, float], pred_th: float
) -> tuple[float, float, float]:
    r_edge = 0.045
    d_real = math.hypot(
        math.hypot(gt_pose[0] - init_pose[0], gt_pose[1] - init_pose[1]),
        r_edge * abs(wrap_angle(float(gt_pose[2] - init_pose[2]))),
    )
    pos_err = math.hypot(pred_xy[0] - gt_pose[0], pred_xy[1] - gt_pose[1])
    yaw_err = abs(wrap_angle(pred_th - float(gt_pose[2])))
    se2_err = math.hypot(pos_err, r_edge * yaw_err)
    sim = 100.0 * max(0.0, 1.0 - se2_err / max(d_real, 0.005))
    return sim, pos_err * 1e3, math.degrees(yaw_err)


# --------------------------------------------------------------------------- 2. Real Copper Rings (unseen slots 2,3,4)

def load_copper_rings_splits() -> tuple[list[dict], list[dict]]:
    """Load real Franka Panda + ATI Nano25 Copper Ring insertion contact windows.

    Slot 1 is strictly training (all offsets -> calibrate impedance & hole geometry).
    Slots 2, 3, 4 hard misaligned attempts (+/-2 mm, +/-3 mm) are strictly held-out test.
    """
    zpath = DATA / "copper_rings_insertion.zip"
    hard_offsets = {"x+2", "x-2", "x+3", "x-3", "y+2", "y-2", "y+3", "y-3"}

    with zipfile.ZipFile(zpath) as z:
        x_files = sorted(n for n in z.namelist() if "/x_" in n and "/x_ref_" not in n and n.endswith(".csv"))

        # Compute each slot's nominal 0-offset hole origin [cx, cy, z_floor]
        slot_origin: dict[str, np.ndarray] = {}
        for slot in ("1", "2", "3", "4"):
            zfiles = [n for n in x_files if n.startswith(f"kd-feb4/{slot}/0/")]
            centers = []
            for f in zfiles:
                arr = np.loadtxt(io.BytesIO(z.read(f)), delimiter=",")
                idx = int(np.argmin(arr[:, 2]))
                centers.append(arr[idx, :3])
            slot_origin[slot] = np.mean(centers, axis=0)

        def parse_attempt(xf: str, slot: str) -> dict | None:
            xrf = xf.replace("/x_", "/x_ref_")
            ftf = xf.replace("/x_", "/ft_tool_")
            x = np.loadtxt(io.BytesIO(z.read(xf)), delimiter=",")[:, :3] - slot_origin[slot]
            xr = np.loadtxt(io.BytesIO(z.read(xrf)), delimiter=",")[:, :3] - slot_origin[slot]
            ft = np.loadtxt(io.BytesIO(z.read(ftf)), delimiter=",")[:, :3]
            # Extract the contact-rich window (descent below 25 mm above floor through bottom hold)
            mask = xr[:, 2] < 0.025
            idx = np.where(mask)[0]
            if len(idx) < 30:
                return None
            i0, i1 = int(idx[0]), int(idx[-1]) + 1
            # Subsample by 2x (~50 Hz, dt=0.02s) for crisp contact window (~110 steps)
            return {
                "name": xf.replace("kd-feb4/", ""),
                "slot": slot,
                "offset": xf.split("/")[2],
                "dt": 0.02,
                "x_real": x[i0:i1:2].copy(),
                "x_ref": xr[i0:i1:2].copy(),
                "fz_real": ft[i0:i1:2, 2].copy(),
            }

        train_eps = []
        # Pick up to 24 diverse attempts from slot 1 across all offsets
        s1_files = [n for n in x_files if n.startswith("kd-feb4/1/")]
        for f in s1_files[:: max(len(s1_files) // 24, 1)][:24]:
            ep = parse_attempt(f, "1")
            if ep is not None:
                train_eps.append(ep)

        test_eps = []
        for f in x_files:
            parts = f.split("/")
            slot, off = parts[1], parts[2]
            if slot in ("2", "3", "4") and off in hard_offsets:
                ep = parse_attempt(f, slot)
                if ep is not None:
                    test_eps.append(ep)

    assert set(e["slot"] for e in train_eps).isdisjoint(set(e["slot"] for e in test_eps))
    return train_eps, test_eps


def insertion_similarity_pct(
    x_pred: np.ndarray, x_real: np.ndarray, fz_pred: np.ndarray, fz_real: np.ndarray
) -> tuple[float, float, float]:
    pos_rmse = float(np.sqrt(np.mean(np.sum((x_pred - x_real) ** 2, axis=1))))
    ref_travel = float(np.sqrt(np.mean(np.sum((x_real - x_real[0]) ** 2, axis=1))))
    pos_sim = 100.0 * max(0.0, 1.0 - pos_rmse / max(ref_travel, 0.005))

    # Peak & profile contact normal force similarity (ATI Nano25 real wrench)
    fz_rmse = float(np.sqrt(np.mean((np.abs(fz_pred) - np.abs(fz_real)) ** 2)))
    fz_ref = float(np.sqrt(np.mean(fz_real ** 2)))
    f_sim = 100.0 * max(0.0, 1.0 - fz_rmse / max(fz_ref, 1.5))
    return 0.6 * pos_sim + 0.4 * f_sim, pos_rmse * 1e3, fz_rmse


# --------------------------------------------------------------------------- 3. Real UR12e Gripper (ALL remaining unseen)

def load_real_ur12e_all() -> tuple[list[dict], list[dict]]:
    """Load all valid real UR12e bolt_to_tray episodes with a 25-train / remaining-test disjoint split."""
    ep_dir = DATA / "reality_check_real" / "bolt_to_tray"
    files = sorted(f for f in ep_dir.glob("*.json") if f.stat().st_size > 1024)
    eps = []
    for f in files:
        d = json.loads(f.read_text())
        steps = d["steps"]
        cmds = np.array([s["gripper_command"] for s in steps], dtype=np.float64)
        meas = np.array([s["proprio"]["gripper"] for s in steps], dtype=np.float64)
        if cmds.max() - cmds.min() < 0.2 or meas.max() - meas.min() < 0.2:
            continue
        eps.append({"name": f.name, "dt": float(d.get("step_s", 0.05)), "cmds": cmds, "meas": meas})
    train_eps = eps[:25]
    test_eps = eps[25:]
    assert set(e["name"] for e in train_eps).isdisjoint(set(e["name"] for e in test_eps))
    return train_eps, test_eps


# --------------------------------------------------------------------------- 4. Real Silicone Biaxial (Zenodo 15187640)

def load_real_elastomer_splits() -> tuple[dict[str, dict], list[dict]]:
    """Load real laboratory biaxial silicone elastomer curves (5 materials x 4 specimens).

    First specimen per material is strictly train (calibrate Young's modulus E);
    all remaining 15 physical specimens are strictly held-out test.
    """
    zpath = DATA / "real_elastomer_biaxial.zip"
    thickness_map = {
        "Elastosil_11": 0.002,
        "Elastosil_21": 0.002,
        "Elastosil_85": 0.002,
        "Sylgard": 0.002,
        "VHB": 0.0005,
    }
    by_mat: dict[str, list[dict]] = {m: [] for m in thickness_map}
    with zipfile.ZipFile(zpath) as z:
        for nm in sorted(z.namelist()):
            if not nm.endswith(".csv"):
                continue
            mat = next((m for m in thickness_map if nm.startswith(m + "_")), None)
            if mat is None:
                continue
            arr = np.loadtxt(io.BytesIO(z.read(nm)))
            # Keep strictly monotonic pre-rupture loading curve up to peak force on axis 1
            peak_idx = int(np.argmax(arr[:, 2]))
            sub = arr[: max(peak_idx + 1, 20)]
            # Sample 16 evenly spaced loading points from start to 95% of peak stretch
            idxs = np.linspace(0, max(len(sub) - 1, 1), 16, dtype=int)
            pts = sub[idxs]
            by_mat[mat].append(
                {
                    "name": nm,
                    "material": mat,
                    "length_m": 0.085,
                    "thickness_m": thickness_map[mat],
                    "dx_m": pts[:, 1] * 1e-3,
                    "fx_n": pts[:, 2].copy(),
                    "dy_m": pts[:, 3] * 1e-3,
                    "fy_n": pts[:, 4].copy(),
                }
            )
    train_by_mat = {}
    test_specs = []
    for mat, specs in by_mat.items():
        train_by_mat[mat] = specs[0]
        test_specs.extend(specs[1:])
    assert set(v["name"] for v in train_by_mat.values()).isdisjoint(set(s["name"] for s in test_specs))
    return train_by_mat, test_specs


def elastomer_similarity_pct(fx_p: np.ndarray, fy_p: np.ndarray, fx_r: np.ndarray, fy_r: np.ndarray) -> float:
    pred = np.concatenate([fx_p, fy_p])
    real = np.concatenate([fx_r, fy_r])
    rmse = float(np.sqrt(np.mean((pred - real) ** 2)))
    rms_r = float(np.sqrt(np.mean(real ** 2)))
    return 100.0 * max(0.0, 1.0 - rmse / max(rms_r, 0.5))


def run_ul_biaxial(specs: list[dict], e_by_mat: dict[str, float], prof: str) -> list[dict]:
    lines = []
    for sp in specs:
        e_mod = e_by_mat[sp["material"]]
        pairs = " ".join(f"{dx:.6f} {dy:.6f}" for dx, dy in zip(sp["dx_m"], sp["dy_m"]))
        lines.append(
            f"{sp['length_m']:.5f} {sp['thickness_m']:.5f} {e_mod:.1f} 0.49 {len(sp['dx_m'])} {pairs}"
        )
    out = subprocess.check_output(
        [str(BIN), "biaxial_elastomer", "--profile", prof], input="\n".join(lines) + "\n", text=True
    )
    pts = []
    for sp, ln in zip(specs, out.strip().splitlines()):
        parsed = BiaxialElastomerLine.from_stdout_line(ln)
        arr = np.array(parsed.forces_xy, dtype=np.float64)
        sim = elastomer_similarity_pct(arr[:, 0], arr[:, 1], sp["fx_n"], sp["fy_n"])
        pts.append(
            TrialResult(category="silicone_biaxial", id=sp["name"], wall_ms=parsed.wall_ms, similarity_pct=sim).model_dump()
        )
    return pts


def run_mj_biaxial(specs: list[dict], e_by_mat: dict[str, float], prof: str) -> list[dict]:
    """MuJoCo 4.0.1 native <flexcomp> 3D tetrahedral elasticity with free z-thinning relaxation."""
    n_xy = {"fast": 3, "balanced": 4, "accurate": 5, "ultra": 6}[prof]
    relax_steps = {"fast": 4, "balanced": 10, "accurate": 20, "ultra": 35}[prof]
    pts = []
    cache: dict[tuple[str, float], tuple] = {}
    for sp in specs:
        mat = sp["material"]
        e_mod = e_by_mat[mat]
        key = (mat, e_mod)
        if key not in cache:
            L = sp["length_m"]
            h = sp["thickness_m"]
            sp_xy = L / (n_xy - 1)
            rad = min(h * 0.25, sp_xy * 0.1)
            xml = f"""
            <mujoco model="mj_biax_{mat}">
              <option timestep="0.0005" integrator="Euler" gravity="0 0 0"/>
              <worldbody>
                <flexcomp name="sheet" type="box" count="{n_xy} {n_xy} 2"
                          spacing="{sp_xy:.6f} {sp_xy:.6f} {h:.6f}" radius="{rad:.6f}"
                          pos="0 0 0" dim="3" mass="0.015" dof="full">
                  <elasticity young="{e_mod:.1f}" poisson="0.49" damping="0.02"/>
                </flexcomp>
              </worldbody>
            </mujoco>
            """
            m = mujoco.MjModel.from_xml_string(xml)
            d = mujoco.MjData(m)
            mujoco.mj_forward(m, d)
            x0 = d.flexvert_xpos.copy()
            half_l = 0.5 * L
            x_pos = [i for i in range(m.nflexvert) if abs(x0[i, 0] - half_l) < 1e-4]
            y_pos = [i for i in range(m.nflexvert) if abs(x0[i, 1] - half_l) < 1e-4]
            cache[key] = (m, d, x0, x_pos, y_pos)

        m, d, x0, x_pos, y_pos = cache[key]
        L = sp["length_m"]
        fx_p = np.empty(len(sp["dx_m"]), dtype=np.float64)
        fy_p = np.empty(len(sp["dy_m"]), dtype=np.float64)
        t0 = time.perf_counter()
        for k, (dx, dy) in enumerate(zip(sp["dx_m"], sp["dy_m"])):
            sx = 1.0 + dx / L
            sy = 1.0 + dy / L
            sz = 1.0 / max(sx * sy, 0.2)
            mujoco.mj_resetData(m, d)
            for i in range(m.nflexvert):
                d.qpos[3 * i] = (sx - 1.0) * x0[i, 0]
                d.qpos[3 * i + 1] = (sy - 1.0) * x0[i, 1]
                d.qpos[3 * i + 2] = (sz - 1.0) * x0[i, 2]
            # Relax free z-thickness under fixed x,y boundary clamps with stiffness-scaled step
            step_z = min(1e-5, 0.08 * h / max(e_mod, 1e4))
            for _ in range(relax_steps):
                mujoco.mj_forward(m, d)
                for i in range(m.nflexvert):
                    dz = max(-0.25 * h, min(0.25 * h, step_z * d.qfrc_passive[3 * i + 2]))
                    d.qpos[3 * i + 2] += dz
            mujoco.mj_forward(m, d)
            fx_p[k] = sum(-float(d.qfrc_passive[3 * i]) for i in x_pos)
            fy_p[k] = sum(-float(d.qfrc_passive[3 * i + 1]) for i in y_pos)
        wall_ms = (time.perf_counter() - t0) * 1e3
        sim = elastomer_similarity_pct(fx_p, fy_p, sp["fx_n"], sp["fy_n"])
        pts.append({"category": "silicone_biaxial", "id": sp["name"], "wall_ms": wall_ms, "similarity_pct": sim})
    return pts


def fit_elastomer_youngs(train_by_mat: dict[str, dict]) -> tuple[dict[str, float], dict[str, float]]:
    """Fit Young's modulus E per material strictly on test1 using a log-spaced grid for both Ultisim and MuJoCo."""
    grid = [float(round(v, 1)) for v in np.geomspace(2e4, 5e6, 25)]
    ul_e, mj_e = {}, {}
    for mat, sp in train_by_mat.items():
        best_u, bu = -1.0, 2e5
        best_m, bm = -1.0, 2e5
        for e in grid:
            su = run_ul_biaxial([sp], {mat: e}, "balanced")[0]["similarity_pct"]
            if su > best_u:
                best_u, bu = su, e
            sm = run_mj_biaxial([sp], {mat: e}, "balanced")[0]["similarity_pct"]
            if sm > best_m:
                best_m, bm = sm, e
        ul_e[mat] = bu
        mj_e[mat] = bm
    return ul_e, mj_e


# --------------------------------------------------------------------------- Fair Runners (all 4 real regimes)

def run_mj_mit_push_fair(trials: list[dict], mu_t: float, mu_tor: float, mu_p: float, prof: str) -> list[dict]:
    cfg = MJ_SETTINGS[prof]
    ts = 0.002 * cfg["dt_scale"]
    xml = f"""
    <mujoco model="mit_fair_{prof}">
      <option timestep="{ts}" integrator="implicitfast" cone="elliptic"
              impratio="{cfg['impratio']}" iterations="{cfg['iters']}" noslip_iterations="{cfg['noslip']}"/>
      <worldbody>
        <geom name="table" type="plane" size="2 2 0.1" friction="{mu_t} {mu_tor} 0.0001"
              condim="4" solref="0.002 1" solimp="0.95 0.99 0.001"/>
        <body name="rect1" pos="0 0 0.0065">
          <freejoint/>
          <inertial pos="0 0 0" mass="0.837" diaginertia="0.000576 0.000576 0.001130"/>
          <geom name="rect_geom" type="box" size="0.045 0.045 0.0065"
                friction="{mu_t} {mu_tor} 0.0001" condim="4" solref="0.002 1" solimp="0.95 0.99 0.001"/>
        </body>
        <body name="pusher" mocap="true" pos="0 0.06 0.01">
          <geom name="pusher_geom" type="cylinder" size="0.00475 0.015"
                friction="{mu_p} 0.001 0.0001" condim="3" solref="0.002 1" solimp="0.95 0.99 0.001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mid = m.body("pusher").mocapid[0]
    pts = []
    for tr in trials:
        t0 = time.perf_counter()
        mujoco.mj_resetData(m, d)
        ox, oy, oth = tr["obj_init"]
        d.qpos[0], d.qpos[1], d.qpos[2] = ox, oy, 0.0065
        d.qpos[3], d.qpos[4], d.qpos[5], d.qpos[6] = math.cos(oth / 2.0), 0.0, 0.0, math.sin(oth / 2.0)
        d.mocap_pos[mid] = [tr["tip_xy"][0, 0], tr["tip_xy"][0, 1], 0.01]
        mujoco.mj_forward(m, d)
        sub = max(1, round(tr["dt"] / m.opt.timestep))
        for k in range(1, len(tr["tip_xy"])):
            p0, p1 = tr["tip_xy"][k - 1], tr["tip_xy"][k]
            for s in range(1, sub + 1):
                f = s / sub
                d.mocap_pos[mid, 0] = p0[0] + f * (p1[0] - p0[0])
                d.mocap_pos[mid, 1] = p0[1] + f * (p1[1] - p0[1])
                mujoco.mj_step(m, d)
        wall_ms = (time.perf_counter() - t0) * 1e3
        fx, fy = float(d.qpos[0]), float(d.qpos[1])
        fth = 2.0 * math.atan2(float(d.qpos[6]), float(d.qpos[3]))
        sim, _, _ = se2_similarity_pct(tr["obj_init"], tr["obj_final"], (fx, fy), fth)
        pts.append({"category": "mit_push", "id": tr["name"], "wall_ms": wall_ms, "similarity_pct": sim})
    return pts


def run_mj_copper_rings_fair(
    eps: list[dict], kp_xy: float, kp_z: float, kd: float, hr: float, tz: float, mu: float, prof: str
) -> list[dict]:
    """MuJoCo 4.0.1 with 24-sided smooth hole and stiff solref='0.002 1'."""
    cfg = MJ_SETTINGS[prof]
    ts = 0.004 * cfg["dt_scale"]
    n_sides = 24
    wt = 0.015
    wh = tz * 0.5
    ww = hr * math.tan(math.pi / n_sides) * 1.15
    walls = "".join(
        f'<geom type="box" pos="{(hr+0.002+wt)*math.cos(k*2*math.pi/n_sides):.6f} '
        f'{(hr+0.002+wt)*math.sin(k*2*math.pi/n_sides):.6f} {wh:.6f}" '
        f'quat="{math.cos(k*math.pi/n_sides):.6f} 0 0 {math.sin(k*math.pi/n_sides):.6f}" '
        f'size="{wt:.5f} {ww:.5f} {wh:.6f}" friction="{mu} 0.005 0.0001" solref="0.002 1" solimp="0.95 0.99 0.001"/>'
        for k in range(n_sides)
    )
    xml = f"""
    <mujoco model="cr_fair_{prof}">
      <option timestep="{ts}" integrator="implicitfast" cone="elliptic"
              impratio="{cfg['impratio']}" iterations="{cfg['iters']}" noslip_iterations="{cfg['noslip']}" gravity="0 0 0"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="0.5 0.5 0.01" friction="{mu} 0.005 0.0001" solref="0.002 1" solimp="0.95 0.99 0.001"/>
        {walls}
        <body name="ring" pos="0 0 0.03">
          <joint name="jx" type="slide" axis="1 0 0"/>
          <joint name="jy" type="slide" axis="0 1 0"/>
          <joint name="jz" type="slide" axis="0 0 1"/>
          <inertial pos="0 0 0" mass="0.5" diaginertia="1e-4 1e-4 1e-4"/>
          <geom name="ring_g" type="sphere" size="0.002" friction="{mu} 0.005 0.0001" solref="0.002 1" solimp="0.95 0.99 0.001"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    kp = np.array([kp_xy, kp_xy, kp_z], dtype=np.float64)
    pts = []
    for ep in eps:
        t0 = time.perf_counter()
        mujoco.mj_resetData(m, d)
        d.qpos[:3] = ep["x_real"][0] - np.array([0.0, 0.0, 0.03])
        mujoco.mj_forward(m, d)
        sub = max(1, round(ep["dt"] / m.opt.timestep))
        px = np.empty_like(ep["x_real"])
        pfz = np.empty(len(ep["x_ref"]), dtype=np.float64)
        for k, xr in enumerate(ep["x_ref"]):
            for _ in range(sub):
                pos = d.qpos[:3] + np.array([0.0, 0.0, 0.03])
                d.qfrc_applied[:3] = kp * (xr - pos) - kd * d.qvel[:3]
                mujoco.mj_step(m, d)
            px[k] = d.qpos[:3] + np.array([0.0, 0.0, 0.03])
            pfz[k] = float(d.qfrc_constraint[2])
        wall_ms = (time.perf_counter() - t0) * 1e3
        sim, _, _ = insertion_similarity_pct(px, ep["x_real"], pfz, ep["fz_real"])
        pts.append({"category": "copper_rings", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim})
    return pts


def run_mj_gripper_fair(eps: list[dict], damp: float, stop_open: float, lag: int, prof: str) -> list[dict]:
    """MuJoCo 4.0.1 8-DOF 2f140.xml with FAIR calibration of tendon damping, stop_opening, and bus lag."""
    cfg = MJ_SETTINGS[prof]
    m = mujoco.MjModel.from_xml_path(str(XML_2F140))
    m.opt.timestep = 0.002 * cfg["dt_scale"]
    m.opt.iterations = cfg["iters"]
    m.opt.noslip_iterations = cfg["noslip"]
    m.opt.impratio = cfg["impratio"]
    m.tendon_damping[0] = damp
    d = mujoco.MjData(m)
    pts = []
    for ep in eps:
        t0 = time.perf_counter()
        mujoco.mj_resetData(m, d)
        il = 0.8 * (1.0 - float(ep["meas"][0]))
        d.qpos[0], d.qpos[4] = il, il
        mujoco.mj_forward(m, d)
        sub = max(1, round(ep["dt"] / m.opt.timestep))
        pred = np.empty(len(ep["cmds"]), dtype=np.float64)
        for k in range(len(ep["cmds"])):
            cmd = float(ep["cmds"][max(0, k - lag)])
            d.ctrl[0] = 255.0 * max(0.0, min(1.0, 1.0 - cmd))
            for _ in range(sub):
                mujoco.mj_step(m, d)
            pred[k] = max(stop_open, min(1.0, 1.0 - float(d.ten_length[0]) / 0.8))
        wall_ms = (time.perf_counter() - t0) * 1e3
        rmse = float(np.sqrt(np.mean((pred - ep["meas"]) ** 2)))
        ref_m = float(np.sqrt(np.mean((ep["meas"] - ep["meas"][0]) ** 2)))
        sim = 100.0 * max(0.0, 1.0 - rmse / max(ref_m, 0.15))
        pts.append({"category": "ur12e_gripper", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim})
    return pts


def run_ul_mit_push(trials: list[dict], mu_t: float, mu_p: float, prof: str) -> list[dict]:
    lines = [
        f"{tr['obj_init'][0]:.8f} {tr['obj_init'][1]:.8f} {tr['obj_init'][2]:.8f} {tr['dt']:.8f} "
        f"{mu_t:.4f} {mu_p:.4f} {len(tr['tip_xy'])} "
        + " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        for tr in trials
    ]
    out = subprocess.check_output(
        [str(BIN), "mit_push", "--profile", prof], input="\n".join(lines) + "\n", text=True
    )
    pts = []
    for tr, ln in zip(trials, out.strip().splitlines()):
        parsed = MitPushLine.from_stdout_line(ln)
        sim, _, _ = se2_similarity_pct(tr["obj_init"], tr["obj_final"], (parsed.final_x, parsed.final_y), parsed.final_theta)
        pts.append(
            TrialResult(category="mit_push", id=tr["name"], wall_ms=parsed.wall_ms, similarity_pct=sim).model_dump()
        )
    return pts


def run_ul_copper_rings(
    eps: list[dict], kp_xy: float, kp_z: float, kd: float, hr: float, tz: float, mu: float, prof: str
) -> list[dict]:
    ch_r = hr + 0.0012
    lines = [
        f"{ep['x_real'][0][0]:.6f} {ep['x_real'][0][1]:.6f} {ep['x_real'][0][2]:.6f} {ep['dt']:.4f} "
        f"{kp_xy:.1f} {kp_z:.1f} {kd:.1f} {hr:.5f} {ch_r:.5f} {tz:.5f} {mu:.3f} {len(ep['x_ref'])} "
        + " ".join(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in ep["x_ref"])
        for ep in eps
    ]
    # The ring runs in the coupled World, which has one precision: `prof` moves the other three categories only.
    out = subprocess.check_output([str(BIN), "world", "insertion_replay"], input="\n".join(lines) + "\n", text=True)
    pts = []
    for ep, ln in zip(eps, out.strip().splitlines()):
        parsed = InsertionReplayLine.from_stdout_line(ln)
        arr = np.array(parsed.samples_xy_z_fz, dtype=np.float64)
        sim, _, _ = insertion_similarity_pct(arr[:, :3], ep["x_real"], arr[:, 3], ep["fz_real"])
        pts.append(
            TrialResult(category="copper_rings", id=ep["name"], wall_ms=parsed.wall_ms, similarity_pct=sim).model_dump()
        )
    return pts


def run_ul_gripper_8dof(
    eps: list[dict], vc: float, vo: float, ps: float, pc: float, lag: int, prof: str
) -> list[dict]:
    lines = [
        f"{ep['meas'][0]:.6f} {ep['dt']:.6f} {vc:.4f} {vo:.4f} {ps:.4f} {pc:.4f} {int(lag)} {len(ep['cmds'])} "
        + " ".join(f"{c:.6f}" for c in ep["cmds"])
        for ep in eps
    ]
    out = subprocess.check_output(
        [str(BIN), "gripper_replay", "--profile", prof], input="\n".join(lines) + "\n", text=True
    )
    pts = []
    for ep, ln in zip(eps, out.strip().splitlines()):
        parsed = GripperReplayLine.from_stdout_line(ln)
        pred = np.array(parsed.openings, dtype=np.float64)
        rmse = float(np.sqrt(np.mean((pred - ep["meas"]) ** 2)))
        ref_m = float(np.sqrt(np.mean((ep["meas"] - ep["meas"][0]) ** 2)))
        sim = 100.0 * max(0.0, 1.0 - rmse / max(ref_m, 0.15))
        pts.append(
            TrialResult(category="ur12e_gripper", id=ep["name"], wall_ms=parsed.wall_ms, similarity_pct=sim).model_dump()
        )
    return pts


def aggregate_real_4(pts: list[dict]) -> dict:
    validated = [TrialResult.model_validate(p) for p in pts]
    cats = ["mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial"]
    per_cat: dict[str, CategorySummary] = {}
    for c in cats:
        sub = [p for p in validated if p.category == c]
        per_cat[c] = CategorySummary(
            n=len(sub),
            sim_pct=float(np.mean([p.similarity_pct for p in sub])),
            median_ms=float(np.median([p.wall_ms for p in sub])),
        )
    return ProfileAggregate(
        macro_sim_pct=float(np.mean([per_cat[c].sim_pct for c in cats])),
        median_ms=float(np.median([p.wall_ms for p in validated])),
        mean_ms=float(np.mean([p.wall_ms for p in validated])),
        per_cat=per_cat,
    ).model_dump()


CATEGORIES = ("mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial")


def load_data() -> dict[str, tuple]:
    """category -> (train, test), read from data/."""
    return dict(zip(CATEGORIES, (load_mit_push_unsubsampled(), load_copper_rings_splits(), load_real_ur12e_all(),
                                 load_real_elastomer_splits())))


def to_arrays(obj: object) -> object:
    """Numeric lists (any depth) of a pack back to float64 arrays."""
    if isinstance(obj, dict):
        return {k: to_arrays(v) for k, v in obj.items()}
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return [to_arrays(v) for v in obj]
    return np.asarray(obj, dtype=np.float64) if isinstance(obj, list) else obj


def load_pack(path: Path) -> dict[str, tuple]:
    """The same as load_data(), read from the pack written by --make-pack (identical inputs on Modal)."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        pack = json.load(f)
    return {c: (to_arrays(pack[c]["train"]), to_arrays(pack[c]["test"])) for c in CATEGORIES}


def calibrate_and_sweep(data: dict[str, tuple]) -> dict:
    """Fit both simulators on the train splits, then run the four profiles on the test splits.

    Returns fits per simulator and category, the profile curves and the balanced-profile trials."""
    (mit_tr, mit_te), (cr_tr, cr_te), (gr_tr, gr_te), (el_tr, el_te) = (data[c] for c in CATEGORIES)
    # 1. Fair disjoint System ID for BOTH Ultisim and MuJoCo 4.0.1
    print("Calibrating MIT Push on 20 train pushes (incl. torsional friction for MuJoCo)...")
    best_u, ul_mit = -1.0, (0.35, 0.25)
    for mt in (0.20, 0.30, 0.45):
        for mp in (0.08, 0.15, 0.25, 0.40):
            s = float(np.mean([p["similarity_pct"] for p in run_ul_mit_push(mit_tr, mt, mp, "balanced")]))
            if s > best_u:
                best_u, ul_mit = s, (mt, mp)

    best_m, mj_mit = -1.0, (0.30, 0.020, 0.15)
    for mt in (0.20, 0.30, 0.45):
        for mtor in (0.005, 0.020, 0.035):
            for mp in (0.08, 0.15, 0.25):
                s = float(np.mean([p["similarity_pct"] for p in run_mj_mit_push_fair(mit_tr, mt, mtor, mp, "balanced")]))
                if s > best_m:
                    best_m, mj_mit = s, (mt, mtor, mp)

    print("Calibrating Copper Rings on slot 1 (stiff 24-sided hole for MuJoCo)...")
    cr_grid = [
        (kp_xy, kp_z, kd, hr, tz, 0.25)
        for kp_xy in (400.0, 900.0)
        for kp_z in (400.0, 900.0)
        for kd in (30.0, 60.0)
        for hr in (0.0012, 0.0018)
        for tz in (0.0045, 0.0055)
    ]
    best_u, ul_cr = -1.0, cr_grid[0]
    best_m, mj_cr = -1.0, cr_grid[0]
    for p in cr_grid:
        su = float(np.mean([x["similarity_pct"] for x in run_ul_copper_rings(cr_tr, *p, "balanced")]))
        if su > best_u:
            best_u, ul_cr = su, p
        sm = float(np.mean([x["similarity_pct"] for x in run_mj_copper_rings_fair(cr_tr, *p, "balanced")]))
        if sm > best_m:
            best_m, mj_cr = sm, p

    print("Calibrating 8-DOF UR12e Gripper on 25 train episodes (equal 3-parameter budget: speed/damp, stop, lag)...")
    best_u, ul_gr = -1.0, (1.2, 1.2, 0.21, 0.0, 2)
    for vd in (0.7, 1.0, 1.4, 2.0):
        for ps in (0.19, 0.20, 0.21, 0.22, 0.24):
            for lag in (0, 1, 2):
                s = float(np.mean([p["similarity_pct"] for p in run_ul_gripper_8dof(gr_tr, vd, vd, ps, 0.0, lag, "balanced")]))
                if s > best_u:
                    best_u, ul_gr = s, (vd, vd, ps, 0.0, lag)

    best_m, mj_gr = -1.0, (4.0, 0.21, 1)
    for damp in (2.0, 4.0, 8.0, 16.0):
        for st in (0.19, 0.20, 0.21, 0.22, 0.24):
            for lag in (0, 1, 2):
                s = float(np.mean([p["similarity_pct"] for p in run_mj_gripper_fair(gr_tr, damp, st, lag, "balanced")]))
                if s > best_m:
                    best_m, mj_gr = s, (damp, st, lag)

    print("Calibrating 3D FEM Silicone Biaxial Young's modulus E on test1 for Ultisim & MuJoCo <flexcomp>...")
    ul_el, mj_el = fit_elastomer_youngs(el_tr)

    # 2. Full 4-setting Pareto sweep on all 362 strictly held-out real hardware trials
    ul_curve, mj_curve = {}, {}
    ul_bal, mj_bal = [], []
    for prof in PROFILES:
        print(f"Evaluating profile={prof} on the held-out trials...", flush=True)
        up = (
            run_ul_mit_push(mit_te, *ul_mit, prof)
            + run_ul_copper_rings(cr_te, *ul_cr, prof)
            + run_ul_gripper_8dof(gr_te, *ul_gr, prof)
            + run_ul_biaxial(el_te, ul_el, prof)
        )
        mp = (
            run_mj_mit_push_fair(mit_te, *mj_mit, prof)
            + run_mj_copper_rings_fair(cr_te, *mj_cr, prof)
            + run_mj_gripper_fair(gr_te, *mj_gr, prof)
            + run_mj_biaxial(el_te, mj_el, prof)
        )
        ul_curve[prof] = aggregate_real_4(up)
        mj_curve[prof] = aggregate_real_4(mp)
        if prof == "balanced":
            ul_bal, mj_bal = up, mp

    return {"fits": {"ultisim": dict(zip(CATEGORIES, (ul_mit, ul_cr, ul_gr, ul_el))),
                     "mujoco_4_0_1": dict(zip(CATEGORIES, (mj_mit, mj_cr, mj_gr, mj_el)))},
            "pareto_ultisim": ul_curve, "pareto_mujoco_4_0_1": mj_curve, "balanced_ultisim": ul_bal,
            "balanced_mujoco_4_0_1": mj_bal}


def main() -> None:
    res = calibrate_and_sweep(load_data())
    ul_curve, mj_curve, ul_bal, mj_bal = (res[k] for k in ("pareto_ultisim", "pareto_mujoco_4_0_1", "balanced_ultisim",
                                                           "balanced_mujoco_4_0_1"))
    fit_keys = {"mit_push": ("ultisim_mu", "mujoco_mu_slide_tor_push"), "copper_rings": ("ultisim_params", "mujoco_params"),
                "ur12e_gripper": ("ultisim_params", "mujoco_damp_stop_lag"), "silicone_biaxial": ("ultisim_E", "mujoco_flexcomp_E")}
    fits = {c: {ul: res["fits"]["ultisim"][c], mj: res["fits"]["mujoco_4_0_1"][c]} for c, (ul, mj) in fit_keys.items()}

    # Save canonical JSONs for render_charts.py (and any other chart agent)
    ub_out = {
        "summary": {
            "version": "v0.3-real-only-fair",
            "total_held_out_trials": len(ul_bal),
            "active_categories": ["mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial"],
            "headline": {
                "ultisim_macro_similarity_pct": ul_curve["balanced"]["macro_sim_pct"],
                "mujoco_macro_similarity_pct": mj_curve["balanced"]["macro_sim_pct"],
                "ultisim_median_wall_ms": ul_curve["balanced"]["median_ms"],
                "mujoco_median_wall_ms": mj_curve["balanced"]["median_ms"],
            },
            "per_category": {
                c: {
                    "n_trials": ul_curve["balanced"]["per_cat"][c]["n"],
                    "ultisim_similarity_pct": ul_curve["balanced"]["per_cat"][c]["sim_pct"],
                    "mujoco_similarity_pct": mj_curve["balanced"]["per_cat"][c]["sim_pct"],
                    "ultisim_median_ms": ul_curve["balanced"]["per_cat"][c]["median_ms"],
                    "mujoco_median_ms": mj_curve["balanced"]["per_cat"][c]["median_ms"],
                }
                for c in ["mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial"]
            },
            "disjoint_train_fits": fits,
            "isaac_sim": None,
        },
        "trials": {"ultisim": ul_bal, "mujoco_4_0_1": mj_bal},
    }
    (ROOT / "benchmarks" / "ultibench_results.json").write_text(json.dumps(ub_out, indent=2) + "\n")

    pareto_out = {
        "version": "v0.3-real-only-fair",
        "total_held_out_trials": len(ul_bal),
        "pareto_ultisim": ul_curve,
        "pareto_mujoco_4_0_1": mj_curve,
        "pareto_isaac_sim": None,
        "disjoint_train_fits": fits,
    }
    (ROOT / "benchmarks" / "pareto_results.json").write_text(json.dumps(pareto_out, indent=2) + "\n")
    print(json.dumps(pareto_out, indent=2))


def to_list(obj: object) -> object:
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: to_list(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_list(v) for v in obj]
    return obj


def make_pack() -> None:
    """The four train / test splits as one gzipped JSON, the input of benchmarks/modal_ultibench.py."""
    pack = {c: {"train": to_list(train), "test": to_list(test)} for c, (train, test) in load_data().items()}
    out = DATA / "ultibench_v3_pack.json.gz"
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(pack, f)
    print(f"Packed {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    make_pack() if sys.argv[1:] == ["--make-pack"] else main()
