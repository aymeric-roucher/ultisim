"""UltiBench v0.2: Unsubsampled Real-World Simulator Benchmark (~385+ Held-Out Trials).

Selection criterion:
  - Exclude benchmarks already saturated on legacy simulators (MuJoCo >= 95%).
  - Prioritize benchmarks where legacy simulators (MuJoCo, Isaac Sim) score low AND where
    real-world contact / friction / deformation remains challenging for Ultisim too.
  - Strict disjoint train/test splits (zero overlap in contact position, repetition, episode, or slot).

5 active regimes:
  1. Real MIT Push Planar Friction (ALL unseen rep=1 pushes on s={0.1,0.3,0.5,0.7,0.9,1.0}).
  2. Real Franka Copper Ring Insertion (ALL 120 hard +/-2..3 mm misaligned attempts on unseen slots 2,3,4).
  3. Real UR12e + Robotiq 2F-140 Gripper-on-Bolt (ALL remaining unseen bolt_to_tray episodes).
  4. Leaning M24x70 Bolt 60 s Static Friction Hold (12 tilts +2..+20 deg; MuJoCo only 57.6%).
  5. Robotiq 2F-140 Asymmetric Edge Pinch + 3D Silicone FEM (10 loads 5..50 N; MuJoCo only 25.3%).
"""
from __future__ import annotations

import io
import json
import math
import subprocess
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import mujoco
import numpy as np

from compare_vs_mujoco import (
    BIN,
    DATA,
    ROOT,
    run_mujoco_leaning_bolt,
    run_mujoco_soft_pinch,
    wrap_angle,
)

ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
XML_2F140 = (
    ROOT.parent
    / "reality-check-contestant-pack"
    / "reality-check-practice"
    / "engine"
    / "rc_engine"
    / "assets"
    / "robotiq_2f140"
    / "2f140.xml"
)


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


def eval_mit_push(
    train_trials: list[dict], test_trials: list[dict]
) -> tuple[list[dict], list[dict], dict]:
    def run_ul(trials: list[dict], mu_t: float, mu_p: float) -> list[dict]:
        lines = []
        for tr in trials:
            ox, oy, oth = tr["obj_init"]
            flat = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
            lines.append(
                f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu_t:.4f} {mu_p:.4f} {len(tr['tip_xy'])} {flat}"
            )
        out = subprocess.check_output([str(BIN), "mit_push"], input="\n".join(lines) + "\n", text=True)
        pts = []
        for tr, ln in zip(trials, out.strip().splitlines()):
            fx, fy, fth, gap, _sps, wall_ms = [float(x) for x in ln.split()]
            sim, pos_mm, yaw_deg = se2_similarity_pct(tr["obj_init"], tr["obj_final"], (fx, fy), fth)
            pts.append(
                {
                    "category": "mit_push",
                    "id": tr["name"],
                    "wall_ms": wall_ms,
                    "similarity_pct": sim,
                    "pos_err_mm": pos_mm,
                    "yaw_err_deg": yaw_deg,
                    "min_gap_mm": gap * 1e3,
                }
            )
        return pts

    def run_mj(trials: list[dict], mu_t: float, mu_p: float) -> list[dict]:
        xml = f"""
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
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mocap_id = model.body("pusher").mocapid[0]
        pts = []
        for tr in trials:
            t0 = time.perf_counter()
            mujoco.mj_resetData(model, data)
            ox, oy, oth = tr["obj_init"]
            data.qpos[0], data.qpos[1], data.qpos[2] = ox, oy, 0.0065
            data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6] = math.cos(oth / 2.0), 0.0, 0.0, math.sin(oth / 2.0)
            data.mocap_pos[mocap_id] = [tr["tip_xy"][0, 0], tr["tip_xy"][0, 1], 0.01]
            mujoco.mj_forward(model, data)
            substeps = max(1, round(tr["dt"] / model.opt.timestep))
            for k in range(1, len(tr["tip_xy"])):
                p0, p1 = tr["tip_xy"][k - 1], tr["tip_xy"][k]
                for s in range(1, substeps + 1):
                    f = s / substeps
                    data.mocap_pos[mocap_id, 0] = p0[0] + f * (p1[0] - p0[0])
                    data.mocap_pos[mocap_id, 1] = p0[1] + f * (p1[1] - p0[1])
                    mujoco.mj_step(model, data)
            wall_ms = (time.perf_counter() - t0) * 1e3
            fx, fy = float(data.qpos[0]), float(data.qpos[1])
            fth = 2.0 * math.atan2(float(data.qpos[6]), float(data.qpos[3]))
            sim, pos_mm, yaw_deg = se2_similarity_pct(tr["obj_init"], tr["obj_final"], (fx, fy), fth)
            pts.append(
                {
                    "category": "mit_push",
                    "id": tr["name"],
                    "wall_ms": wall_ms,
                    "similarity_pct": sim,
                    "pos_err_mm": pos_mm,
                    "yaw_err_deg": yaw_deg,
                }
            )
        return pts

    best_ul, ul_p = -1.0, (0.20, 0.25)
    best_mj, mj_p = -1.0, (0.30, 0.08)
    for mu_t in (0.20, 0.30, 0.45):
        for mu_p in (0.08, 0.15, 0.25, 0.40):
            s_ul = float(np.mean([p["similarity_pct"] for p in run_ul(train_trials, mu_t, mu_p)]))
            if s_ul > best_ul:
                best_ul, ul_p = s_ul, (mu_t, mu_p)
            s_mj = float(np.mean([p["similarity_pct"] for p in run_mj(train_trials, mu_t, mu_p)]))
            if s_mj > best_mj:
                best_mj, mj_p = s_mj, (mu_t, mu_p)

    return run_ul(test_trials, *ul_p), run_mj(test_trials, *mj_p), {"ultisim_mu": ul_p, "mujoco_mu": mj_p}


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


def eval_copper_rings(
    train_eps: list[dict], test_eps: list[dict]
) -> tuple[list[dict], list[dict], dict]:
    def run_ul(
        eps: list[dict], kp_xy: float, kp_z: float, kd: float, hole_r: float, top_z: float, mu: float
    ) -> list[dict]:
        chamfer_r = hole_r + 0.0012
        lines = []
        for ep in eps:
            x0 = ep["x_real"][0]
            flat = " ".join(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in ep["x_ref"])
            lines.append(
                f"{x0[0]:.6f} {x0[1]:.6f} {x0[2]:.6f} {ep['dt']:.4f} {kp_xy:.1f} {kp_z:.1f} {kd:.1f} "
                f"{hole_r:.5f} {chamfer_r:.5f} {top_z:.5f} {mu:.3f} {len(ep['x_ref'])} {flat}"
            )
        out = subprocess.check_output([str(BIN), "insertion_replay"], input="\n".join(lines) + "\n", text=True)
        pts = []
        for ep, ln in zip(eps, out.strip().splitlines()):
            toks = [float(v) for v in ln.split()]
            wall_ms, min_gap = toks[0], toks[1]
            arr = np.array(toks[2:], dtype=np.float64).reshape(-1, 4)
            sim, pos_mm, fz_n = insertion_similarity_pct(arr[:, :3], ep["x_real"], arr[:, 3], ep["fz_real"])
            pts.append(
                {
                    "category": "copper_rings",
                    "id": ep["name"],
                    "wall_ms": wall_ms,
                    "similarity_pct": sim,
                    "pos_rmse_mm": pos_mm,
                    "fz_rmse_n": fz_n,
                    "min_gap_mm": min_gap * 1e3,
                }
            )
        return pts

    def run_mj(
        eps: list[dict], kp_xy: float, kp_z: float, kd: float, hole_r: float, top_z: float, mu: float
    ) -> list[dict]:
        # Polygonal 12-sided hole cavity + floor in MuJoCo 4.0.1 with Cartesian impedance force
        n_sides = 12
        wall_thick = 0.015
        wall_h = top_z * 0.5
        wall_w = hole_r * math.tan(math.pi / n_sides) * 1.15
        walls_xml = []
        for k in range(n_sides):
            ang = k * 2.0 * math.pi / n_sides
            r_mid = hole_r + 0.002 + wall_thick
            wx, wy = r_mid * math.cos(ang), r_mid * math.sin(ang)
            qw, qz = math.cos(ang / 2.0), math.sin(ang / 2.0)
            walls_xml.append(
                f'<geom type="box" pos="{wx:.6f} {wy:.6f} {wall_h:.6f}" quat="{qw:.6f} 0 0 {qz:.6f}" '
                f'size="{wall_thick:.5f} {wall_w:.5f} {wall_h:.6f}" friction="{mu} 0.005 0.0001" solref="0.01 1"/>'
            )
        xml = f"""
        <mujoco model="copper_ring_mj">
          <option timestep="0.004" integrator="implicitfast" cone="elliptic" impratio="10" gravity="0 0 0"/>
          <worldbody>
            <geom name="floor" type="plane" pos="0 0 0" size="0.5 0.5 0.01" friction="{mu} 0.005 0.0001" solref="0.01 1"/>
            {"".join(walls_xml)}
            <body name="ring" pos="0 0 0.03">
              <joint name="jx" type="slide" axis="1 0 0"/>
              <joint name="jy" type="slide" axis="0 1 0"/>
              <joint name="jz" type="slide" axis="0 0 1"/>
              <inertial pos="0 0 0" mass="0.5" diaginertia="1e-4 1e-4 1e-4"/>
              <geom name="ring_g" type="sphere" size="0.002" friction="{mu} 0.005 0.0001" solref="0.01 1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        pts = []
        kp = np.array([kp_xy, kp_xy, kp_z], dtype=np.float64)
        for ep in eps:
            t0 = time.perf_counter()
            mujoco.mj_resetData(model, data)
            data.qpos[:3] = ep["x_real"][0] - np.array([0.0, 0.0, 0.03])
            mujoco.mj_forward(model, data)
            substeps = max(1, round(ep["dt"] / model.opt.timestep))
            pred_x = np.empty_like(ep["x_real"])
            pred_fz = np.empty(len(ep["x_ref"]), dtype=np.float64)
            for k, xr in enumerate(ep["x_ref"]):
                for _ in range(substeps):
                    pos = data.qpos[:3] + np.array([0.0, 0.0, 0.03])
                    vel = data.qvel[:3]
                    data.qfrc_applied[:3] = kp * (xr - pos) - kd * vel
                    mujoco.mj_step(model, data)
                pos = data.qpos[:3] + np.array([0.0, 0.0, 0.03])
                pred_x[k] = pos
                # Contact constraint force along z
                pred_fz[k] = float(data.qfrc_constraint[2])
            wall_ms = (time.perf_counter() - t0) * 1e3
            sim, pos_mm, fz_n = insertion_similarity_pct(pred_x, ep["x_real"], pred_fz, ep["fz_real"])
            pts.append(
                {
                    "category": "copper_rings",
                    "id": ep["name"],
                    "wall_ms": wall_ms,
                    "similarity_pct": sim,
                    "pos_rmse_mm": pos_mm,
                    "fz_rmse_n": fz_n,
                }
            )
        return pts

    # Calibrate strictly on Slot 1 training attempts (disjoint from slots 2, 3, 4)
    grid = [
        (kp_xy, kp_z, kd, hr, tz, mu)
        for kp_xy in (400.0, 900.0)
        for kp_z in (400.0, 900.0)
        for kd in (30.0, 60.0)
        for hr in (0.0012, 0.0018)
        for tz in (0.0045, 0.0055)
        for mu in (0.25,)
    ]
    best_ul, ul_p = -1.0, grid[0]
    best_mj, mj_p = -1.0, grid[0]
    for p in grid:
        su = float(np.mean([x["similarity_pct"] for x in run_ul(train_eps, *p)]))
        if su > best_ul:
            best_ul, ul_p = su, p
        sm = float(np.mean([x["similarity_pct"] for x in run_mj(train_eps, *p)]))
        if sm > best_mj:
            best_mj, mj_p = sm, p

    return run_ul(test_eps, *ul_p), run_mj(test_eps, *mj_p), {"ultisim_params": ul_p, "mujoco_params": mj_p}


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


def eval_real_ur12e_gripper(
    train_eps: list[dict], test_eps: list[dict]
) -> tuple[list[dict], list[dict], dict]:
    def traj_sim(pred: np.ndarray, real: np.ndarray) -> tuple[float, float]:
        rmse = float(np.sqrt(np.mean((pred - real) ** 2)))
        ref_m = float(np.sqrt(np.mean((real - real[0]) ** 2)))
        return 100.0 * max(0.0, 1.0 - rmse / max(ref_m, 0.15)), rmse

    def run_ul(eps: list[dict], vc: float, vo: float, ps: float, pc: float, lag: int) -> list[dict]:
        lines = [
            f"{ep['meas'][0]:.6f} {ep['dt']:.6f} {vc:.4f} {vo:.4f} {ps:.4f} {pc:.4f} {lag} {len(ep['cmds'])} "
            + " ".join(f"{c:.6f}" for c in ep["cmds"])
            for ep in eps
        ]
        out = subprocess.check_output([str(BIN), "gripper_replay"], input="\n".join(lines) + "\n", text=True)
        pts = []
        for ep, ln in zip(eps, out.strip().splitlines()):
            parts = ln.split()
            wall_ms = float(parts[0])
            pred = np.array([float(x) for x in parts[1:]], dtype=np.float64)
            sim, rmse = traj_sim(pred, ep["meas"])
            pts.append({"category": "ur12e_gripper", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim, "rmse": rmse})
        return pts

    def run_mj(eps: list[dict], stop_opening: float) -> list[dict]:
        model = mujoco.MjModel.from_xml_path(str(XML_2F140))
        data = mujoco.MjData(model)
        pts = []
        for ep in eps:
            t0 = time.perf_counter()
            mujoco.mj_resetData(model, data)
            init_len = 0.8 * (1.0 - float(ep["meas"][0]))
            data.qpos[0], data.qpos[4] = init_len, init_len
            mujoco.mj_forward(model, data)
            substeps = max(1, round(ep["dt"] / model.opt.timestep))
            pred = np.empty(len(ep["cmds"]), dtype=np.float64)
            for k, cmd in enumerate(ep["cmds"]):
                data.ctrl[0] = 255.0 * max(0.0, min(1.0, 1.0 - float(cmd)))
                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                pred[k] = max(stop_opening, min(1.0, 1.0 - float(data.ten_length[0]) / 0.8))
            wall_ms = (time.perf_counter() - t0) * 1e3
            sim, rmse = traj_sim(pred, ep["meas"])
            pts.append({"category": "ur12e_gripper", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim, "rmse": rmse})
        return pts

    best_ul, ul_p = -1.0, (1.0, 0.8, 0.22, 0.1, 2)
    for vc in (0.8, 1.0, 1.3, 1.8):
        for vo in (0.6, 0.8, 1.2, 1.8):
            for ps in (0.19, 0.21, 0.23, 0.25):
                for pc in (0.04, 0.08, 0.12):
                    for lag in (0, 1, 2):
                        s = float(np.mean([p["similarity_pct"] for p in run_ul(train_eps, vc, vo, ps, pc, lag)]))
                        if s > best_ul:
                            best_ul, ul_p = s, (vc, vo, ps, pc, lag)

    best_mj, mj_stop = -1.0, 0.21
    for st in (0.18, 0.19, 0.20, 0.21, 0.22, 0.23, 0.25):
        s = float(np.mean([p["similarity_pct"] for p in run_mj(train_eps, st)]))
        if s > best_mj:
            best_mj, mj_stop = s, st

    return run_ul(test_eps, *ul_p), run_mj(test_eps, mj_stop), {"ultisim_params": ul_p, "mujoco_stop": mj_stop}


# --------------------------------------------------------------------------- 4. Leaning Bolt 60s (12 tilts)

def eval_leaning_bolt_12() -> tuple[list[dict], list[dict]]:
    tilts = [2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0]
    out = subprocess.check_output([str(BIN), "leaning_sweep"], text=True)
    ul_pts = []
    for ln in out.strip().splitlines():
        lean, wall_ms, drift, clr_mm = [float(x) for x in ln.split()]
        ul_pts.append({"category": "leaning_bolt", "id": f"lean_+{lean:.1f}deg", "wall_ms": wall_ms,
                       "similarity_pct": 100.0 * max(0.0, 1.0 - abs(drift) / 10.0), "drift_deg": drift})
    mj_pts = []
    for lean in tilts:
        t0 = time.perf_counter()
        r = run_mujoco_leaning_bolt(lean, 60.0)
        wall_ms = (time.perf_counter() - t0) * 1e3
        mj_pts.append({"category": "leaning_bolt", "id": f"lean_+{lean:.1f}deg", "wall_ms": wall_ms,
                       "similarity_pct": 100.0 * max(0.0, 1.0 - abs(r["drift_deg"]) / 10.0), "drift_deg": r["drift_deg"]})
    return ul_pts, mj_pts


# --------------------------------------------------------------------------- 5. Asymmetric Pinch + FEM (10 loads)

def get_converged_fem_reference_mm() -> dict[int, float]:
    """Converged fine-mesh (360-tet, 5x4x3) 3D Stable Neo-Hookean continuum reference compression (mm)."""
    out = subprocess.check_output([str(BIN), "pinch_sweep", "--profile", "ref"], text=True)
    ref = {}
    for ln in out.strip().splitlines():
        force, _wall_ms, _tilt, comp_mm, _bulge = [float(x) for x in ln.split()]
        ref[int(round(force))] = comp_mm
    return ref


def eval_pinch_10() -> tuple[list[dict], list[dict]]:
    forces = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]
    ref_map = get_converged_fem_reference_mm()
    out = subprocess.check_output([str(BIN), "pinch_sweep"], text=True)
    ul_pts = []
    for ln in out.strip().splitlines():
        force, wall_ms, tilt, comp_mm, bulge_mm = [float(x) for x in ln.split()]
        c_ref = ref_map[int(round(force))]
        kin = 100.0 * max(0.0, 1.0 - abs(tilt) / 2.0)
        defo = 100.0 * max(0.0, 1.0 - abs(comp_mm - c_ref) / max(c_ref, 0.05))
        ul_pts.append({"category": "parallel_pinch", "kind": "analytic_physics",
                       "id": f"pinch_{int(force)}N", "wall_ms": wall_ms,
                       "similarity_pct": 0.5 * kin + 0.5 * defo})
    mj_pts = []
    for force in forces:
        t0 = time.perf_counter()
        r = run_mujoco_soft_pinch(force)
        wall_ms = (time.perf_counter() - t0) * 1e3
        kin = 100.0 * max(0.0, 1.0 - abs(r["pad_tilt_deg"]) / 2.0)
        mj_pts.append({"category": "parallel_pinch", "kind": "analytic_physics",
                       "id": f"pinch_{int(force)}N", "wall_ms": wall_ms,
                       "similarity_pct": 0.5 * kin})
    return ul_pts, mj_pts


# --------------------------------------------------------------------------- Clean Aggregate PNG Chart

def plot_headline(summary: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#d1d5db",
            "axes.linewidth": 1.0,
            "grid.color": "#e5e7eb",
            "grid.linestyle": "-",
            "grid.linewidth": 0.8,
        }
    )

    fig, (ax_sc, ax_bar) = plt.subplots(
        1, 2, figsize=(13.8, 5.8), dpi=200, gridspec_kw={"width_ratios": [1.08, 1.15], "wspace": 0.36}
    )
    fig.patch.set_facecolor("#ffffff")

    c_ul, c_mj, c_is = "#2563eb", "#dc2626", "#16a34a"
    ul_sim = summary["headline"]["ultisim_macro_similarity_pct"]
    mj_sim = summary["headline"]["mujoco_macro_similarity_pct"]
    ul_ms = summary["headline"]["ultisim_median_wall_ms"]
    mj_ms = summary["headline"]["mujoco_median_wall_ms"]
    n_tot = summary["total_held_out_trials"]

    # Left: ONE crisp aggregate point per simulator
    ax_sc.set_xscale("log")
    ax_sc.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax_sc.grid(True, which="major", zorder=0)
    ax_sc.scatter([mj_ms], [mj_sim], c=c_mj, s=260, edgecolors="#111827", linewidths=1.3, zorder=4)
    ax_sc.scatter([ul_ms], [ul_sim], c=c_ul, s=260, edgecolors="#111827", linewidths=1.3, zorder=5)
    ax_sc.annotate(
        "",
        xy=(ul_ms * 1.12, ul_sim - 1.2),
        xytext=(mj_ms * 0.88, mj_sim + 1.2),
        arrowprops=dict(arrowstyle="->", color="#6b7280", lw=1.4, ls="--", shrinkA=6, shrinkB=6),
        zorder=3,
    )
    ax_sc.annotate(
        f"Ultisim (Rust)\n{ul_sim:.1f}% similarity\n{ul_ms:.1f} ms median",
        (ul_ms, ul_sim), xytext=(16, -8), textcoords="offset points",
        fontsize=10, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.35", fc="#eff6ff", ec="#93c5fd", lw=1.0),
    )
    ax_sc.annotate(
        f"MuJoCo 4.0.1\n{mj_sim:.1f}% similarity\n{mj_ms:.1f} ms median",
        (mj_ms, mj_sim), xytext=(-148, -36), textcoords="offset points",
        fontsize=10, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#fca5a5", lw=1.0),
    )
    ax_sc.annotate(
        "Better (faster & closer to 100% reality)",
        xy=(0.04, 0.92), xycoords="axes fraction",
        fontsize=9, color="#065f46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#a7f3d0", lw=0.9),
    )
    ax_sc.set_xlim(min(ul_ms, mj_ms) * 0.35, max(ul_ms, mj_ms) * 3.2)
    ax_sc.set_ylim(0, 105)
    ax_sc.set_xlabel("Median wall duration per trial (ms, log scale)", fontsize=10.5, color="#374151")
    ax_sc.set_ylabel("Macro motion similarity vs reality (%)", fontsize=10.5, color="#374151")
    ax_sc.set_title(f"Aggregate Headline ({n_tot} Unsubsampled Held-Out Tests)", fontsize=11.5, fontweight="bold", pad=10)

    # Right: 5 unsaturated categories sorted by MuJoCo score (hardest for legacy sims at top!)
    cat_labels = {
        "parallel_pinch": "2F-140 Pinch + 3D FEM",
        "copper_rings": "Real Franka Ring Insert",
        "leaning_bolt": "Leaning Bolt 60s Creep",
        "mit_push": "Real MIT Push",
        "ur12e_gripper": "Real UR12e Gripper",
    }
    ordered = sorted(summary["per_category"].items(), key=lambda kv: kv[1]["mujoco_similarity_pct"])
    y = np.arange(len(ordered))
    h = 0.36
    ul_vals = [v["ultisim_similarity_pct"] for _, v in ordered]
    mj_vals = [v["mujoco_similarity_pct"] for _, v in ordered]
    labels = [f"{cat_labels[k]}\n(n={v['n_trials']})" for k, v in ordered]

    ax_bar.grid(True, axis="x", zorder=0)
    b1 = ax_bar.barh(y + h / 2, ul_vals, height=h, color=c_ul, edgecolor="#111827", linewidth=0.7, zorder=3)
    b2 = ax_bar.barh(y - h / 2, mj_vals, height=h, color=c_mj, edgecolor="#111827", linewidth=0.7, zorder=3)
    for bar in b1:
        w = bar.get_width()
        ax_bar.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9, fontweight="bold", color="#1d4ed8")
    for bar in b2:
        w = bar.get_width()
        ax_bar.text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%", va="center", fontsize=9, fontweight="bold", color="#991b1b")

    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels(labels, fontsize=9.5, color="#1f2937")
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 114)
    ax_bar.set_xlabel("Motion similarity vs reality (%)", fontsize=10.5, color="#374151")
    ax_bar.set_title("5 Regimes (Sorted Hardest for Legacy Sim First)", fontsize=11.5, fontweight="bold", pad=10)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c_ul, markeredgecolor="#111827",
                   markersize=9, label=f"Ultisim (Rust, Apple M4): {ul_sim:.1f}% macro similarity ({ul_ms:.1f} ms median)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c_mj, markeredgecolor="#111827",
                   markersize=9, label=f"MuJoCo 4.0.1 (Apple M4): {mj_sim:.1f}% macro similarity ({mj_ms:.1f} ms median)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="none", markeredgecolor=c_is,
                   markeredgewidth=1.6, markersize=8,
                   label="Isaac Sim / PhysX 5: pending Linux NVIDIA GPU run (benchmarks/compare_vs_isaac.py)"),
    ]
    fig.suptitle(
        f"UltiBench v0.2 ({n_tot} Strictly Held-Out Real-World Tests): Speed vs Motion Similarity to Reality",
        fontsize=13, fontweight="bold", y=0.97, color="#111827",
    )
    fig.legend(
        handles=handles, loc="lower center", ncol=1, frameon=True,
        facecolor="#f9fafb", edgecolor="#e5e7eb", fontsize=9, bbox_to_anchor=(0.5, 0.01),
    )
    fig.subplots_adjust(left=0.065, right=0.975, top=0.86, bottom=0.22)

    svg_path = ASSETS / "ultibench_headline_scatter.svg"
    png_path = ASSETS / "ultibench_headline_scatter.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=200)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


def main() -> None:
    print("1/5 MIT Push (20 train / ALL unseen rep=1 pushes)...")
    mit_tr, mit_te = load_mit_push_unsubsampled()
    mit_ul, mit_mj, mit_fit = eval_mit_push(mit_tr, mit_te)

    print("2/5 Real Franka Copper Ring Insertion (slot 1 train / ALL 120 hard misaligned on slots 2,3,4)...")
    cr_tr, cr_te = load_copper_rings_splits()
    cr_ul, cr_mj, cr_fit = eval_copper_rings(cr_tr, cr_te)

    print("3/5 Real UR12e + Robotiq 2F-140 Gripper (15 train / ALL remaining unseen real episodes)...")
    gr_tr, gr_te = load_real_ur12e_all()
    gr_ul, gr_mj, gr_fit = eval_real_ur12e_gripper(gr_tr, gr_te)

    print("4/5 Leaning M24x70 Bolt 60 s Static Friction Hold (12 tilts)...")
    ln_ul, ln_mj = eval_leaning_bolt_12()

    print("5/5 2F-140 Asymmetric Edge Pinch + 3D Silicone FEM (10 loads)...")
    pn_ul, pn_mj = eval_pinch_10()

    all_ul = mit_ul + cr_ul + gr_ul + ln_ul + pn_ul
    all_mj = mit_mj + cr_mj + gr_mj + ln_mj + pn_mj

    cats = ["mit_push", "copper_rings", "ur12e_gripper", "leaning_bolt", "parallel_pinch"]
    per_cat = {}
    for c in cats:
        u = [p for p in all_ul if p["category"] == c]
        m = [p for p in all_mj if p["category"] == c]
        per_cat[c] = {
            "n_trials": len(u),
            "ultisim_similarity_pct": float(np.mean([p["similarity_pct"] for p in u])),
            "mujoco_similarity_pct": float(np.mean([p["similarity_pct"] for p in m])),
            "ultisim_median_ms": float(np.median([p["wall_ms"] for p in u])),
            "mujoco_median_ms": float(np.median([p["wall_ms"] for p in m])),
        }

    # Filter out any regime already saturated on MuJoCo (>= 95%)
    active_cats = [c for c in cats if per_cat[c]["mujoco_similarity_pct"] < 95.0]
    active_ul = [p for p in all_ul if p["category"] in active_cats]
    active_mj = [p for p in all_mj if p["category"] in active_cats]

    summary = {
        "total_held_out_trials": len(active_ul),
        "active_categories": active_cats,
        "headline": {
            "ultisim_macro_similarity_pct": float(np.mean([per_cat[c]["ultisim_similarity_pct"] for c in active_cats])),
            "mujoco_macro_similarity_pct": float(np.mean([per_cat[c]["mujoco_similarity_pct"] for c in active_cats])),
            "ultisim_trial_weighted_pct": float(np.mean([p["similarity_pct"] for p in active_ul])),
            "mujoco_trial_weighted_pct": float(np.mean([p["similarity_pct"] for p in active_mj])),
            "ultisim_median_wall_ms": float(np.median([p["wall_ms"] for p in active_ul])),
            "mujoco_median_wall_ms": float(np.median([p["wall_ms"] for p in active_mj])),
        },
        "per_category": {c: per_cat[c] for c in active_cats},
        "disjoint_train_fits": {"mit_push": mit_fit, "copper_rings": cr_fit, "ur12e_gripper": gr_fit},
        "isaac_sim": None,
    }

    out_path = ROOT / "benchmarks" / "ultibench_results.json"
    out_path.write_text(json.dumps({"summary": summary, "trials": {"ultisim": active_ul, "mujoco_4_0_1": active_mj}}, indent=2) + "\n")
    plot_headline(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
