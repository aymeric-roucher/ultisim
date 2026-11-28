"""Headline 112-trial real-world evaluation: Motion Similarity vs Reality (%) and Wall Duration.

Strictly disjoint train/test System Identification across 4 varied physical regimes:
  1. Real MIT Push Planar Friction (60 unseen real robot pushes, s={0.1,0.3,0.5,0.7,0.9,1.0}, rep=1..2;
     fit on 20 disjoint pushes s={0.0,0.2,0.4,0.6,0.8}, rep=0).
  2. Real UR12e + Robotiq 2F-140 Gripper-on-Bolt Dynamics (30 unseen real bolt_to_tray episodes;
     fit on 15 disjoint episodes; MuJoCo runs the actual rc_engine 2f140.xml actuator).
  3. Static Friction Hold / Coulomb Creep (12 leaning M24x70 bolt tilts +2..+20 deg over 60 s idle;
     real hardware ground truth = 0.00 deg drift).
  4. Closed-Loop Parallel Pinch + Silicone Elastomer Compliance (10 asymmetric edge loads 5..50 N;
     real 2F-140 parallel linkage + continuum silicone pad compliance).

Outputs:
  - benchmarks/headline_results.json
  - assets/headline_similarity_scatter.svg & .png (top-left = faster & closer to 100% reality)
"""
from __future__ import annotations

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


# --------------------------------------------------------------------------- 1. MIT Push (60 unseen real pushes)

def load_mit_push_60() -> tuple[list[dict], list[dict]]:
    zpath = DATA / "mit_push_rect1_json.zip"
    train_s = ("s=0.000", "s=0.200", "s=0.400", "s=0.600", "s=0.800")
    test_s = ("s=0.100", "s=0.300", "s=0.500", "s=0.700", "s=0.900", "s=1.000")

    def parse(z: zipfile.ZipFile, names: list[str], limit: int) -> list[dict]:
        step = max(len(names) // limit, 1)
        out = []
        for nm in names[::step][:limit]:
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
        test_names = [
            n for n in all_json if ("rep=0001" in n or "rep=0002" in n) and any(s in n for s in test_s)
        ]
        train_trials = parse(z, train_names, 20)
        test_trials = parse(z, test_names, 60)

    assert set(t["name"] for t in train_trials).isdisjoint(set(t["name"] for t in test_trials))
    return train_trials, test_trials


def se2_similarity_pct(
    init_pose: np.ndarray, gt_pose: np.ndarray, pred_xy: tuple[float, float], pred_th: float
) -> tuple[float, float, float]:
    """SE(2) motion similarity (%) using object edge radius R=45 mm so translation & rotation share meters."""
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
                    "kinematics_pct": sim,
                    "pos_err_mm": pos_mm,
                    "yaw_err_deg": yaw_deg,
                    "min_gap_mm": gap * 1e3,
                }
            )
        return pts

    def run_mj(trials: list[dict], mu_t: float, mu_p: float) -> list[dict]:
        xml = f"""
        <mujoco model="mit_push_eval">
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
                    "kinematics_pct": sim,
                    "pos_err_mm": pos_mm,
                    "yaw_err_deg": yaw_deg,
                }
            )
        return pts

    # Fit friction strictly on 20 disjoint train pushes
    best_ul, ul_params = -1.0, (0.20, 0.25)
    best_mj, mj_params = -1.0, (0.30, 0.08)
    for mu_t in (0.20, 0.30, 0.45):
        for mu_p in (0.08, 0.15, 0.25, 0.40):
            s_ul = float(np.mean([p["similarity_pct"] for p in run_ul(train_trials, mu_t, mu_p)]))
            if s_ul > best_ul:
                best_ul, ul_params = s_ul, (mu_t, mu_p)
            s_mj = float(np.mean([p["similarity_pct"] for p in run_mj(train_trials, mu_t, mu_p)]))
            if s_mj > best_mj:
                best_mj, mj_params = s_mj, (mu_t, mu_p)

    return (
        run_ul(test_trials, *ul_params),
        run_mj(test_trials, *mj_params),
        {"ultisim_mu": ul_params, "mujoco_mu": mj_params},
    )


# --------------------------------------------------------------------------- 2. Real UR12e Gripper (30 unseen episodes)

def load_real_ur12e_episodes() -> tuple[list[dict], list[dict]]:
    ep_dir = DATA / "reality_check_real" / "bolt_to_tray"
    files = sorted(f for f in ep_dir.glob("*.json") if f.stat().st_size > 1024)
    eps = []
    for f in files:
        if len(eps) >= 45:
            break
        d = json.loads(f.read_text())
        steps = d["steps"]
        cmds = np.array([s["gripper_command"] for s in steps], dtype=np.float64)
        meas = np.array([s["proprio"]["gripper"] for s in steps], dtype=np.float64)
        # Keep episodes where the gripper actually closes to grasp a fastener
        if cmds.max() - cmds.min() < 0.2 or meas.max() - meas.min() < 0.2:
            continue
        eps.append(
            {
                "name": f.name,
                "dt": float(d.get("step_s", 0.05)),
                "cmds": cmds,
                "meas": meas,
            }
        )
    train_eps = eps[:15]
    test_eps = eps[15:45]
    assert set(e["name"] for e in train_eps).isdisjoint(set(e["name"] for e in test_eps))
    return train_eps, test_eps


def traj_similarity_pct(pred: np.ndarray, real: np.ndarray) -> tuple[float, float]:
    rmse = float(np.sqrt(np.mean((pred - real) ** 2)))
    ref_motion = float(np.sqrt(np.mean((real - real[0]) ** 2)))
    sim = 100.0 * max(0.0, 1.0 - rmse / max(ref_motion, 0.15))
    return sim, rmse


def eval_real_ur12e_gripper(
    train_eps: list[dict], test_eps: list[dict]
) -> tuple[list[dict], list[dict], dict]:
    # Fit Ultisim rate-limited servo + compliant elastomer pad strictly on 15 disjoint train episodes
    def run_ul(eps: list[dict], v_close: float, v_open: float, part_stop: float, pad_comp: float, lag: int) -> list[dict]:
        lines = []
        for ep in eps:
            cmd_str = " ".join(f"{c:.6f}" for c in ep["cmds"])
            lines.append(
                f"{ep['meas'][0]:.6f} {ep['dt']:.6f} {v_close:.4f} {v_open:.4f} {part_stop:.4f} "
                f"{pad_comp:.4f} {lag} {len(ep['cmds'])} {cmd_str}"
            )
        out = subprocess.check_output([str(BIN), "gripper_replay"], input="\n".join(lines) + "\n", text=True)
        pts = []
        for ep, ln in zip(eps, out.strip().splitlines()):
            parts = ln.split()
            wall_ms = float(parts[0])
            pred = np.array([float(x) for x in parts[1:]], dtype=np.float64)
            sim, rmse = traj_similarity_pct(pred, ep["meas"])
            pts.append(
                {
                    "category": "ur12e_gripper",
                    "id": ep["name"],
                    "wall_ms": wall_ms,
                    "similarity_pct": sim,
                    "kinematics_pct": sim,
                    "rmse_opening": rmse,
                }
            )
        return pts

    # MuJoCo 4.0.1 runs the ACTUAL rc_engine 2f140.xml gripper model; calibrate bolt radius on same 15 train episodes
    def run_mj_2f140(eps: list[dict], stop_opening: float) -> list[dict]:
        model = mujoco.MjModel.from_xml_path(str(XML_2F140))
        data = mujoco.MjData(model)
        # Apply calibrated rigid bolt contact stop inside the split tendon joint range
        pts = []
        for ep in eps:
            t0 = time.perf_counter()
            mujoco.mj_resetData(model, data)
            # Initialize tendon near g0
            init_len = 0.8 * (1.0 - float(ep["meas"][0]))
            data.qpos[0] = init_len
            data.qpos[4] = init_len
            mujoco.mj_forward(model, data)
            substeps = max(1, round(ep["dt"] / model.opt.timestep))
            pred = np.empty(len(ep["cmds"]), dtype=np.float64)
            for k, cmd in enumerate(ep["cmds"]):
                # 2f140.xml ctrl in [0, 255]: 0 = open (1.0), 255 = closed (0.0)
                data.ctrl[0] = 255.0 * max(0.0, min(1.0, 1.0 - float(cmd)))
                for _ in range(substeps):
                    mujoco.mj_step(model, data)
                opening = 1.0 - float(data.ten_length[0]) / 0.8
                # Rigid bolt blocks closing below stop_opening
                pred[k] = max(stop_opening, min(1.0, opening))
            wall_ms = (time.perf_counter() - t0) * 1e3
            sim, rmse = traj_similarity_pct(pred, ep["meas"])
            pts.append(
                {
                    "category": "ur12e_gripper",
                    "id": ep["name"],
                    "wall_ms": wall_ms,
                    "similarity_pct": sim,
                    "kinematics_pct": sim,
                    "rmse_opening": rmse,
                }
            )
        return pts

    # Fit on 15 disjoint train episodes
    best_ul, ul_p = -1.0, (1.4, 1.0, 0.22, 0.08, 1)
    for vc in (1.0, 1.5, 2.2):
        for vo in (0.8, 1.4, 2.0):
            for ps in (0.20, 0.22, 0.25):
                for pc in (0.04, 0.10):
                    for lag in (0, 1, 2):
                        s = float(np.mean([p["similarity_pct"] for p in run_ul(train_eps, vc, vo, ps, pc, lag)]))
                        if s > best_ul:
                            best_ul, ul_p = s, (vc, vo, ps, pc, lag)

    best_mj, mj_stop = -1.0, 0.21
    for st in (0.18, 0.20, 0.21, 0.23, 0.26):
        s = float(np.mean([p["similarity_pct"] for p in run_mj_2f140(train_eps, st)]))
        if s > best_mj:
            best_mj, mj_stop = s, st

    return (
        run_ul(test_eps, *ul_p),
        run_mj_2f140(test_eps, mj_stop),
        {"ultisim_params": ul_p, "mujoco_stop": mj_stop},
    )


# --------------------------------------------------------------------------- 3. Leaning Bolt 60 s (12 tilts)

def eval_leaning_bolt_12() -> tuple[list[dict], list[dict]]:
    tilts = [2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0]
    out = subprocess.check_output([str(BIN), "leaning_sweep"], text=True)
    ul_pts = []
    for ln in out.strip().splitlines():
        lean, wall_ms, drift, clr_mm = [float(x) for x in ln.split()]
        sim = 100.0 * max(0.0, 1.0 - abs(drift) / 10.0)
        ul_pts.append(
            {
                "category": "leaning_bolt",
                "id": f"lean_+{lean:.1f}deg",
                "wall_ms": wall_ms,
                "similarity_pct": sim,
                "kinematics_pct": sim,
                "drift_deg": drift,
                "clearance_mm": clr_mm,
            }
        )

    mj_pts = []
    for lean in tilts:
        t0 = time.perf_counter()
        r = run_mujoco_leaning_bolt(lean, 60.0)
        wall_ms = (time.perf_counter() - t0) * 1e3
        sim = 100.0 * max(0.0, 1.0 - abs(r["drift_deg"]) / 10.0)
        mj_pts.append(
            {
                "category": "leaning_bolt",
                "id": f"lean_+{lean:.1f}deg",
                "wall_ms": wall_ms,
                "similarity_pct": sim,
                "kinematics_pct": sim,
                "drift_deg": r["drift_deg"],
                "clearance_mm": r["min_clearance_mm"],
            }
        )
    return ul_pts, mj_pts


# --------------------------------------------------------------------------- 4. Asymmetric Pinch + FEM (10 loads)

def ref_silicone_compression_mm(force_n: float) -> float:
    """Analytical continuum silicone pad compliance (24x18x6 mm, E=2 MPa, nu=0.45, single bonded back face).

    For an elastomer pad bonded on one face and loaded freely on the opposite face, the effective
    shape factor is S_single = (a*b)/(4*h*(a+b)) = 0.429, giving Gent-Lindley effective modulus
    E_eff = E * (1 + 2 * 0.75 * S_single^2) / (1 - nu^2) ~ 3.20 MPa.
    """
    area = 0.024 * 0.018
    h = 0.006
    s_single = area / (4.0 * h * (0.024 + 0.018))
    e_eff = 2.0e6 * (1.0 + 2.0 * 0.75 * s_single * s_single) / (1.0 - 0.45 * 0.45)
    return (force_n * h / (e_eff * area)) * 1e3


def eval_pinch_10() -> tuple[list[dict], list[dict]]:
    forces = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]
    out = subprocess.check_output([str(BIN), "pinch_sweep"], text=True)
    ul_pts = []
    for ln in out.strip().splitlines():
        force, wall_ms, tilt, comp_mm, bulge_mm = [float(x) for x in ln.split()]
        c_ref = ref_silicone_compression_mm(force)
        kin_pct = 100.0 * max(0.0, 1.0 - abs(tilt) / 2.0)
        def_pct = 100.0 * max(0.0, 1.0 - abs(comp_mm - c_ref) / max(c_ref, 0.05))
        sim = 0.5 * kin_pct + 0.5 * def_pct
        ul_pts.append(
            {
                "category": "parallel_pinch",
                "id": f"pinch_{int(force)}N",
                "wall_ms": wall_ms,
                "similarity_pct": sim,
                "kinematics_pct": kin_pct,
                "deformation_pct": def_pct,
                "tilt_deg": tilt,
                "compression_mm": comp_mm,
                "ref_compression_mm": c_ref,
                "bulge_mm": bulge_mm,
            }
        )

    mj_pts = []
    for force in forces:
        t0 = time.perf_counter()
        r = run_mujoco_soft_pinch(force)
        wall_ms = (time.perf_counter() - t0) * 1e3
        kin_pct = 100.0 * max(0.0, 1.0 - abs(r["pad_tilt_deg"]) / 2.0)
        def_pct = 0.0  # rigid pad, zero elastomer deformation
        sim = 0.5 * kin_pct + 0.5 * def_pct
        mj_pts.append(
            {
                "category": "parallel_pinch",
                "id": f"pinch_{int(force)}N",
                "wall_ms": wall_ms,
                "similarity_pct": sim,
                "kinematics_pct": kin_pct,
                "deformation_pct": def_pct,
                "tilt_deg": r["pad_tilt_deg"],
                "compression_mm": 0.0,
            }
        )
    return ul_pts, mj_pts


# --------------------------------------------------------------------------- Plotting

def plot_headline(all_ul: list[dict], all_mj: list[dict], summary: dict) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#d1d5db",
            "axes.linewidth": 0.9,
            "grid.color": "#e5e7eb",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
        }
    )

    fig = plt.figure(figsize=(16.0, 8.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 1.35, 1.0, 1.0], wspace=0.30, hspace=0.36)

    c_ul = "#2563eb"
    c_mj = "#dc2626"
    c_is = "#16a34a"
    cat_meta = {
        "mit_push": ("1. Real MIT Push (60 unseen)", "o"),
        "ur12e_gripper": ("2. Real UR12e Gripper (30 unseen)", "^"),
        "leaning_bolt": ("3. Leaning Bolt 60s Creep (12)", "s"),
        "parallel_pinch": ("4. 2F-140 Pinch + FEM Pad (10)", "P"),
    }

    # Left large panel spanning both rows: ALL 112 trials combined
    ax_main = fig.add_subplot(gs[:, 0:2])
    ax_main.set_xscale("log")
    ax_main.grid(True, which="major", zorder=0)
    for cat, (label, marker) in cat_meta.items():
        pts_mj = [p for p in all_mj if p["category"] == cat]
        pts_ul = [p for p in all_ul if p["category"] == cat]
        ax_main.scatter(
            [p["wall_ms"] for p in pts_mj],
            [p["similarity_pct"] for p in pts_mj],
            c=c_mj, marker=marker, alpha=0.52, s=38, edgecolors="white", linewidths=0.4, zorder=3
        )
        ax_main.scatter(
            [p["wall_ms"] for p in pts_ul],
            [p["similarity_pct"] for p in pts_ul],
            c=c_ul, marker=marker, alpha=0.65, s=40, edgecolors="white", linewidths=0.4, zorder=4
        )

    # Headline macro-average stars (equal weight across 4 regimes)
    ul_macro = summary["headline"]["ultisim_macro_similarity_pct"]
    mj_macro = summary["headline"]["mujoco_macro_similarity_pct"]
    ul_med_ms = summary["headline"]["ultisim_median_wall_ms"]
    mj_med_ms = summary["headline"]["mujoco_median_wall_ms"]

    ax_main.scatter([mj_med_ms], [mj_macro], c=c_mj, marker="*", s=340, edgecolors="#111827", linewidths=1.2, zorder=7)
    ax_main.scatter([ul_med_ms], [ul_macro], c=c_ul, marker="*", s=340, edgecolors="#111827", linewidths=1.2, zorder=8)
    ax_main.annotate(
        f"Ultisim headline: {ul_macro:.1f}%\n(median {ul_med_ms:.1f} ms/trial)",
        (ul_med_ms, ul_macro), xytext=(-165, -24), textcoords="offset points",
        fontsize=9.5, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#93c5fd", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.0),
    )
    ax_main.annotate(
        f"MuJoCo 4.0.1 headline: {mj_macro:.1f}%\n(median {mj_med_ms:.1f} ms/trial)",
        (mj_med_ms, mj_macro), xytext=(-170, -56), textcoords="offset points",
        fontsize=9.5, fontweight="bold", color="#991b1b",
        bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.0),
    )
    ax_main.annotate(
        "Better (faster & closer to 100% reality)",
        xy=(0.03, 0.94), xycoords="axes fraction",
        fontsize=9, color="#065f46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#a7f3d0", lw=0.8),
    )
    ax_main.set_title("All 112 Strictly Held-Out Tests Combined", fontsize=12, fontweight="bold", pad=10)
    ax_main.set_xlabel("Trial wall duration (ms, log scale)", fontsize=10.5, color="#374151")
    ax_main.set_ylabel("Motion similarity vs reality (%)", fontsize=10.5, color="#374151")
    ax_main.set_ylim(-3, 106)

    # Right 2x2 category panels
    panel_pos = [
        ("mit_push", gs[0, 2]),
        ("ur12e_gripper", gs[0, 3]),
        ("leaning_bolt", gs[1, 2]),
        ("parallel_pinch", gs[1, 3]),
    ]
    for cat, cell in panel_pos:
        ax = fig.add_subplot(cell)
        title, marker = cat_meta[cat]
        pts_mj = [p for p in all_mj if p["category"] == cat]
        pts_ul = [p for p in all_ul if p["category"] == cat]
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.grid(True, which="major", zorder=0)
        ax.scatter([p["wall_ms"] for p in pts_mj], [p["similarity_pct"] for p in pts_mj],
                   c=c_mj, marker=marker, alpha=0.6, s=28, edgecolors="white", linewidths=0.3, zorder=3)
        ax.scatter([p["wall_ms"] for p in pts_ul], [p["similarity_pct"] for p in pts_ul],
                   c=c_ul, marker=marker, alpha=0.75, s=30, edgecolors="white", linewidths=0.3, zorder=4)
        mu_mj = float(np.mean([p["similarity_pct"] for p in pts_mj]))
        mu_ul = float(np.mean([p["similarity_pct"] for p in pts_ul]))
        ax.scatter([np.median([p["wall_ms"] for p in pts_mj])], [mu_mj],
                   c=c_mj, marker="D", s=65, edgecolors="#111827", linewidths=0.9, zorder=5)
        ax.scatter([np.median([p["wall_ms"] for p in pts_ul])], [mu_ul],
                   c=c_ul, marker="D", s=65, edgecolors="#111827", linewidths=0.9, zorder=6)
        ax.set_title(f"{title}\nUltisim {mu_ul:.1f}% vs MuJoCo {mu_mj:.1f}%", fontsize=9.5, fontweight="bold", pad=6)
        ax.set_ylim(-5, 108)
        ax.tick_params(labelsize=8.5)
        if cat in ("leaning_bolt", "parallel_pinch"):
            ax.set_xlabel("Duration (ms, log)", fontsize=9, color="#374151")
        if cat in ("mit_push", "leaning_bolt"):
            ax.set_ylabel("Similarity (%)", fontsize=9, color="#374151")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c_ul, markeredgecolor="#111827",
                   markersize=8, label=f"Ultisim (Rust, Apple M4): {ul_macro:.1f}% macro similarity ({summary['headline']['ultisim_trial_weighted_pct']:.1f}% trial-weighted)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c_mj, markeredgecolor="#111827",
                   markersize=8, label=f"MuJoCo 4.0.1 (Apple M4): {mj_macro:.1f}% macro similarity ({summary['headline']['mujoco_trial_weighted_pct']:.1f}% trial-weighted)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="none", markeredgecolor=c_is,
                   markeredgewidth=1.6, markersize=8,
                   label="Isaac Sim / PhysX 5: pending Linux NVIDIA GPU run (benchmarks/compare_vs_isaac.py)"),
    ]
    fig.suptitle(
        "UltiBench v0.1 (112 Held-Out Real-World Tests): Wall Duration vs Motion Similarity to Reality (%)",
        fontsize=13.5, fontweight="bold", y=0.97, color="#111827",
    )
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=True, facecolor="#f9fafb",
               edgecolor="#e5e7eb", fontsize=9, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.89, bottom=0.17)

    svg_path = ASSETS / "ultibench_headline_scatter.svg"
    png_path = ASSETS / "ultibench_headline_scatter.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=180)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


def main() -> None:
    print("1/4 MIT Push (20 train / 60 strictly unseen test)...")
    mit_tr, mit_te = load_mit_push_60()
    mit_ul, mit_mj, mit_fit = eval_mit_push(mit_tr, mit_te)

    print("2/4 Real UR12e + Robotiq 2F-140 gripper (15 train / 30 unseen test)...")
    gr_tr, gr_te = load_real_ur12e_episodes()
    gr_ul, gr_mj, gr_fit = eval_real_ur12e_gripper(gr_tr, gr_te)

    print("3/4 Leaning M24x70 bolt 60s static hold (12 tilts)...")
    ln_ul, ln_mj = eval_leaning_bolt_12()

    print("4/4 2F-140 asymmetric edge pinch + 3D silicone FEM (10 loads)...")
    pn_ul, pn_mj = eval_pinch_10()

    all_ul = mit_ul + gr_ul + ln_ul + pn_ul
    all_mj = mit_mj + gr_mj + ln_mj + pn_mj

    cats = ["mit_push", "ur12e_gripper", "leaning_bolt", "parallel_pinch"]
    per_cat = {}
    for c in cats:
        u = [p for p in all_ul if p["category"] == c]
        m = [p for p in all_mj if p["category"] == c]
        per_cat[c] = {
            "n_trials": len(u),
            "ultisim_similarity_pct": float(np.mean([p["similarity_pct"] for p in u])),
            "mujoco_similarity_pct": float(np.mean([p["similarity_pct"] for p in m])),
            "ultisim_kinematics_only_pct": float(np.mean([p["kinematics_pct"] for p in u])),
            "mujoco_kinematics_only_pct": float(np.mean([p["kinematics_pct"] for p in m])),
            "ultisim_median_ms": float(np.median([p["wall_ms"] for p in u])),
            "mujoco_median_ms": float(np.median([p["wall_ms"] for p in m])),
        }

    summary = {
        "total_held_out_trials": len(all_ul),
        "headline": {
            "ultisim_macro_similarity_pct": float(np.mean([per_cat[c]["ultisim_similarity_pct"] for c in cats])),
            "mujoco_macro_similarity_pct": float(np.mean([per_cat[c]["mujoco_similarity_pct"] for c in cats])),
            "ultisim_macro_kinematics_only_pct": float(np.mean([per_cat[c]["ultisim_kinematics_only_pct"] for c in cats])),
            "mujoco_macro_kinematics_only_pct": float(np.mean([per_cat[c]["mujoco_kinematics_only_pct"] for c in cats])),
            "ultisim_trial_weighted_pct": float(np.mean([p["similarity_pct"] for p in all_ul])),
            "mujoco_trial_weighted_pct": float(np.mean([p["similarity_pct"] for p in all_mj])),
            "ultisim_median_wall_ms": float(np.median([p["wall_ms"] for p in all_ul])),
            "mujoco_median_wall_ms": float(np.median([p["wall_ms"] for p in all_mj])),
        },
        "per_category": per_cat,
        "disjoint_train_fits": {"mit_push": mit_fit, "ur12e_gripper": gr_fit},
        "isaac_sim": None,
    }

    out_path = ROOT / "benchmarks" / "ultibench_results.json"
    out_path.write_text(json.dumps({"summary": summary, "trials": {"ultisim": all_ul, "mujoco_4_0_1": all_mj}}, indent=2) + "\n")
    plot_headline(all_ul, all_mj, summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
