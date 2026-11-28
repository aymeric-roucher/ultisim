"""Generate the 3 UltiBench v0.2 charts:
  1. assets/ultibench_pareto.png            -- Aggregate precision-vs-speed Pareto curves
                                               (fast -> balanced -> accurate -> ultra) for Ultisim vs MuJoCo vs Isaac Sim.
  2. assets/ultibench_vs_mujoco_scatter.png -- Paired per-trial scatter (379 held-out tests):
                                               X = Speed Ratio (MuJoCo / Ultisim),
                                               Y = Percentage of Error Reduced Away (%).
  3. assets/ultibench_vs_isaac_scatter.png  -- Companion paired scatter template for Ultisim vs Isaac Sim (PhysX 5),
                                               populated automatically once compare_vs_isaac.py runs on a Linux NVIDIA GPU.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import mujoco
import numpy as np

import render_charts

from ultibench import (
    ASSETS,
    BIN,
    ROOT,
    XML_2F140,
    get_converged_fem_reference_mm,
    insertion_similarity_pct,
    load_copper_rings_splits,
    load_mit_push_unsubsampled,
    load_real_ur12e_all,
    se2_similarity_pct,
)

PROFILES = ("fast", "balanced", "accurate", "ultra")

# Native MuJoCo 4.0.1 precision-vs-speed knobs (fair sweep from coarse/fast to tight/noslip/fine-substep)
MJ_SETTINGS = {
    "fast": {"dt_scale": 2.0, "iters": 15, "noslip": 0, "impratio": 5},
    "balanced": {"dt_scale": 1.0, "iters": 50, "noslip": 0, "impratio": 10},
    "accurate": {"dt_scale": 0.5, "iters": 100, "noslip": 5, "impratio": 20},
    "ultra": {"dt_scale": 0.25, "iters": 200, "noslip": 20, "impratio": 50},
}


def run_ultisim_profile(
    prof: str,
    mit_te: list[dict],
    cr_te: list[dict],
    gr_te: list[dict],
    fits: dict,
) -> list[dict]:
    all_pts: list[dict] = []

    # 1. MIT Push (191 unseen)
    mu_t, mu_p = fits["mit_push"]["ultisim_mu"]
    lines = [
        f"{tr['obj_init'][0]:.8f} {tr['obj_init'][1]:.8f} {tr['obj_init'][2]:.8f} {tr['dt']:.8f} "
        f"{mu_t:.4f} {mu_p:.4f} {len(tr['tip_xy'])} "
        + " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        for tr in mit_te
    ]
    out = subprocess.check_output(
        [str(BIN), "mit_push", "--profile", prof], input="\n".join(lines) + "\n", text=True
    )
    for tr, ln in zip(mit_te, out.strip().splitlines()):
        fx, fy, fth, _gap, _sps, wall_ms = [float(x) for x in ln.split()]
        sim, _, _ = se2_similarity_pct(tr["obj_init"], tr["obj_final"], (fx, fy), fth)
        all_pts.append({"category": "mit_push", "id": tr["name"], "wall_ms": wall_ms, "similarity_pct": sim})

    # 2. Copper Rings (120 hard misaligned on unseen slots 2,3,4)
    kp_xy, kp_z, kd, hr, tz, mu = fits["copper_rings"]["ultisim_params"]
    ch_r = hr + 0.0012
    lines = [
        f"{ep['x_real'][0][0]:.6f} {ep['x_real'][0][1]:.6f} {ep['x_real'][0][2]:.6f} {ep['dt']:.4f} "
        f"{kp_xy:.1f} {kp_z:.1f} {kd:.1f} {hr:.5f} {ch_r:.5f} {tz:.5f} {mu:.3f} {len(ep['x_ref'])} "
        + " ".join(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in ep["x_ref"])
        for ep in cr_te
    ]
    out = subprocess.check_output(
        [str(BIN), "insertion_replay", "--profile", prof], input="\n".join(lines) + "\n", text=True
    )
    for ep, ln in zip(cr_te, out.strip().splitlines()):
        toks = [float(v) for v in ln.split()]
        wall_ms = toks[0]
        arr = np.array(toks[2:], dtype=np.float64).reshape(-1, 4)
        sim, _, _ = insertion_similarity_pct(arr[:, :3], ep["x_real"], arr[:, 3], ep["fz_real"])
        all_pts.append({"category": "copper_rings", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim})

    # 3. UR12e Gripper (46 unseen real episodes)
    vc, vo, ps, pc, lag = fits["ur12e_gripper"]["ultisim_params"]
    lines = [
        f"{ep['meas'][0]:.6f} {ep['dt']:.6f} {vc:.4f} {vo:.4f} {ps:.4f} {pc:.4f} {int(lag)} {len(ep['cmds'])} "
        + " ".join(f"{c:.6f}" for c in ep["cmds"])
        for ep in gr_te
    ]
    out = subprocess.check_output(
        [str(BIN), "gripper_replay", "--profile", prof], input="\n".join(lines) + "\n", text=True
    )
    for ep, ln in zip(gr_te, out.strip().splitlines()):
        parts = ln.split()
        wall_ms = float(parts[0])
        pred = np.array([float(x) for x in parts[1:]], dtype=np.float64)
        rmse = float(np.sqrt(np.mean((pred - ep["meas"]) ** 2)))
        ref_m = float(np.sqrt(np.mean((ep["meas"] - ep["meas"][0]) ** 2)))
        sim = 100.0 * max(0.0, 1.0 - rmse / max(ref_m, 0.15))
        all_pts.append({"category": "ur12e_gripper", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim})

    # 4. Leaning Bolt 60s (12 tilts)
    out = subprocess.check_output([str(BIN), "leaning_sweep", "--profile", prof], text=True)
    for ln in out.strip().splitlines():
        lean, wall_ms, drift, _ = [float(x) for x in ln.split()]
        sim = 100.0 * max(0.0, 1.0 - abs(drift) / 10.0)
        all_pts.append({"category": "leaning_bolt", "id": f"lean_+{lean:.1f}deg", "wall_ms": wall_ms, "similarity_pct": sim})

    # 5. [analytic] 2F-140 Edge Pinch + 3D Silicone FEM (10 loads, vs converged 360-tet continuum reference)
    ref_map = get_converged_fem_reference_mm()
    out = subprocess.check_output([str(BIN), "pinch_sweep", "--profile", prof], text=True)
    for ln in out.strip().splitlines():
        force, wall_ms, tilt, comp_mm, _ = [float(x) for x in ln.split()]
        c_ref = ref_map[int(round(force))]
        kin = 100.0 * max(0.0, 1.0 - abs(tilt) / 2.0)
        defo = 100.0 * max(0.0, 1.0 - abs(comp_mm - c_ref) / max(c_ref, 0.05))
        all_pts.append({"category": "parallel_pinch", "kind": "analytic_physics",
                        "id": f"pinch_{int(force)}N", "wall_ms": wall_ms,
                        "similarity_pct": 0.5 * kin + 0.5 * defo})

    return all_pts


def run_mujoco_profile(
    prof: str,
    mit_te: list[dict],
    cr_te: list[dict],
    gr_te: list[dict],
    fits: dict,
) -> list[dict]:
    cfg = MJ_SETTINGS[prof]
    dt_s = cfg["dt_scale"]
    iters = cfg["iters"]
    noslip = cfg["noslip"]
    impratio = cfg["impratio"]
    all_pts: list[dict] = []

    # 1. MIT Push (191 unseen)
    mu_t, mu_p = fits["mit_push"]["mujoco_mu"]
    ts_push = 0.002 * dt_s
    xml_push = f"""
    <mujoco model="mit_push_{prof}">
      <option timestep="{ts_push}" integrator="implicitfast" cone="elliptic"
              impratio="{impratio}" iterations="{iters}" noslip_iterations="{noslip}"/>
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
    m = mujoco.MjModel.from_xml_string(xml_push)
    d = mujoco.MjData(m)
    mid = m.body("pusher").mocapid[0]
    for tr in mit_te:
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
        all_pts.append({"category": "mit_push", "id": tr["name"], "wall_ms": wall_ms, "similarity_pct": sim})

    # 2. Copper Rings (120 hard misaligned)
    kp_xy, kp_z, kd, hr, tz, mu = fits["copper_rings"]["mujoco_params"]
    ts_cr = 0.004 * dt_s
    n_sides = 12
    wt = 0.015
    wh = tz * 0.5
    ww = hr * math.tan(math.pi / n_sides) * 1.15
    walls_xml = "".join(
        f'<geom type="box" pos="{(hr+0.002+wt)*math.cos(k*2*math.pi/n_sides):.6f} '
        f'{(hr+0.002+wt)*math.sin(k*2*math.pi/n_sides):.6f} {wh:.6f}" '
        f'quat="{math.cos(k*math.pi/n_sides):.6f} 0 0 {math.sin(k*math.pi/n_sides):.6f}" '
        f'size="{wt:.5f} {ww:.5f} {wh:.6f}" friction="{mu} 0.005 0.0001" solref="0.01 1"/>'
        for k in range(n_sides)
    )
    xml_cr = f"""
    <mujoco model="cr_{prof}">
      <option timestep="{ts_cr}" integrator="implicitfast" cone="elliptic"
              impratio="{impratio}" iterations="{iters}" noslip_iterations="{noslip}" gravity="0 0 0"/>
      <worldbody>
        <geom name="floor" type="plane" pos="0 0 0" size="0.5 0.5 0.01" friction="{mu} 0.005 0.0001" solref="0.01 1"/>
        {walls_xml}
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
    m = mujoco.MjModel.from_xml_string(xml_cr)
    d = mujoco.MjData(m)
    kp = np.array([kp_xy, kp_xy, kp_z], dtype=np.float64)
    for ep in cr_te:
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
        all_pts.append({"category": "copper_rings", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim})

    # 3. UR12e Gripper (46 unseen real episodes)
    stop_open = fits["ur12e_gripper"]["mujoco_stop"]
    m = mujoco.MjModel.from_xml_path(str(XML_2F140))
    m.opt.timestep = 0.002 * dt_s
    m.opt.iterations = iters
    m.opt.noslip_iterations = noslip
    m.opt.impratio = impratio
    d = mujoco.MjData(m)
    for ep in gr_te:
        t0 = time.perf_counter()
        mujoco.mj_resetData(m, d)
        il = 0.8 * (1.0 - float(ep["meas"][0]))
        d.qpos[0], d.qpos[4] = il, il
        mujoco.mj_forward(m, d)
        sub = max(1, round(ep["dt"] / m.opt.timestep))
        pred = np.empty(len(ep["cmds"]), dtype=np.float64)
        for k, cmd in enumerate(ep["cmds"]):
            d.ctrl[0] = 255.0 * max(0.0, min(1.0, 1.0 - float(cmd)))
            for _ in range(sub):
                mujoco.mj_step(m, d)
            pred[k] = max(stop_open, min(1.0, 1.0 - float(d.ten_length[0]) / 0.8))
        wall_ms = (time.perf_counter() - t0) * 1e3
        rmse = float(np.sqrt(np.mean((pred - ep["meas"]) ** 2)))
        ref_m = float(np.sqrt(np.mean((ep["meas"] - ep["meas"][0]) ** 2)))
        sim = 100.0 * max(0.0, 1.0 - rmse / max(ref_m, 0.15))
        all_pts.append({"category": "ur12e_gripper", "id": ep["name"], "wall_ms": wall_ms, "similarity_pct": sim})

    # 4. Leaning Bolt 60s (12 tilts)
    tilts = [2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0]
    ts_lean = 0.005 * dt_s
    sub_lean = max(1, round(0.05 / ts_lean))
    length, r_head = 0.070, 0.018
    tip_over = math.degrees(math.atan(r_head / (0.5 * length)))
    half_l = 0.5 * length
    for lean in tilts:
        theta = math.radians(tip_over + lean)
        x0 = half_l * math.sin(theta) + r_head * math.cos(theta) + 0.0002
        z0 = half_l * math.cos(theta) + r_head * math.sin(theta) + 0.0002
        qw, qy = math.cos(-theta / 2.0), math.sin(-theta / 2.0)
        xml_ln = f"""
        <mujoco model="lean_{prof}">
          <option timestep="{ts_lean}" integrator="implicitfast" cone="elliptic"
                  impratio="{impratio}" iterations="{iters}" noslip_iterations="{noslip}"/>
          <worldbody>
            <geom name="table" type="plane" pos="0 0 0" size="1 1 0.1" friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
            <geom name="wall" type="box" pos="-0.02 0 0.05" size="0.02 0.2 0.05" friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
            <body name="bolt" pos="{x0} 0 {z0}" quat="{qw} 0 {qy} 0">
              <freejoint/>
              <inertial pos="0 0 0" mass="0.035" diaginertia="1.7e-5 1.7e-5 5.6e-6"/>
              <geom name="bolt_geom" type="cylinder" size="{r_head} {half_l}" friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml_ln)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        for _ in range(5 * sub_lean):
            mujoco.mj_step(m, d)
        init_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(d.xmat[1].reshape(3, 3)[2, 2])))))
        t0 = time.perf_counter()
        for _ in range(1200 * sub_lean):
            mujoco.mj_step(m, d)
        wall_ms = (time.perf_counter() - t0) * 1e3
        fin_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(d.xmat[1].reshape(3, 3)[2, 2])))))
        drift = abs(fin_deg - init_deg)
        sim = 100.0 * max(0.0, 1.0 - drift / 10.0)
        all_pts.append({"category": "leaning_bolt", "id": f"lean_+{lean:.1f}deg", "wall_ms": wall_ms, "similarity_pct": sim})

    # 5. 2F-140 Pinch (10 loads)
    ts_p = 0.005 * dt_s
    n_p = max(1, round(1.0 / ts_p))
    for force in [5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0]:
        xml_p = f"""
        <mujoco model="pinch_{prof}">
          <option timestep="{ts_p}" integrator="implicitfast" cone="elliptic"
                  impratio="{impratio}" iterations="{iters}" noslip_iterations="{noslip}"/>
          <worldbody>
            <body name="follower" pos="0 0 0">
              <joint name="pad_hinge" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.1"/>
              <inertial pos="0 0 0.02" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
              <geom name="pad" type="box" pos="0 0 0.02" size="0.012 0.009 0.003" solimp="0.95 0.99 0.001" solref="0.004 1"/>
            </body>
          </worldbody>
          <equality>
            <joint joint1="pad_hinge" polycoef="0 0 0 0 0" solimp="0.95 0.99 0.001" solref="0.005 1"/>
          </equality>
        </mujoco>
        """
        m = mujoco.MjModel.from_xml_string(xml_p)
        d = mujoco.MjData(m)
        t0 = time.perf_counter()
        for _ in range(n_p):
            d.qfrc_applied[0] = force * 0.015
            mujoco.mj_step(m, d)
        wall_ms = (time.perf_counter() - t0) * 1e3
        tilt = abs(math.degrees(float(d.qpos[0])))
        kin = 100.0 * max(0.0, 1.0 - tilt / 2.0)
        all_pts.append({"category": "parallel_pinch", "id": f"pinch_{int(force)}N", "wall_ms": wall_ms, "similarity_pct": 0.5 * kin})

    return all_pts


def aggregate_profile(pts: list[dict]) -> dict:
    real_cats = ["mit_push", "copper_rings", "ur12e_gripper"]
    analytic_cats = ["leaning_bolt", "parallel_pinch"]
    all_cats = real_cats + analytic_cats
    per_cat = {}
    for c in all_cats:
        sub = [p for p in pts if p["category"] == c]
        per_cat[c] = {
            "n": len(sub),
            "kind": "real_recording" if c in real_cats else "analytic_physics",
            "sim_pct": float(np.mean([p["similarity_pct"] for p in sub])),
            "median_ms": float(np.median([p["wall_ms"] for p in sub])),
        }
    real_pts = [p for p in pts if p["category"] in real_cats]
    return {
        "macro_sim_pct": float(np.mean([per_cat[c]["sim_pct"] for c in all_cats])),
        "real_only_macro_sim_pct": float(np.mean([per_cat[c]["sim_pct"] for c in real_cats])),
        "analytic_only_macro_sim_pct": float(np.mean([per_cat[c]["sim_pct"] for c in analytic_cats])),
        "median_ms": float(np.median([p["wall_ms"] for p in pts])),
        "real_only_median_ms": float(np.median([p["wall_ms"] for p in real_pts])),
        "mean_ms": float(np.mean([p["wall_ms"] for p in pts])),
        "per_cat": per_cat,
    }


def make_chart_1_pareto(ul_curve: dict, mj_curve: dict) -> None:
    """Themed chart (benchmarks/chart_theme.py through render_charts)."""
    render_charts.render_chart_1_pareto({"pareto_ultisim": ul_curve, "pareto_mujoco_4_0_1": mj_curve,
                                         "total_held_out_trials": ul_curve["balanced"].get("n", 379)})


def make_chart_2_paired(ul_pts: list[dict], mj_pts: list[dict], opponent: str, out_stem: str) -> dict:
    """Themed paired chart: X = Ultisim time / opponent time (log), better at the top left."""
    render_charts.render_chart_2_paired(ul_pts, mj_pts, opponent, out_stem)
    if not mj_pts:
        return {}
    ratio = [max(u["wall_ms"], 1e-4) / max(m["wall_ms"], 1e-4) for u, m in zip(ul_pts, mj_pts)]
    gain = [m["similarity_pct"] <= u["similarity_pct"] for u, m in zip(ul_pts, mj_pts)]
    return {"n": len(ratio), "median_duration_ratio": float(np.median(ratio)),
            "faster_pct": 100.0 * sum(r < 1.0 for r in ratio) / len(ratio), "as_accurate_pct": 100.0 * sum(gain) / len(gain)}


def main() -> None:
    prev = json.loads((ROOT / "benchmarks" / "ultibench_results.json").read_text())
    fits = prev["summary"]["disjoint_train_fits"]

    print("Loading strictly held-out test sets (379 trials)...")
    _, mit_te = load_mit_push_unsubsampled()
    _, cr_te = load_copper_rings_splits()
    _, gr_te = load_real_ur12e_all()

    ul_curve, mj_curve = {}, {}
    ul_bal_pts, mj_bal_pts = [], []
    for prof in PROFILES:
        print(f"Running Ultisim profile={prof}...")
        up = run_ultisim_profile(prof, mit_te, cr_te, gr_te, fits)
        ul_curve[prof] = aggregate_profile(up)
        if prof == "balanced":
            ul_bal_pts = up

        print(f"Running MuJoCo 4.0.1 profile={prof}...")
        mp = run_mujoco_profile(prof, mit_te, cr_te, gr_te, fits)
        mj_curve[prof] = aggregate_profile(mp)
        if prof == "balanced":
            mj_bal_pts = mp

    make_chart_1_pareto(ul_curve, mj_curve)
    paired_stats = make_chart_2_paired(ul_bal_pts, mj_bal_pts, "MuJoCo 4.0.1", "ultibench_vs_mujoco_scatter")
    make_chart_2_paired(ul_bal_pts, [], "Isaac Sim (PhysX 5)", "ultibench_vs_isaac_scatter")

    out = {
        "pareto_ultisim": ul_curve,
        "pareto_mujoco_4_0_1": mj_curve,
        "pareto_isaac_sim": None,
        "paired_vs_mujoco": paired_stats,
    }
    (ROOT / "benchmarks" / "pareto_results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
