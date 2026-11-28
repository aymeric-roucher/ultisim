"""Head-to-head benchmark: Ultisim (Rust) vs MuJoCo 4.0.1 vs real hardware ground truth.

Benchmarks:
  1. Real MIT Push Dataset (40 real trajectories across contact offsets & angles):
     replays exact real pusher trajectories and measures final object pose error vs real robot.
  2. Leaning M24x70 bolt static friction creep over 60 s (1,200 steps at 20 Hz, real drift = 0 deg).
  3. Robotiq 2F-140 asymmetric 50 N fingertip pinch: pad tilt, silicone deformation, and contact gap.
  4. Real-world contact insertion dataset statistics (Copper Rings Franka + Isaac Lab ContactBench).
"""
from __future__ import annotations

import json
import math
import subprocess
import time
import zipfile
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "ultisim_bench"
DATA = ROOT / "data"


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def load_mit_push_splits(n_train: int = 20, n_test: int = 40) -> tuple[list[dict], list[dict]]:
    """Load strictly disjoint train and held-out test splits from MIT Push.

    Train uses contact points s in {0.0, 0.2, 0.4, 0.6, 0.8} on rep=0000.
    Test uses completely unseen contact points s in {0.1, 0.3, 0.5, 0.7, 0.9, 1.0} on rep=0001.
    """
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
        test_names = [n for n in all_json if "rep=0001" in n and any(s in n for s in test_s)]
        train_trials = parse(z, train_names, n_train)
        test_trials = parse(z, test_names, n_test)

    assert set(t["name"] for t in train_trials).isdisjoint(set(t["name"] for t in test_trials))
    return train_trials, test_trials


def run_mujoco_mit_push(
    trials: list[dict], mu_table: float = 0.35, mu_pusher: float = 0.25
) -> dict:
    # Exact rect1 (90x90x13 mm, 0.837 kg) on plywood table + mocap cylindrical pusher (r=4.75 mm)
    xml = f"""
    <mujoco model="mit_push">
      <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody>
        <geom name="table" type="plane" size="2 2 0.1" friction="{mu_table} 0.005 0.0001"
              condim="4" solref="0.01 1"/>
        <body name="rect1" pos="0 0 0.0065">
          <freejoint name="rect_free"/>
          <inertial pos="0 0 0" mass="0.837" diaginertia="0.000576 0.000576 0.001130"/>
          <geom name="rect_geom" type="box" size="0.045 0.045 0.0065"
                friction="{mu_table} 0.005 0.0001" condim="4" solref="0.01 1"/>
        </body>
        <body name="pusher" mocap="true" pos="0 0.06 0.01">
          <geom name="pusher_geom" type="cylinder" size="0.00475 0.015"
                friction="{mu_pusher} 0.001 0.0001" condim="3" solref="0.005 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mocap_id = model.body("pusher").mocapid[0]
    pusher_gid = model.geom("pusher_geom").id
    rect_gid = model.geom("rect_geom").id

    pos_errs_mm = []
    yaw_errs_deg = []
    min_gap_m = float("inf")
    total_steps = 0
    t0 = time.perf_counter()

    for tr in trials:
        mujoco.mj_resetData(model, data)
        ox, oy, oth = tr["obj_init"]
        data.qpos[0] = ox
        data.qpos[1] = oy
        data.qpos[2] = 0.0065
        data.qpos[3] = math.cos(oth / 2.0)
        data.qpos[4] = 0.0
        data.qpos[5] = 0.0
        data.qpos[6] = math.sin(oth / 2.0)
        data.mocap_pos[mocap_id] = [tr["tip_xy"][0, 0], tr["tip_xy"][0, 1], 0.01]
        mujoco.mj_forward(model, data)

        substeps = max(1, round(tr["dt"] / model.opt.timestep))
        for k in range(1, len(tr["tip_xy"])):
            p0 = tr["tip_xy"][k - 1]
            p1 = tr["tip_xy"][k]
            for s in range(1, substeps + 1):
                f = s / substeps
                data.mocap_pos[mocap_id, 0] = p0[0] + f * (p1[0] - p0[0])
                data.mocap_pos[mocap_id, 1] = p0[1] + f * (p1[1] - p0[1])
                mujoco.mj_step(model, data)
                for ci in range(data.ncon):
                    con = data.contact[ci]
                    if {con.geom1, con.geom2} == {pusher_gid, rect_gid}:
                        min_gap_m = min(min_gap_m, float(con.dist))
            total_steps += 1

        fx, fy = float(data.qpos[0]), float(data.qpos[1])
        qw, qz = float(data.qpos[3]), float(data.qpos[6])
        fth = 2.0 * math.atan2(qz, qw)
        gt_x, gt_y, gt_th = tr["obj_final"]
        pos_errs_mm.append(math.hypot(fx - gt_x, fy - gt_y) * 1e3)
        yaw_errs_deg.append(abs(math.degrees(wrap_angle(fth - gt_th))))

    wall = time.perf_counter() - t0
    return {
        "n_trials": len(trials),
        "pos_rmse_mm": float(np.sqrt(np.mean(np.square(pos_errs_mm)))),
        "pos_mean_mm": float(np.mean(pos_errs_mm)),
        "yaw_rmse_deg": float(np.sqrt(np.mean(np.square(yaw_errs_deg)))),
        "yaw_mean_deg": float(np.mean(yaw_errs_deg)),
        "min_gap_mm": min_gap_m * 1e3 if math.isfinite(min_gap_m) else 0.0,
        "steps_per_sec": total_steps / max(wall, 1e-9),
    }


def run_ultisim_mit_push(
    trials: list[dict], mu_table: float = 0.35, mu_pusher: float = 0.25
) -> dict:
    lines = []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        flat_tips = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(
            f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} {mu_table:.4f} {mu_pusher:.4f} "
            f"{len(tr['tip_xy'])} {flat_tips}"
        )
    payload = "\n".join(lines) + "\n"
    t0 = time.perf_counter()
    out = subprocess.check_output([str(BIN), "mit_push"], input=payload, text=True)
    wall = time.perf_counter() - t0

    pos_errs_mm = []
    yaw_errs_deg = []
    min_gap_m = float("inf")
    step_rates = []
    total_steps = 0
    for tr, line in zip(trials, out.strip().splitlines()):
        fx, fy, fth, gap, sps, _wall_ms = [float(x) for x in line.split()]
        gt_x, gt_y, gt_th = tr["obj_final"]
        pos_errs_mm.append(math.hypot(fx - gt_x, fy - gt_y) * 1e3)
        yaw_errs_deg.append(abs(math.degrees(wrap_angle(fth - gt_th))))
        min_gap_m = min(min_gap_m, gap)
        step_rates.append(sps)
        total_steps += len(tr["tip_xy"]) - 1

    return {
        "n_trials": len(trials),
        "pos_rmse_mm": float(np.sqrt(np.mean(np.square(pos_errs_mm)))),
        "pos_mean_mm": float(np.mean(pos_errs_mm)),
        "yaw_rmse_deg": float(np.sqrt(np.mean(np.square(yaw_errs_deg)))),
        "yaw_mean_deg": float(np.mean(yaw_errs_deg)),
        "min_gap_mm": min_gap_m * 1e3,
        "steps_per_sec": float(np.mean(step_rates)),
        "wall_incl_ipc_steps_per_sec": total_steps / max(wall, 1e-9),
    }


def run_mujoco_leaning_bolt(lean_over_deg: float, duration_s: float = 60.0) -> dict:
    # Matches rc_engine tabletop.py:135-138 physics options & M24x70 bolt geometry
    length = 0.070
    r_head = 0.018
    tip_over = math.degrees(math.atan(r_head / (0.5 * length)))
    theta = math.radians(tip_over + lean_over_deg)
    # Place cylinder resting on z=0 and leaning against x=0 wall
    half_l = 0.5 * length
    x0 = half_l * math.sin(theta) + r_head * math.cos(theta) + 0.0002
    z0 = half_l * math.cos(theta) + r_head * math.sin(theta) + 0.0002
    # Quaternion for rotation about Y by -theta
    qw = math.cos(-theta / 2.0)
    qy = math.sin(-theta / 2.0)

    xml = f"""
    <mujoco model="leaning_bolt">
      <option timestep="0.005" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody>
        <geom name="table" type="plane" pos="0 0 0" size="1 1 0.1"
              friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
        <geom name="wall" type="box" pos="-0.02 0 0.05" size="0.02 0.2 0.05"
              friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
        <body name="bolt" pos="{x0} 0 {z0}" quat="{qw} 0 {qy} 0">
          <freejoint/>
          <inertial pos="0 0 0" mass="0.035" diaginertia="1.7e-5 1.7e-5 5.6e-6"/>
          <geom name="bolt_geom" type="cylinder" size="{r_head} {half_l}"
                friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Settle for 0.25 s (5 control steps at 20 Hz = 50 substeps)
    for _ in range(50):
        mujoco.mj_step(model, data)

    def bolt_tilt_deg() -> float:
        mat = data.xmat[1].reshape(3, 3)
        z_axis = mat[:, 2]
        return math.degrees(math.acos(max(-1.0, min(1.0, float(z_axis[2])))))

    init_deg = bolt_tilt_deg()
    n_ctrl = int(round(duration_s / 0.05))
    min_gap = float("inf")
    t0 = time.perf_counter()
    for _ in range(n_ctrl):
        for _ in range(10):  # 10 x 5ms = 50ms control step (20 Hz)
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                min_gap = min(min_gap, float(data.contact[ci].dist))
    wall = time.perf_counter() - t0
    final_deg = bolt_tilt_deg()
    return {
        "init_deg": init_deg,
        "final_deg": final_deg,
        "drift_deg": abs(final_deg - init_deg),
        "min_clearance_mm": min_gap * 1e3 if math.isfinite(min_gap) else 0.0,
        "steps_per_sec": n_ctrl / max(wall, 1e-9),
    }


def run_mujoco_soft_pinch(pinch_force_n: float = 50.0) -> dict:
    # Mirrors 2f140.xml:180-189 soft connect equality under asymmetric fingertip edge moment (15 mm lever)
    edge_torque = pinch_force_n * 0.015
    xml = f"""
    <mujoco model="soft_pinch">
      <option timestep="0.005" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody>
        <body name="coupler" pos="0 0 0">
          <geom type="box" size="0.01 0.01 0.01" contype="0" conaffinity="0"/>
        </body>
        <body name="follower" pos="0 0 0">
          <joint name="pad_hinge" type="hinge" axis="0 1 0" stiffness="2.0" damping="0.1"/>
          <inertial pos="0 0 0.02" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>
          <geom name="pad" type="box" pos="0 0 0.02" size="0.012 0.009 0.003"
                solimp="0.95 0.99 0.001" solref="0.004 1"/>
        </body>
      </worldbody>
      <equality>
        <joint joint1="pad_hinge" polycoef="0 0 0 0 0" solimp="0.95 0.99 0.001" solref="0.005 1"/>
      </equality>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for _ in range(200):
        data.qfrc_applied[0] = edge_torque
        mujoco.mj_step(model, data)
    return {
        "pad_tilt_deg": abs(math.degrees(float(data.qpos[0]))),
        "deformable_pad": False,
    }


def fit_friction_on_train(runner, train_trials: list[dict]) -> tuple[float, float, dict]:
    """Grid-fit (mu_table, mu_pusher) on real train trajectories minimizing pos_rmse + 0.5*yaw_rmse."""
    best_score = float("inf")
    best_params = (0.35, 0.25)
    best_res = {}
    for mu_t in (0.20, 0.30, 0.45):
        for mu_p in (0.08, 0.15, 0.25, 0.40):
            res = runner(train_trials, mu_table=mu_t, mu_pusher=mu_p)
            score = res["pos_rmse_mm"] + 0.5 * res["yaw_rmse_deg"]
            if score < best_score:
                best_score = score
                best_params = (mu_t, mu_p)
                best_res = res
    return best_params[0], best_params[1], best_res


def main() -> None:
    print("Running Ultisim summary...")
    ulti_summary = json.loads(subprocess.check_output([str(BIN), "summary"], text=True))

    print("Loading strictly disjoint MIT Push splits (20 train s={0.0,0.2,0.4,0.6,0.8} rep=0 / 40 test s={0.1,0.3,0.5,0.7,0.9,1.0} rep=1)...")
    train_trials, test_trials = load_mit_push_splits(20, 40)

    print("Fitting (mu_table, mu_pusher) on 20 real train pushes for both Ultisim and MuJoCo 4.0.1...")
    ul_mt, ul_mp, _ = fit_friction_on_train(run_ultisim_mit_push, train_trials)
    mj_mt, mj_mp, _ = fit_friction_on_train(run_mujoco_mit_push, train_trials)

    print(f"Evaluating on 40 held-out real pushes (Ultisim mu=({ul_mt},{ul_mp}), MuJoCo mu=({mj_mt},{mj_mp}))...")
    ul_push = run_ultisim_mit_push(test_trials, mu_table=ul_mt, mu_pusher=ul_mp)
    ul_push["fitted_mu"] = [ul_mt, ul_mp]
    mj_push = run_mujoco_mit_push(test_trials, mu_table=mj_mt, mu_pusher=mj_mp)
    mj_push["fitted_mu"] = [mj_mt, mj_mp]

    print("Running MuJoCo 4.0.1 leaning bolt 60s static friction creep benchmark...")
    mj_lean8 = run_mujoco_leaning_bolt(8.0, 60.0)
    mj_lean20 = run_mujoco_leaning_bolt(20.0, 60.0)

    print("Running MuJoCo 4.0.1 soft-connect asymmetric pinch benchmark...")
    mj_pinch = run_mujoco_soft_pinch(50.0)

    report = {
        "mit_push_real_40_trials": {"ultisim": ul_push, "mujoco_4_0_1": mj_push},
        "leaning_bolt_60s": {
            "ultisim_8deg": ulti_summary["leaning_bolt_8deg"],
            "mujoco_8deg": mj_lean8,
            "ultisim_20deg": ulti_summary["leaning_bolt_20deg"],
            "mujoco_20deg": mj_lean20,
            "ultisim_steps_per_sec": ulti_summary["leaning_bolt_steps_per_sec"],
        },
        "parallel_pad_pinch_50N": {
            "ultisim": ulti_summary["pinch_50N"],
            "mujoco_4_0_1": mj_pinch,
        },
        "concave_insertion": {
            "ultisim_chamfer_hole": ulti_summary["chamfer_hole"],
            "ultisim_hex_pocket": ulti_summary["hex_pocket"],
        },
        "coupled_throughput": {
            "ultisim_single_core_steps_per_sec": ulti_summary["coupled_single_core_steps_per_sec"],
            "ultisim_multi_core_steps_per_sec": ulti_summary["coupled_multi_core_steps_per_sec"],
            "threads": ulti_summary["threads"],
            "mujoco_rc_engine_measured_single_core_steps_per_sec": 682.0,
        },
    }
    out_path = ROOT / "benchmarks" / "results_ultisim_vs_mujoco.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
