"""Run UltiBench v0.3 (Ultisim vs MuJoCo 4.0.1 vs NVIDIA Isaac Sim / PhysX 5) on the EXACT SAME
Modal Linux x86_64 + NVIDIA L4 GPU container for 100% hardware-matched speed & accuracy comparison.

Usage:
  .venv/bin/modal run benchmarks/modal_ultibench.py::smoke
  .venv/bin/modal run benchmarks/modal_ultibench.py::run_all
"""
from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
XML_2F140_SRC = (
    ROOT.parent
    / "reality-check-contestant-pack"
    / "reality-check-practice"
    / "engine"
    / "rc_engine"
    / "assets"
    / "robotiq_2f140"
)

image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install(
        "curl",
        "build-essential",
        "pkg-config",
        "libglu1-mesa",
        "libgl1",
        "libegl1",
        "libx11-6",
        "libxext6",
        "libxt6",
        "libsm6",
        "libice6",
        "libvulkan1",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
        "pip install --upgrade pip",
        "pip install numpy mujoco==4.0.1",
        "pip install 'isaacsim==6.2.0.0' 'isaacsim-core==6.2.0.0' 'isaacsim-app==6.2.0.0' "
        "'isaacsim-extscache-physics==6.2.0.0' 'isaacsim-extscache-kit==6.2.0.0' "
        "'isaacsim-extscache-kit-sdk==6.2.0.0' --extra-index-url https://pypi.nvidia.com",
    )
    .run_commands(
        "pip install 'isaacsim[all]==6.2.0.0' --extra-index-url https://pypi.nvidia.com",
    )
    .run_commands(
        "pip uninstall -y mujoco mujoco-core mujoco-studio || true",
        "pip install --no-cache-dir mujoco==4.0.1",
    )
    .env(
        {
            "PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin",
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "ACCEPT_EULA": "Y",
            "PRIVACY_CONSENT": "Y",
        }
    )
    .add_local_dir(
        ROOT / "src",
        "/work/ultisim/src",
        copy=False,
    )
    .add_local_file(ROOT / "Cargo.toml", "/work/ultisim/Cargo.toml", copy=False)
    .add_local_dir(
        ROOT / "benchmarks",
        "/work/ultisim/benchmarks",
        ignore=["__pycache__", "*.json"],
        copy=False,
    )
    .add_local_file(
        ROOT / "data" / "ultibench_v3_pack.json.gz",
        "/work/ultisim/data/ultibench_v3_pack.json.gz",
        copy=False,
    )
    .add_local_dir(
        XML_2F140_SRC,
        "/work/ultisim/assets_2f140",
        copy=False,
    )
)

app = modal.App("ultisim-ultibench-v3", image=image)


@app.function(gpu="A10G", cpu=8.0, memory=32768, timeout=1800)
def smoke_remote() -> dict:
    import platform
    import mujoco

    print("[smoke] 1. Building ultisim_bench...", flush=True)
    t0 = time.perf_counter()
    subprocess.check_call(
        ["cargo", "build", "--release", "--bin", "ultisim_bench"],
        cwd="/work/ultisim",
    )
    build_s = time.perf_counter() - t0
    print(f"[smoke] ultisim_bench built in {build_s:.2f}s", flush=True)

    # 2. Check NVIDIA Newton / Warp + Isaac Sim headless physics-only (no RTX renderer)
    worker = r"""
import json, time
t0 = time.perf_counter()
print("[isaac-worker] importing SimulationApp...", flush=True)
from isaacsim import SimulationApp
sim_app = SimulationApp({
    "headless": True,
    "hide_ui": True,
    "extra_args": ["--/app/renderer/enabled=false"],
})
print(f"[isaac-worker] SimulationApp ready in {time.perf_counter()-t0:.2f}s", flush=True)
from isaacsim.core.api import World
from isaacsim.core.api.objects import DynamicCuboid
world = World(stage_units_in_meters=1.0, physics_dt=0.005)
world.scene.add_default_ground_plane()
cube = world.scene.add(DynamicCuboid(prim_path="/World/Cube", name="cube", position=[0, 0, 0.5], size=0.1, mass=0.5))
world.reset()
for _ in range(10):
    world.step(render=False)
z_after = float(cube.get_world_pose()[0][2])
print("ISAAC_JSON:" + json.dumps({"isaac_boot_s": round(time.perf_counter() - t0, 2), "cube_z": round(z_after, 4)}), flush=True)
sim_app.close()
"""
    print("[smoke] 2. Launching Isaac Sim headless worker...", flush=True)
    proc = subprocess.run(["python", "-u", "-c", worker], text=True, timeout=150)
    return {
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "mujoco_version": mujoco.__version__,
        "ultisim_build_s": round(build_s, 2),
        "isaac_rc": proc.returncode,
    }


def _collect_hardware_info() -> dict:
    import platform
    import mujoco

    cpu_model = "unknown"
    try:
        for ln in Path("/proc/cpuinfo").read_text().splitlines():
            if ln.lower().startswith("model name"):
                cpu_model = ln.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu_info = "NVIDIA A10G (Modal)"
    try:
        gpu_info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu_model": cpu_model,
        "cpu_quota_vcpus": 8,
        "host_logical_cpus": os.cpu_count(),
        "gpu": gpu_info,
        "mujoco_version": mujoco.__version__,
        "isaacsim_version": "6.2.0.0",
    }


def _mj_worker(args: tuple[int, int]) -> int:
    import mujoco

    n_local, steps = args
    xml = """
    <mujoco model="batch_mj">
      <option timestep="0.005" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1" friction="0.3 0.02 0.0001" condim="4" solref="0.002 1"/>
        <body pos="0 0 0.02">
          <freejoint/>
          <inertial pos="0 0 0" mass="0.837" diaginertia="0.000576 0.000576 0.001130"/>
          <geom type="box" size="0.045 0.045 0.0065" friction="0.3 0.02 0.0001" condim="4" solref="0.002 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(n_local):
        mujoco.mj_resetData(m, d)
        for _ in range(steps):
            mujoco.mj_step(m, d)
    return n_local * steps


def _bench_batched_cpu_and_mjwarp(n_envs: int = 1024, n_steps: int = 200) -> dict:
    """Measure batch=1024 throughput on the exact same Modal A10G + 8-vCPU container for:
    Ultisim (8 CPU threads), MuJoCo 4.0.1 (8 CPU processes), and mujoco-warp (A10G GPU).
    """
    from multiprocessing import get_context
    import mujoco

    # 1. Ultisim (8 CPU threads via summary benchmark, coupled ABD + FEM + IPC)
    u_sum = json.loads(
        subprocess.check_output(["/work/ultisim/target/release/ultisim_bench", "summary"], text=True)
    )
    ultisim_batched = {
        "backend": "CPU (8 Rust threads)",
        "single_thread_steps_per_sec": u_sum["coupled_single_core_steps_per_sec"],
        "batched_8thread_steps_per_sec": u_sum["coupled_multi_core_steps_per_sec"],
    }

    # 2. MuJoCo 4.0.1 (8 CPU processes, 1024 total envs split 128 envs/worker x 200 steps)
    t0 = time.perf_counter()
    with get_context("fork").Pool(8) as pool:
        tot_mj = sum(pool.map(_mj_worker, [(n_envs // 8, n_steps)] * 8))
    mj_wall = time.perf_counter() - t0
    mj_cpu_batched = {
        "backend": "CPU (8 worker processes, OMP=1)",
        "n_envs": n_envs,
        "n_steps": n_steps,
        "wall_s": round(mj_wall, 4),
        "env_steps_per_sec": round(tot_mj / max(mj_wall, 1e-9), 1),
    }

    # 3. MuJoCo Warp (A10G GPU, nworld=1024 parallel worlds x 200 steps)
    mjwarp_batched: dict = {"backend": "NVIDIA A10G GPU (mujoco_warp)"}
    try:
        import warp as wp
        import mujoco_warp as mjw

        wp.init()
        xml = """
        <mujoco model="batch_mjw">
          <option timestep="0.005" integrator="implicitfast" cone="elliptic" impratio="10"/>
          <worldbody>
            <geom type="plane" size="2 2 0.1" friction="0.3 0.02 0.0001" condim="4" solref="0.002 1"/>
            <body pos="0 0 0.02">
              <freejoint/>
              <inertial pos="0 0 0" mass="0.837" diaginertia="0.000576 0.000576 0.001130"/>
              <geom type="box" size="0.045 0.045 0.0065" friction="0.3 0.02 0.0001" condim="4" solref="0.002 1"/>
            </body>
          </worldbody>
        </mujoco>
        """
        m_mj = mujoco.MjModel.from_xml_string(xml)
        d_mj = mujoco.MjData(m_mj)
        m_w = mjw.put_model(m_mj)
        d_w = mjw.put_data(m_mj, d_mj, nworld=n_envs)
        for _ in range(5):
            mjw.step(m_w, d_w)
        wp.synchronize()
        t1 = time.perf_counter()
        for _ in range(n_steps):
            mjw.step(m_w, d_w)
        wp.synchronize()
        mw_wall = time.perf_counter() - t1
        mjwarp_batched.update(
            {
                "n_envs": n_envs,
                "n_steps": n_steps,
                "wall_s": round(mw_wall, 4),
                "env_steps_per_sec": round((n_envs * n_steps) / max(mw_wall, 1e-9), 1),
            }
        )
    except Exception as e:
        mjwarp_batched["error"] = f"{type(e).__name__}: {e}"

    return {
        "ultisim_cpu_8t": ultisim_batched,
        "mujoco_cpu_8p": mj_cpu_batched,
        "mujoco_warp_gpu": mjwarp_batched,
    }


@app.function(gpu="A10G", cpu=8.0, memory=32768, timeout=3600)
def run_all_remote() -> dict:
    """Run Ultisim, MuJoCo 4.0.1, MuJoCo Warp, AND Isaac Sim 6.2 on the EXACT same Modal A10G container."""
    import sys

    # Pin single-thread BLAS/OMP during serial batch=1 latency timing for strict fairness
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    hw = _collect_hardware_info()
    print("[modal] Hardware:", json.dumps(hw), flush=True)

    sys.path.insert(0, "/work/ultisim/benchmarks")
    import ultibench_v3 as v3

    # Point v3 helpers at container paths
    v3.BIN = Path("/work/ultisim/target/release/ultisim_bench")
    v3.XML_2F140 = Path("/work/ultisim/assets_2f140/2f140.xml")

    print("[modal] 1. Compiling ultisim_bench natively on x86_64...", flush=True)
    subprocess.check_call(["cargo", "build", "--release", "--bin", "ultisim_bench"], cwd="/work/ultisim")

    with gzip.open("/work/ultisim/data/ultibench_v3_pack.json.gz", "rt", encoding="utf-8") as f:
        pack = json.load(f)

    # Convert loaded lists back to numpy arrays where v3 helpers expect them
    import numpy as np

    def prep_mit(lst):
        return [
            {**t, "obj_init": np.asarray(t["obj_init"], dtype=np.float64),
             "obj_final": np.asarray(t["obj_final"], dtype=np.float64),
             "tip_xy": np.asarray(t["tip_xy"], dtype=np.float64)}
            for t in lst
        ]

    def prep_cr(lst):
        return [
            {**e, "x_real": np.asarray(e["x_real"], dtype=np.float64),
             "x_ref": np.asarray(e["x_ref"], dtype=np.float64),
             "fz_real": np.asarray(e["fz_real"], dtype=np.float64)}
            for e in lst
        ]

    def prep_gr(lst):
        return [
            {**e, "cmds": np.asarray(e["cmds"], dtype=np.float64),
             "meas": np.asarray(e["meas"], dtype=np.float64)}
            for e in lst
        ]

    def prep_el_one(s):
        return {
            **s,
            "dx_m": np.asarray(s["dx_m"], dtype=np.float64),
            "fx_n": np.asarray(s["fx_n"], dtype=np.float64),
            "dy_m": np.asarray(s["dy_m"], dtype=np.float64),
            "fy_n": np.asarray(s["fy_n"], dtype=np.float64),
        }

    mit_tr, mit_te = prep_mit(pack["mit_push"]["train"]), prep_mit(pack["mit_push"]["test"])
    cr_tr, cr_te = prep_cr(pack["copper_rings"]["train"]), prep_cr(pack["copper_rings"]["test"])
    gr_tr, gr_te = prep_gr(pack["ur12e_gripper"]["train"]), prep_gr(pack["ur12e_gripper"]["test"])
    el_tr = {m: prep_el_one(s) for m, s in pack["silicone_biaxial"]["train"].items()}
    el_te = [prep_el_one(s) for s in pack["silicone_biaxial"]["test"]]

    print("[modal] 2. Calibrating Ultisim and MuJoCo 4.0.1 on disjoint train splits...", flush=True)
    best_u, ul_mit = -1.0, (0.35, 0.25)
    for mt in (0.20, 0.30, 0.45):
        for mp in (0.08, 0.15, 0.25, 0.40):
            s = float(np.mean([p["similarity_pct"] for p in v3.run_ul_mit_push(mit_tr, mt, mp, "balanced")]))
            if s > best_u:
                best_u, ul_mit = s, (mt, mp)

    best_m, mj_mit = -1.0, (0.30, 0.020, 0.15)
    for mt in (0.20, 0.30, 0.45):
        for mtor in (0.005, 0.020, 0.035):
            for mp in (0.08, 0.15, 0.25):
                s = float(np.mean([p["similarity_pct"] for p in v3.run_mj_mit_push_fair(mit_tr, mt, mtor, mp, "balanced")]))
                if s > best_m:
                    best_m, mj_mit = s, (mt, mtor, mp)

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
        su = float(np.mean([x["similarity_pct"] for x in v3.run_ul_copper_rings(cr_tr, *p, "balanced")]))
        if su > best_u:
            best_u, ul_cr = su, p
        sm = float(np.mean([x["similarity_pct"] for x in v3.run_mj_copper_rings_fair(cr_tr, *p, "balanced")]))
        if sm > best_m:
            best_m, mj_cr = sm, p

    best_u, ul_gr = -1.0, (1.2, 1.2, 0.21, 0.0, 2)
    for vd in (0.7, 1.0, 1.4, 2.0):
        for ps in (0.19, 0.20, 0.21, 0.22, 0.24):
            for lag in (0, 1, 2):
                s = float(np.mean([p["similarity_pct"] for p in v3.run_ul_gripper_8dof(gr_tr, vd, vd, ps, 0.0, lag, "balanced")]))
                if s > best_u:
                    best_u, ul_gr = s, (vd, vd, ps, 0.0, lag)

    best_m, mj_gr = -1.0, (4.0, 0.21, 1)
    for damp in (2.0, 4.0, 8.0, 16.0):
        for st in (0.19, 0.20, 0.21, 0.22, 0.24):
            for lag in (0, 1, 2):
                s = float(np.mean([p["similarity_pct"] for p in v3.run_mj_gripper_fair(gr_tr, damp, st, lag, "balanced")]))
                if s > best_m:
                    best_m, mj_gr = s, (damp, st, lag)

    ul_el, mj_el = v3.fit_elastomer_youngs(el_tr)

    print("[modal] 3. Running Ultisim & MuJoCo 4.0.1 4-profile Pareto sweep on 362 real trials...", flush=True)
    ul_curve, mj_curve = {}, {}
    ul_bal, mj_bal = [], []
    for prof in v3.PROFILES:
        print(f"  -> profile={prof}", flush=True)
        up = (
            v3.run_ul_mit_push(mit_te, *ul_mit, prof)
            + v3.run_ul_copper_rings(cr_te, *ul_cr, prof)
            + v3.run_ul_gripper_8dof(gr_te, *ul_gr, prof)
            + v3.run_ul_biaxial(el_te, ul_el, prof)
        )
        mp = (
            v3.run_mj_mit_push_fair(mit_te, *mj_mit, prof)
            + v3.run_mj_copper_rings_fair(cr_te, *mj_cr, prof)
            + v3.run_mj_gripper_fair(gr_te, *mj_gr, prof)
            + v3.run_mj_biaxial(el_te, mj_el, prof)
        )
        ul_curve[prof] = v3.aggregate_real_4(up)
        mj_curve[prof] = v3.aggregate_real_4(mp)
        if prof == "balanced":
            ul_bal, mj_bal = up, mp

    print("[modal] 4. Running NVIDIA Isaac Sim 6.2 (PhysX 5 + Warp) in isolated subprocess...", flush=True)
    isaac_out = Path("/tmp/isaac_v3_out.json")
    subprocess.check_call(
        [
            "python",
            "-u",
            "/work/ultisim/benchmarks/isaac_worker.py",
            "/work/ultisim/data/ultibench_v3_pack.json.gz",
            str(isaac_out),
        ]
    )
    isaac_res = json.loads(isaac_out.read_text())

    print("[modal] 5. Running batch=1024 throughput benchmark (Ultisim 8t, MuJoCo 8p, mujoco-warp GPU)...", flush=True)
    batched = _bench_batched_cpu_and_mjwarp(1024, 200)
    batched["isaac_physx_gpu"] = isaac_res.get("batched_1024_gpu")
    batched["isaac_kit_boot_s"] = isaac_res.get("kit_boot_s")

    return {
        "hardware": hw,
        "version": "v0.3-real-only-fair-4engine",
        "total_held_out_trials": len(ul_bal),
        "pareto_ultisim": ul_curve,
        "pareto_mujoco_4_0_1": mj_curve,
        "pareto_isaac_sim": isaac_res["pareto"],
        "batched_1024_throughput": batched,
        "balanced_trials": {
            "ultisim": ul_bal,
            "mujoco_4_0_1": mj_bal,
            "isaac_sim": isaac_res["balanced_trials"],
        },
        "disjoint_train_fits": {
            "ultisim": {"mit_push": ul_mit, "copper_rings": ul_cr, "ur12e_gripper": ul_gr, "silicone_biaxial": ul_el},
            "mujoco_4_0_1": {"mit_push": mj_mit, "copper_rings": mj_cr, "ur12e_gripper": mj_gr, "silicone_biaxial": mj_el},
            "isaac_sim": isaac_res["fits"],
        },
    }


@app.function(gpu="A10G", cpu=8.0, memory=32768, timeout=1800, max_containers=1)
def run_cpu_and_mjwarp_remote() -> dict:
    """Fast (~3 min) Modal A10G run for Ultisim + MuJoCo 4.0.1 (all 4 profiles) + batch=1024 incl. mujoco-warp."""
    import sys

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    hw = _collect_hardware_info()
    print("[modal-cpu] Hardware:", json.dumps(hw), flush=True)

    sys.path.insert(0, "/work/ultisim/benchmarks")
    import ultibench_v3 as v3

    v3.BIN = Path("/work/ultisim/target/release/ultisim_bench")
    v3.XML_2F140 = Path("/work/ultisim/assets_2f140/2f140.xml")
    subprocess.check_call(["cargo", "build", "--release", "--bin", "ultisim_bench"], cwd="/work/ultisim")

    with gzip.open("/work/ultisim/data/ultibench_v3_pack.json.gz", "rt", encoding="utf-8") as f:
        pack = json.load(f)

    import numpy as np

    prep_mit = lambda lst: [{**t, "obj_init": np.asarray(t["obj_init"], dtype=np.float64), "obj_final": np.asarray(t["obj_final"], dtype=np.float64), "tip_xy": np.asarray(t["tip_xy"], dtype=np.float64)} for t in lst]
    prep_cr = lambda lst: [{**e, "x_real": np.asarray(e["x_real"], dtype=np.float64), "x_ref": np.asarray(e["x_ref"], dtype=np.float64), "fz_real": np.asarray(e["fz_real"], dtype=np.float64)} for e in lst]
    prep_gr = lambda lst: [{**e, "cmds": np.asarray(e["cmds"], dtype=np.float64), "meas": np.asarray(e["meas"], dtype=np.float64)} for e in lst]
    prep_el = lambda s: {**s, "dx_m": np.asarray(s["dx_m"], dtype=np.float64), "fx_n": np.asarray(s["fx_n"], dtype=np.float64), "dy_m": np.asarray(s["dy_m"], dtype=np.float64), "fy_n": np.asarray(s["fy_n"], dtype=np.float64)}

    mit_tr, mit_te = prep_mit(pack["mit_push"]["train"]), prep_mit(pack["mit_push"]["test"])
    cr_tr, cr_te = prep_cr(pack["copper_rings"]["train"]), prep_cr(pack["copper_rings"]["test"])
    gr_tr, gr_te = prep_gr(pack["ur12e_gripper"]["train"]), prep_gr(pack["ur12e_gripper"]["test"])
    el_tr = {m: prep_el(s) for m, s in pack["silicone_biaxial"]["train"].items()}
    el_te = [prep_el(s) for s in pack["silicone_biaxial"]["test"]]

    best_u, ul_mit = -1.0, (0.35, 0.25)
    for mt in (0.20, 0.30, 0.45):
        for mp in (0.08, 0.15, 0.25, 0.40):
            s = float(np.mean([p["similarity_pct"] for p in v3.run_ul_mit_push(mit_tr, mt, mp, "balanced")]))
            if s > best_u:
                best_u, ul_mit = s, (mt, mp)

    best_m, mj_mit = -1.0, (0.30, 0.020, 0.15)
    for mt in (0.20, 0.30, 0.45):
        for mtor in (0.005, 0.020, 0.035):
            for mp in (0.08, 0.15, 0.25):
                s = float(np.mean([p["similarity_pct"] for p in v3.run_mj_mit_push_fair(mit_tr, mt, mtor, mp, "balanced")]))
                if s > best_m:
                    best_m, mj_mit = s, (mt, mtor, mp)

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
        su = float(np.mean([x["similarity_pct"] for x in v3.run_ul_copper_rings(cr_tr, *p, "balanced")]))
        if su > best_u:
            best_u, ul_cr = su, p
        sm = float(np.mean([x["similarity_pct"] for x in v3.run_mj_copper_rings_fair(cr_tr, *p, "balanced")]))
        if sm > best_m:
            best_m, mj_cr = sm, p

    best_u, ul_gr = -1.0, (1.2, 1.2, 0.21, 0.0, 2)
    for vd in (0.7, 1.0, 1.4, 2.0):
        for ps in (0.19, 0.20, 0.21, 0.22, 0.24):
            for lag in (0, 1, 2):
                s = float(np.mean([p["similarity_pct"] for p in v3.run_ul_gripper_8dof(gr_tr, vd, vd, ps, 0.0, lag, "balanced")]))
                if s > best_u:
                    best_u, ul_gr = s, (vd, vd, ps, 0.0, lag)

    best_m, mj_gr = -1.0, (4.0, 0.21, 1)
    for damp in (2.0, 4.0, 8.0, 16.0):
        for st in (0.19, 0.20, 0.21, 0.22, 0.24):
            for lag in (0, 1, 2):
                s = float(np.mean([p["similarity_pct"] for p in v3.run_mj_gripper_fair(gr_tr, damp, st, lag, "balanced")]))
                if s > best_m:
                    best_m, mj_gr = s, (damp, st, lag)

    ul_el, mj_el = v3.fit_elastomer_youngs(el_tr)

    ul_curve, mj_curve = {}, {}
    ul_bal, mj_bal = [], []
    for prof in v3.PROFILES:
        up = (
            v3.run_ul_mit_push(mit_te, *ul_mit, prof)
            + v3.run_ul_copper_rings(cr_te, *ul_cr, prof)
            + v3.run_ul_gripper_8dof(gr_te, *ul_gr, prof)
            + v3.run_ul_biaxial(el_te, ul_el, prof)
        )
        mp = (
            v3.run_mj_mit_push_fair(mit_te, *mj_mit, prof)
            + v3.run_mj_copper_rings_fair(cr_te, *mj_cr, prof)
            + v3.run_mj_gripper_fair(gr_te, *mj_gr, prof)
            + v3.run_mj_biaxial(el_te, mj_el, prof)
        )
        ul_curve[prof] = v3.aggregate_real_4(up)
        mj_curve[prof] = v3.aggregate_real_4(mp)
        if prof == "balanced":
            ul_bal, mj_bal = up, mp

    batched = _bench_batched_cpu_and_mjwarp(1024, 200)
    return {
        "hardware": hw,
        "pareto_ultisim": ul_curve,
        "pareto_mujoco_4_0_1": mj_curve,
        "balanced_ultisim": ul_bal,
        "balanced_mujoco_4_0_1": mj_bal,
        "batched": batched,
        "fits": {
            "ultisim": {"mit_push": ul_mit, "copper_rings": ul_cr, "ur12e_gripper": ul_gr, "silicone_biaxial": ul_el},
            "mujoco_4_0_1": {"mit_push": mj_mit, "copper_rings": mj_cr, "ur12e_gripper": mj_gr, "silicone_biaxial": mj_el},
        },
    }


@app.function(gpu="A10G", cpu=8.0, memory=32768, timeout=2400, max_containers=2)
def run_isaac_profile_remote(prof: str) -> dict:
    """Run ONE Isaac Sim 6.2 profile (fast/balanced/accurate/ultra) in isolation (max 2 GPUs)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    out = Path(f"/tmp/isaac_{prof}.json")
    subprocess.check_call(
        [
            "python",
            "-u",
            "/work/ultisim/benchmarks/isaac_worker.py",
            "/work/ultisim/data/ultibench_v3_pack.json.gz",
            str(out),
            prof,
        ]
    )
    return json.loads(out.read_text())


@app.local_entrypoint()
def run_fast_split():
    """Run Ultisim + MuJoCo + mujoco-warp (1 GPU) + 4 Isaac profiles (max 2 GPUs) with incremental local saves."""
    print("[local] Step 1: Running Ultisim + MuJoCo 4.0.1 + mujoco-warp on Modal A10G (1 GPU)...", flush=True)
    base = run_cpu_and_mjwarp_remote.remote()
    base_path = ROOT / "benchmarks" / "modal_base_v3.json"
    base_path.write_text(json.dumps(base, indent=2) + "\n")
    print("[local] Saved base (Ultisim + MuJoCo + mujoco-warp) ->", base_path, flush=True)

    print("[local] Step 2: Running 4 Isaac Sim 6.2 profiles across max 2 A10G GPUs (skipping 25-min re-cal)...", flush=True)
    isaac_curve = {}
    isaac_bal = []
    isaac_fits = {}
    isaac_boot_s = None
    isaac_batched = None
    for prof, r in zip(("fast", "balanced", "accurate", "ultra"), run_isaac_profile_remote.map(("fast", "balanced", "accurate", "ultra"))):
        isaac_curve[prof] = r["pareto"][prof]
        isaac_fits = r["fits"]
        if r.get("kit_boot_s") is not None:
            isaac_boot_s = r["kit_boot_s"]
        if r.get("batched_1024_gpu") is not None:
            isaac_batched = r["batched_1024_gpu"]
        if prof == "balanced":
            isaac_bal = r["balanced_trials"]
        print(f"[local] Isaac profile={prof} done: {isaac_curve[prof]['macro_sim_pct']:.2f}% @ {isaac_curve[prof]['median_ms']:.2f} ms", flush=True)

    batched = dict(base["batched"])
    batched["isaac_physx_gpu"] = isaac_batched
    batched["isaac_kit_boot_s"] = isaac_boot_s
    res = {
        "hardware": base["hardware"],
        "version": "v0.3-real-only-fair-4engine",
        "total_held_out_trials": len(base["balanced_ultisim"]),
        "pareto_ultisim": base["pareto_ultisim"],
        "pareto_mujoco_4_0_1": base["pareto_mujoco_4_0_1"],
        "pareto_isaac_sim": isaac_curve,
        "batched_1024_throughput": batched,
        "balanced_trials": {
            "ultisim": base["balanced_ultisim"],
            "mujoco_4_0_1": base["balanced_mujoco_4_0_1"],
            "isaac_sim": isaac_bal,
        },
        "disjoint_train_fits": {**base["fits"], "isaac_sim": isaac_fits},
    }
    (ROOT / "benchmarks" / "modal_3sim_v3_results.json").write_text(json.dumps(res, indent=2) + "\n")
    (ROOT / "benchmarks" / "pareto_results.json").write_text(
        json.dumps(
            {
                "version": res["version"],
                "hardware": res["hardware"],
                "total_held_out_trials": res["total_held_out_trials"],
                "pareto_ultisim": res["pareto_ultisim"],
                "pareto_mujoco_4_0_1": res["pareto_mujoco_4_0_1"],
                "pareto_isaac_sim": res["pareto_isaac_sim"],
                "batched_1024_throughput": res["batched_1024_throughput"],
                "disjoint_train_fits": res["disjoint_train_fits"],
            },
            indent=2,
        )
        + "\n"
    )
    (ROOT / "benchmarks" / "ultibench_results.json").write_text(
        json.dumps(
            {
                "summary": {
                    "version": res["version"],
                    "hardware": res["hardware"],
                    "total_held_out_trials": res["total_held_out_trials"],
                    "active_categories": ["mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial"],
                    "headline": {
                        "ultisim_macro_similarity_pct": res["pareto_ultisim"]["balanced"]["macro_sim_pct"],
                        "mujoco_macro_similarity_pct": res["pareto_mujoco_4_0_1"]["balanced"]["macro_sim_pct"],
                        "isaac_macro_similarity_pct": res["pareto_isaac_sim"]["balanced"]["macro_sim_pct"],
                        "ultisim_median_wall_ms": res["pareto_ultisim"]["balanced"]["median_ms"],
                        "mujoco_median_wall_ms": res["pareto_mujoco_4_0_1"]["balanced"]["median_ms"],
                        "isaac_median_wall_ms": res["pareto_isaac_sim"]["balanced"]["median_ms"],
                    },
                    "batched_1024_throughput": res["batched_1024_throughput"],
                    "disjoint_train_fits": res["disjoint_train_fits"],
                },
                "trials": res["balanced_trials"],
            },
            indent=2,
        )
        + "\n"
    )
    print("[local] ALL 4 ENGINES SAVED -> benchmarks/modal_3sim_v3_results.json", flush=True)


@app.local_entrypoint()
def run_cpu_merge_isaac():
    """Re-run ONLY Ultisim + MuJoCo 4.0.1 + mujoco-warp on Modal A10G (1 GPU, ~3-4 min)
    and merge with our saved Modal A10G Isaac Sim 6.2 results (`benchmarks/modal_isaac_v3_saved.json`).
    """
    isaac_saved = json.loads((ROOT / "benchmarks" / "modal_isaac_v3_saved.json").read_text())
    print("[local] Running upgraded Ultisim + MuJoCo 4.0.1 + mujoco-warp on Modal A10G (1 GPU)...", flush=True)
    base = run_cpu_and_mjwarp_remote.remote()
    (ROOT / "benchmarks" / "modal_base_v3.json").write_text(json.dumps(base, indent=2) + "\n")

    batched = dict(base["batched"])
    batched["isaac_physx_gpu"] = isaac_saved.get("batched_1024_gpu")
    batched["isaac_kit_boot_s"] = isaac_saved.get("kit_boot_s")
    res = {
        "hardware": base["hardware"],
        "version": "v0.3-real-only-fair-4engine",
        "total_held_out_trials": len(base["balanced_ultisim"]),
        "pareto_ultisim": base["pareto_ultisim"],
        "pareto_mujoco_4_0_1": base["pareto_mujoco_4_0_1"],
        "pareto_isaac_sim": isaac_saved["pareto_isaac_sim"],
        "batched_1024_throughput": batched,
        "balanced_trials": {
            "ultisim": base["balanced_ultisim"],
            "mujoco_4_0_1": base["balanced_mujoco_4_0_1"],
            "isaac_sim": isaac_saved["balanced_isaac_sim"],
        },
        "disjoint_train_fits": {**base["fits"], "isaac_sim": isaac_saved["fits"]},
    }
    (ROOT / "benchmarks" / "modal_3sim_v3_results.json").write_text(json.dumps(res, indent=2) + "\n")
    (ROOT / "benchmarks" / "pareto_results.json").write_text(
        json.dumps(
            {
                "version": res["version"],
                "hardware": res["hardware"],
                "total_held_out_trials": res["total_held_out_trials"],
                "pareto_ultisim": res["pareto_ultisim"],
                "pareto_mujoco_4_0_1": res["pareto_mujoco_4_0_1"],
                "pareto_isaac_sim": res["pareto_isaac_sim"],
                "batched_1024_throughput": res["batched_1024_throughput"],
                "disjoint_train_fits": res["disjoint_train_fits"],
            },
            indent=2,
        )
        + "\n"
    )
    (ROOT / "benchmarks" / "ultibench_results.json").write_text(
        json.dumps(
            {
                "summary": {
                    "version": res["version"],
                    "hardware": res["hardware"],
                    "total_held_out_trials": res["total_held_out_trials"],
                    "active_categories": ["mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial"],
                    "headline": {
                        "ultisim_macro_similarity_pct": res["pareto_ultisim"]["balanced"]["macro_sim_pct"],
                        "mujoco_macro_similarity_pct": res["pareto_mujoco_4_0_1"]["balanced"]["macro_sim_pct"],
                        "isaac_macro_similarity_pct": res["pareto_isaac_sim"]["balanced"]["macro_sim_pct"],
                        "ultisim_median_wall_ms": res["pareto_ultisim"]["balanced"]["median_ms"],
                        "mujoco_median_wall_ms": res["pareto_mujoco_4_0_1"]["balanced"]["median_ms"],
                        "isaac_median_wall_ms": res["pareto_isaac_sim"]["balanced"]["median_ms"],
                    },
                    "batched_1024_throughput": res["batched_1024_throughput"],
                    "disjoint_train_fits": res["disjoint_train_fits"],
                },
                "trials": res["balanced_trials"],
            },
            indent=2,
        )
        + "\n"
    )
    print("[local] MERGED 4-ENGINE RESULTS -> benchmarks/modal_3sim_v3_results.json", flush=True)


@app.local_entrypoint()
def smoke():
    print(json.dumps(smoke_remote.remote(), indent=2))


@app.local_entrypoint()
def run_all():
    res = run_all_remote.remote()
    (ROOT / "benchmarks" / "modal_3sim_v3_results.json").write_text(json.dumps(res, indent=2) + "\n")
    # Also write canonical pareto_results.json & ultibench_results.json for render_charts.py
    pareto_out = {
        "version": res["version"],
        "hardware": res["hardware"],
        "total_held_out_trials": res["total_held_out_trials"],
        "pareto_ultisim": res["pareto_ultisim"],
        "pareto_mujoco_4_0_1": res["pareto_mujoco_4_0_1"],
        "pareto_isaac_sim": res["pareto_isaac_sim"],
        "disjoint_train_fits": res["disjoint_train_fits"],
    }
    (ROOT / "benchmarks" / "pareto_results.json").write_text(json.dumps(pareto_out, indent=2) + "\n")
    ub_out = {
        "summary": {
            "version": res["version"],
            "hardware": res["hardware"],
            "total_held_out_trials": res["total_held_out_trials"],
            "active_categories": ["mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial"],
            "headline": {
                "ultisim_macro_similarity_pct": res["pareto_ultisim"]["balanced"]["macro_sim_pct"],
                "mujoco_macro_similarity_pct": res["pareto_mujoco_4_0_1"]["balanced"]["macro_sim_pct"],
                "isaac_macro_similarity_pct": res["pareto_isaac_sim"]["balanced"]["macro_sim_pct"],
                "ultisim_median_wall_ms": res["pareto_ultisim"]["balanced"]["median_ms"],
                "mujoco_median_wall_ms": res["pareto_mujoco_4_0_1"]["balanced"]["median_ms"],
                "isaac_median_wall_ms": res["pareto_isaac_sim"]["balanced"]["median_ms"],
            },
            "disjoint_train_fits": res["disjoint_train_fits"],
        },
        "trials": res["balanced_trials"],
    }
    (ROOT / "benchmarks" / "ultibench_results.json").write_text(json.dumps(ub_out, indent=2) + "\n")
    print("Saved 3-simulator Modal results -> benchmarks/modal_3sim_v3_results.json, pareto_results.json, ultibench_results.json")
    print(json.dumps(ub_out["summary"]["headline"], indent=2))
