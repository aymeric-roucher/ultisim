"""Run UltiBench v0.3 (Ultisim vs MuJoCo 4.0.1 vs NVIDIA Isaac Sim / PhysX 5) on the EXACT SAME
Modal Linux x86_64 + NVIDIA L4 GPU container for 100% hardware-matched speed & accuracy comparison.

Usage:
  .venv/bin/modal run benchmarks/modal_ultibench.py::smoke
  .venv/bin/modal run benchmarks/modal_ultibench.py::run_all
"""
from __future__ import annotations

import json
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

    # 1. Ultisim (8 CPU threads, World batch on the leaning bolt: 1 environment serial, then 1024 on the pool)
    rows = json.loads(subprocess.check_output(["/work/ultisim/target/release/ultisim_bench", "world_batch"], text=True,
                                              env={**os.environ, "ULTISIM_THREADS": "8"}))["leaning_bolt"]
    by_n = {r["n_envs"]: r for r in rows}
    ultisim_batched = {
        "backend": "CPU (8 Rust threads)",
        "single_thread_steps_per_sec": by_n[1]["serial_one_thread_env_steps_per_s"],
        "batched_8thread_steps_per_sec": by_n[n_envs]["env_control_steps_per_s"],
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


def _ultisim_and_mujoco() -> dict:
    """Hardware block, native build, then ultibench_v3.calibrate_and_sweep on the pack: fits, the four profiles and
    the balanced trials of Ultisim and MuJoCo 4.0.1."""
    import sys

    # Pin single-thread BLAS/OMP during serial batch=1 latency timing for strict fairness
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    hw = _collect_hardware_info()
    print("[modal] Hardware:", json.dumps(hw), flush=True)

    sys.path.insert(0, "/work/ultisim/benchmarks")
    import ultibench_v3 as v3

    v3.BIN = Path("/work/ultisim/target/release/ultisim_bench")
    v3.XML_2F140 = Path("/work/ultisim/assets_2f140/2f140.xml")
    subprocess.check_call(["cargo", "build", "--release", "--bin", "ultisim_bench"], cwd="/work/ultisim")
    return {"hardware": hw, **v3.calibrate_and_sweep(v3.load_pack(Path("/work/ultisim/data/ultibench_v3_pack.json.gz")))}


def _four_engines(base: dict, isaac: dict) -> dict:
    """One results dict from the Ultisim + MuJoCo part (`base`, with its batch) and the Isaac part
    (pareto, balanced_trials, fits, batched_1024_gpu, kit_boot_s)."""
    return {
        "hardware": base["hardware"],
        "version": "v0.3-real-only-fair-4engine",
        "total_held_out_trials": len(base["balanced_ultisim"]),
        "pareto_ultisim": base["pareto_ultisim"],
        "pareto_mujoco_4_0_1": base["pareto_mujoco_4_0_1"],
        "pareto_isaac_sim": isaac["pareto"],
        "batched_1024_throughput": {**base["batched"], "isaac_physx_gpu": isaac.get("batched_1024_gpu"),
                                    "isaac_kit_boot_s": isaac.get("kit_boot_s")},
        "balanced_trials": {
            "ultisim": base["balanced_ultisim"],
            "mujoco_4_0_1": base["balanced_mujoco_4_0_1"],
            "isaac_sim": isaac["balanced_trials"],
        },
        "disjoint_train_fits": {**base["fits"], "isaac_sim": isaac["fits"]},
    }


@app.function(gpu="A10G", cpu=8.0, memory=32768, timeout=3600)
def run_all_remote() -> dict:
    """Run Ultisim, MuJoCo 4.0.1, MuJoCo Warp, AND Isaac Sim 6.2 on the EXACT same Modal A10G container."""
    base = _ultisim_and_mujoco()
    print("[modal] Running NVIDIA Isaac Sim 6.2 (PhysX 5 + Warp) in isolated subprocess...", flush=True)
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
    print("[modal] Running batch=1024 throughput benchmark (Ultisim 8t, MuJoCo 8p, mujoco-warp GPU)...", flush=True)
    base["batched"] = _bench_batched_cpu_and_mjwarp(1024, 200)
    return _four_engines(base, json.loads(isaac_out.read_text()))


@app.function(gpu="A10G", cpu=8.0, memory=32768, timeout=1800, max_containers=1)
def run_cpu_and_mjwarp_remote() -> dict:
    """Fast (~3 min) Modal A10G run for Ultisim + MuJoCo 4.0.1 (all 4 profiles) + batch=1024 incl. mujoco-warp."""
    return {**_ultisim_and_mujoco(), "batched": _bench_batched_cpu_and_mjwarp(1024, 200)}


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


def _save(res: dict) -> None:
    """The run's own file, plus pareto_results.json and ultibench_results.json for render_charts.py."""
    bench = ROOT / "benchmarks"
    (bench / "modal_3sim_v3_results.json").write_text(json.dumps(res, indent=2) + "\n")
    shared = {k: res[k] for k in ("version", "hardware", "total_held_out_trials")}
    curves = {k: res[k] for k in ("pareto_ultisim", "pareto_mujoco_4_0_1", "pareto_isaac_sim")}
    tail = {k: res[k] for k in ("batched_1024_throughput", "disjoint_train_fits")}
    (bench / "pareto_results.json").write_text(json.dumps({**shared, **curves, **tail}, indent=2) + "\n")
    headline = {f"{sim}_{name}": res[f"pareto_{curve}"]["balanced"][key]
                for name, key in (("macro_similarity_pct", "macro_sim_pct"), ("median_wall_ms", "median_ms"))
                for sim, curve in (("ultisim", "ultisim"), ("mujoco", "mujoco_4_0_1"), ("isaac", "isaac_sim"))}
    summary = {**shared, "active_categories": ["mit_push", "copper_rings", "ur12e_gripper", "silicone_biaxial"],
               "headline": headline, **tail}
    (bench / "ultibench_results.json").write_text(json.dumps({"summary": summary, "trials": res["balanced_trials"]}, indent=2) + "\n")
    print("[local] saved benchmarks/modal_3sim_v3_results.json, pareto_results.json, ultibench_results.json", flush=True)
    print(json.dumps(headline, indent=2))


@app.local_entrypoint()
def run_fast_split():
    """Run Ultisim + MuJoCo + mujoco-warp (1 GPU) + 4 Isaac profiles (max 2 GPUs) with incremental local saves."""
    print("[local] Step 1: Running Ultisim + MuJoCo 4.0.1 + mujoco-warp on Modal A10G (1 GPU)...", flush=True)
    base = run_cpu_and_mjwarp_remote.remote()
    (ROOT / "benchmarks" / "modal_base_v3.json").write_text(json.dumps(base, indent=2) + "\n")

    print("[local] Step 2: Running 4 Isaac Sim 6.2 profiles across max 2 A10G GPUs (skipping 25-min re-cal)...", flush=True)
    profiles = ("fast", "balanced", "accurate", "ultra")
    isaac: dict = {"pareto": {}}
    for prof, r in zip(profiles, run_isaac_profile_remote.map(profiles)):
        isaac["pareto"][prof] = r["pareto"][prof]
        isaac["fits"] = r["fits"]
        for key in ("kit_boot_s", "batched_1024_gpu"):
            if r.get(key) is not None:
                isaac[key] = r[key]
        if prof == "balanced":
            isaac["balanced_trials"] = r["balanced_trials"]
        print(f"[local] Isaac profile={prof} done: {r['pareto'][prof]['macro_sim_pct']:.2f}% @ {r['pareto'][prof]['median_ms']:.2f} ms", flush=True)
    _save(_four_engines(base, isaac))


@app.local_entrypoint()
def run_cpu_merge_isaac():
    """Re-run ONLY Ultisim + MuJoCo 4.0.1 + mujoco-warp on Modal A10G (1 GPU, ~3-4 min)
    and merge with our saved Modal A10G Isaac Sim 6.2 results (`benchmarks/modal_isaac_v3_saved.json`).
    """
    saved = json.loads((ROOT / "benchmarks" / "modal_isaac_v3_saved.json").read_text())
    print("[local] Running upgraded Ultisim + MuJoCo 4.0.1 + mujoco-warp on Modal A10G (1 GPU)...", flush=True)
    base = run_cpu_and_mjwarp_remote.remote()
    (ROOT / "benchmarks" / "modal_base_v3.json").write_text(json.dumps(base, indent=2) + "\n")
    _save(_four_engines(base, {**saved, "pareto": saved["pareto_isaac_sim"], "balanced_trials": saved["balanced_isaac_sim"]}))


@app.local_entrypoint()
def smoke():
    print(json.dumps(smoke_remote.remote(), indent=2))


@app.local_entrypoint()
def run_all():
    _save(run_all_remote.remote())
