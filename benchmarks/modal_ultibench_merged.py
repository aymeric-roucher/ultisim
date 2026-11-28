"""UltiBench on Modal: ultisim variants and MuJoCo default and tuned on a CPU-only container; Isaac Sim 6.2 default and
tuned plus the GPU batches (mujoco-warp, PhysX) on one A10G container with 8 cores (GPU_CPUS).

    env -u PYTHONPATH modal run benchmarks/modal_ultibench_merged.py --ultisim vanilla            # full set
    env -u PYTHONPATH modal run benchmarks/modal_ultibench_merged.py --ultisim vanilla --subset 2 # smoke
    options: --cases a,b  --isaac-cases a,b  --out PATH  --no-isaac  --no-gpu

Two containers, each with an explicit CPU reservation: ultisim and MuJoCo run CPU-only on the slim image
(Rust, MuJoCo 4.0.1, numpy, CPUS cores); Isaac (benchmarks/isaac_merged.py: a pool of Kit servers for the fits,
then one pinned server for the test replay) and the mujoco-warp batch run on ONE A10G (full image, GPU_CPUS
cores), alone on that container. --no-gpu skips the GPU container entirely (accuracy and CPU speed only). Each function runs at most one
container (max_containers=1), so a run never holds more than one A10G; the CPU part is saved locally as soon as it
returns (OUT stem + _cpu_part.json), before the GPU part ends (both from main's working-tree edit).

--ultisim takes the same LABEL[=JSON] specs as benchmarks/ultibench_merged.py, comma-free JSON joined with ';' for
several variants. Build the pack first (benchmarks/ultibench_merged.py --make-pack). The local ultisim sources are built
inside the container. Results: benchmarks/ultibench_merged_results_modal.json and .md (hardware block included).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
W = "/work/ultisim"


def gripper_assets() -> Path:
    if not modal.is_local():  # inside the container the image is already built; the path is not read
        return Path("/work/assets_2f140")
    for p in ROOT.parents:
        d = p / "reality-check-contestant-pack" / "reality-check-practice" / "engine" / "rc_engine" / "assets" / "robotiq_2f140"
        if d.is_dir():
            return d
    raise FileNotFoundError("reality-check-contestant-pack not found above the checkout")


def with_sources(img: modal.Image) -> modal.Image:
    return (img.env({"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin", "OMNI_KIT_ACCEPT_EULA": "YES",
                     "ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y", "ULTIBENCH_GRIPPER_XML": "/work/assets_2f140/2f140.xml"})
            .add_local_dir(ROOT / "src", f"{W}/src", copy=False)
            .add_local_dir(ROOT / "tests", f"{W}/tests", copy=False)
            .add_local_file(ROOT / "Cargo.toml", f"{W}/Cargo.toml", copy=False)
            .add_local_dir(ROOT / "benchmarks", f"{W}/benchmarks", ignore=["__pycache__", "ultibench_results*"], copy=False)
            .add_local_dir(gripper_assets(), "/work/assets_2f140", copy=False))


base = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("curl", "build-essential", "pkg-config", "libglu1-mesa", "libgl1", "libegl1", "libx11-6", "libxext6",
                 "libxt6", "libsm6", "libice6", "libvulkan1")
)
# Full image (Isaac Sim, mujoco-warp): only for runs with Isaac; its layers are several GB.
full_image = with_sources(
    base.run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
        "pip install --upgrade pip",
        "pip install numpy mujoco==4.0.1",
        "pip install 'isaacsim==6.2.0.0' 'isaacsim-core==6.2.0.0' 'isaacsim-app==6.2.0.0' "
        "'isaacsim-extscache-physics==6.2.0.0' 'isaacsim-extscache-kit==6.2.0.0' "
        "'isaacsim-extscache-kit-sdk==6.2.0.0' --extra-index-url https://pypi.nvidia.com",
    )
    .run_commands("pip install 'isaacsim[all]==6.2.0.0' --extra-index-url https://pypi.nvidia.com")
    .run_commands("pip uninstall -y mujoco mujoco-core mujoco-studio || true", "pip install --no-cache-dir mujoco==4.0.1")
    .run_commands("pip install --no-cache-dir mujoco-warp", "pip install --no-cache-dir mujoco==4.0.1")
)
# Slim image (Rust, MuJoCo 4.0.1, numpy): accuracy-only runs (--no-isaac), CPU only.
slim_image = with_sources(
    base.run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
                      "pip install numpy mujoco==4.0.1")
)

app = modal.App("ultisim-ultibench-merged")


def mujoco_warp_batch(n_envs: int = 1024, n_steps: int = 200) -> dict:
    """mujoco-warp on the A10G: n_envs free boxes on a plane (v0.3's GPU batch scene)."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp

    xml = """
    <mujoco><option timestep="0.005" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody><geom type="plane" size="2 2 0.1" friction="0.3 0.02 0.0001" condim="4" solref="0.002 1"/>
        <body pos="0 0 0.02"><freejoint/><inertial pos="0 0 0" mass="0.837" diaginertia="0.000576 0.000576 0.001130"/>
          <geom type="box" size="0.045 0.045 0.0065" friction="0.3 0.02 0.0001" condim="4" solref="0.002 1"/></body>
      </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    m_w = mjw.put_model(m)
    d_w = mjw.put_data(m, d, nworld=n_envs)
    mjw.step(m_w, d_w)  # compiles the kernels
    with wp.ScopedCapture() as capture:  # one CUDA graph per step: without it each step pays ~6 ms of launches
        mjw.step(m_w, d_w)
    for _ in range(5):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    wall = time.perf_counter() - t0
    return {"backend": f"mujoco-warp {mjw.__version__ if hasattr(mjw, '__version__') else ''} on GPU, CUDA graph".strip(),
            "scene": f"{n_envs} free boxes on a plane", "n_envs": n_envs, "n_steps": n_steps, "wall_s": wall,
            "env_steps_per_sec": n_envs * n_steps / wall}


CPUS = 32  # the CPU container's explicit reservation
GPU_CPUS = 8  # the A10G container's: the Isaac pool runs one Kit server per core


@app.function(image=slim_image, cpu=CPUS, memory=32768, timeout=6 * 3600, max_containers=1)
def run_cpu(bench_args: list[str]) -> dict:
    """ultisim and MuJoCo: accuracy, latency, matched speed, CPU batches. CPU-only container."""
    t0 = time.perf_counter()
    subprocess.check_call(["cargo", "build", "--release", "--bin", "ultisim_bench"], cwd=W)
    build_s = time.perf_counter() - t0
    out = Path("/tmp/ultibench.json")
    subprocess.check_call([sys.executable, "-u", f"{W}/benchmarks/ultibench_merged.py", *bench_args, "--out", str(out),
                           "--jobs", str(CPUS)], cwd=W)
    report = json.loads(out.read_text())
    report["startup"]["ultisim_cargo_build_s"] = build_s
    report["container_wall_s"] = time.perf_counter() - t0
    return report


@app.function(image=full_image, gpu="A10G", cpu=GPU_CPUS, memory=65536, timeout=6 * 3600, max_containers=1)
def run_gpu(isaac_args: list[str], isaac: bool) -> dict:
    """The single A10G container: the mujoco-warp batch, then the Isaac side (benchmarks/isaac_merged.py)."""
    sys.path.insert(0, f"{W}/benchmarks")
    import ultibench_merged as ub

    t0 = time.perf_counter()
    out: dict = {"hardware": {"label": f"Modal A10G, {GPU_CPUS} cores", "modal_cpu_reservation": GPU_CPUS, **ub.hardware()},
                 "mujoco_warp_gpu": mujoco_warp_batch()}
    if isaac:
        iso = Path("/tmp/isaac.json")
        subprocess.check_call([sys.executable, "-u", f"{W}/benchmarks/isaac_merged.py",
                               f"{W}/benchmarks/ultibench_pack.json.gz", str(iso), "--servers", str(GPU_CPUS),
                               *isaac_args], cwd=W)
        out["isaac"] = json.loads(iso.read_text())
    out["container_wall_s"] = time.perf_counter() - t0
    return out


def merge_gpu_part(report: dict, g: dict) -> None:
    report["modal"]["gpu_container"] = {"image": "full", "compute": "A10G", "cpu": GPU_CPUS, "hardware": g["hardware"]}
    report["batched"]["mujoco_warp_gpu"] = g["mujoco_warp_gpu"]
    if "isaac" in g:
        ir = g["isaac"]
        report["startup"]["isaac_kit_boot_s"] = ir["kit_boot_s"]
        report["batched"]["isaac_physx_gpu"] = ir["batched_gpu"]
        for name, sims in ir["cases"].items():
            if name in report["cases"]:
                report["cases"][name]["sims"].update(sims)


@app.local_entrypoint()
def main(ultisim: str = "vanilla", subset: int = 0, cases: str = "", no_isaac: bool = False, no_gpu: bool = False,
         gpu_only: bool = False, gpu_part: str = "", isaac_cases: str = "",
         out: str = str(ROOT / "benchmarks" / "ultibench_merged_results_modal.json")) -> None:
    """Default: CPU and GPU parts in one app. --gpu-only runs just the A10G part and saves OUT stem + _gpu_part.json;
    --no-gpu --gpu-part PATH runs the CPU part and merges a saved GPU part (two separate apps, same pack)."""
    import ultibench_merged as ub

    assert (ROOT / "benchmarks" / "ultibench_pack.json.gz").exists(), "build the pack first: ultibench_merged.py --make-pack"
    p = Path(out)
    bench_args = [a for spec in ultisim.split(";") for a in ("--ultisim", spec)]
    isaac_args = []
    if subset:
        bench_args += ["--subset", str(subset)]
        isaac_args += ["--subset", str(subset)]
    if cases:
        bench_args += ["--cases", cases]
    if isaac_cases:
        isaac_args += ["--cases", isaac_cases]
    t0 = time.time()
    if gpu_only:
        g = run_gpu.remote(isaac_args, not no_isaac)
        p.with_name(p.stem + "_gpu_part.json").write_text(json.dumps(g, indent=1) + "\n")
        print(f"Saved {p.with_name(p.stem + '_gpu_part.json')}")
        return
    gpu_call = None if no_gpu else run_gpu.spawn(isaac_args, not no_isaac)  # one A10G, alone on its container
    report = run_cpu.remote(bench_args)
    report["modal"] = {"cpu_container": {"image": "slim", "compute": "CPU-only", "cpu": CPUS}}
    p.with_name(p.stem + "_cpu_part.json").write_text(json.dumps(report, indent=1) + "\n")  # saved before the GPU part
    if gpu_call is not None:
        merge_gpu_part(report, gpu_call.get())
    if gpu_part:
        merge_gpu_part(report, json.loads(Path(gpu_part).read_text()))
    report["modal"]["local_wall_s"] = time.time() - t0
    p.write_text(json.dumps(report, indent=1) + "\n")
    p.with_suffix(".md").write_text(ub.markdown(report))
    print(ub.markdown(report))
    print(f"Saved {p} and {p.with_suffix('.md')}")
