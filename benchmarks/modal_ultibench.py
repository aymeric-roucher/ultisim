"""UltiBench on one Modal container (NVIDIA A10G, 8 vCPU): ultisim variants, MuJoCo default and tuned, Isaac Sim 6.2
default and tuned, plus GPU batches (mujoco-warp, PhysX), all on the same hardware.

    env -u PYTHONPATH modal run benchmarks/modal_ultibench.py --ultisim vanilla            # full set
    env -u PYTHONPATH modal run benchmarks/modal_ultibench.py --ultisim vanilla --subset 2 # smoke
    options: --cases a,b  --isaac-cases a,b  --out PATH
             --no-isaac        accuracy-only on the SLIM image (Rust + MuJoCo + numpy, CPU only, no GPU batches)
             --no-isaac --gpu  full image on the A10G without Isaac (keeps the mujoco-warp GPU batch)

--ultisim takes the same LABEL[=JSON] specs as benchmarks/ultibench.py, comma-free JSON joined with ';' for
several variants. Build the pack first (benchmarks/ultibench.py --make-pack). The local ultisim sources are built
inside the container. Results: benchmarks/ultibench_results_modal.json and .md (hardware block included).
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
    for _ in range(5):
        mjw.step(m_w, d_w)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_steps):
        mjw.step(m_w, d_w)
    wp.synchronize()
    wall = time.perf_counter() - t0
    return {"backend": f"mujoco-warp {mjw.__version__ if hasattr(mjw, '__version__') else ''} on GPU".strip(),
            "scene": f"{n_envs} free boxes on a plane", "n_envs": n_envs, "n_steps": n_steps, "wall_s": wall,
            "env_steps_per_sec": n_envs * n_steps / wall}


def run_bench(bench_args: list[str], isaac: bool, isaac_args: list[str], gpu: bool) -> dict:
    t_all = time.perf_counter()
    print("[modal] building ultisim_bench", flush=True)
    t0 = time.perf_counter()
    subprocess.check_call(["cargo", "build", "--release", "--bin", "ultisim_bench"], cwd=W)
    build_s = time.perf_counter() - t0
    gpu_batch = mujoco_warp_batch() if gpu else None  # first, so an import problem fails before the long run
    out = Path("/tmp/ultibench.json")
    subprocess.check_call([sys.executable, "-u", f"{W}/benchmarks/ultibench.py", *bench_args, "--out", str(out),
                           "--jobs", "8"], cwd=W)
    report = json.loads(out.read_text())
    report["startup"]["ultisim_cargo_build_s"] = build_s
    if isaac:
        # Exclusive: nothing else runs while the Isaac worker fits, scores and times.
        iso = Path("/tmp/isaac.json")
        subprocess.check_call([sys.executable, "-u", f"{W}/benchmarks/isaac_worker.py",
                               f"{W}/benchmarks/ultibench_pack.json.gz", str(iso), *isaac_args], cwd=W)
        ir = json.loads(iso.read_text())
        report["startup"]["isaac_kit_boot_s"] = ir["kit_boot_s"]
        report["batched"]["isaac_physx_gpu"] = ir["batched_gpu"]
        for name, sims in ir["cases"].items():
            if name in report["cases"]:
                report["cases"][name]["sims"].update(sims)
    if gpu_batch is not None:
        report["batched"]["mujoco_warp_gpu"] = gpu_batch
    report["container_wall_s"] = time.perf_counter() - t_all
    return report



@app.function(image=full_image, gpu="A10G", cpu=8.0, memory=32768, timeout=6 * 3600)
def run_full(bench_args: list[str], isaac: bool, isaac_args: list[str]) -> dict:
    return run_bench(bench_args, isaac, isaac_args, gpu=True)


@app.function(image=slim_image, cpu=8.0, memory=16384, timeout=6 * 3600)
def run_slim(bench_args: list[str]) -> dict:
    return run_bench(bench_args, False, [], gpu=False)


@app.local_entrypoint()
def main(ultisim: str = "vanilla", subset: int = 0, cases: str = "", no_isaac: bool = False, gpu: bool = False,
         isaac_cases: str = "",
         out: str = str(ROOT / "benchmarks" / "ultibench_results_modal.json")) -> None:
    import ultibench as ub

    assert (ROOT / "benchmarks" / "ultibench_pack.json.gz").exists(), "build the pack first: ultibench.py --make-pack"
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
    if no_isaac and not gpu:
        report = run_slim.remote(bench_args)
        report["modal"] = {"image": "slim", "gpu": None, "cpu": 8.0, "memory_mib": 16384}
    else:
        report = run_full.remote(bench_args, not no_isaac, isaac_args)
        report["modal"] = {"image": "full", "gpu": "A10G", "cpu": 8.0, "memory_mib": 32768}
    report["modal"]["local_wall_s"] = time.time() - t0
    p = Path(out)
    p.write_text(json.dumps(report, indent=1) + "\n")
    p.with_suffix(".md").write_text(ub.markdown(report))
    print(ub.markdown(report))
    print(f"Saved {p} and {p.with_suffix('.md')}")
