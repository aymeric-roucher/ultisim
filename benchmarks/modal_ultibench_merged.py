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
slim_base = base.run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
                              "pip install numpy mujoco==4.0.1")
slim_image = with_sources(slim_base)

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


# ----------------------------------------------------------------------------------------------------------
# Ablation (benchmarks/ablation.py): one unit per container, same CPU reservation as the benchmark
#     tmp/strip_rc_data.py data/reality_check_real tmp/modal_data/reality_check_real   # image-free copy (13 MB)
#     modal run benchmarks/modal_ultibench_merged.py::ablation --what parity   # one unit, compare with a local run
#     ... --what fits    fit units -> tmp/ablation/fits.json
#     ... --what units   every variant unit (or --names a,b), fanned out, frozen fits
#     ... --what speed   ONE container, every variant in sequence
#     ... --what render  ultisim-render against MuJoCo's Renderer on one A10G (needs tmp/render_scene)
# ----------------------------------------------------------------------------------------------------------
ABLATION_OUT = ROOT / "tmp" / "ablation"
RC_DATA = ROOT / "tmp" / "modal_data" / "reality_check_real"
RENDER_SCENE = ROOT / "tmp" / "render_scene"
ENGINE = gripper_assets().parents[2]  # the contestant pack's engine folder (read on the local side only)
ICD = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}'
EGL = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'
# Slim image plus the real UR12e episodes and the Reality Check engine (real_reality_check.py reads both).
ablation_image = (
    with_sources(slim_base.pip_install("pyarrow", "pillow"))
    .add_local_dir(ROOT / "assets", f"{W}/assets", copy=False)
    .add_local_dir(RC_DATA, f"{W}/data/reality_check_real", copy=False)
    .add_local_dir(ENGINE, "/work/reality-check-contestant-pack/reality-check-practice/engine", ignore=["**/__pycache__"], copy=False)
) if modal.is_local() and RC_DATA.is_dir() else slim_image
# Renderer: the Vulkan and EGL vendor files for the A10G (the driver libraries come from Modal), the render crate,
# the baked scene, and the engine at the path benchmarks/export_render_scene.py reads it from.
render_image = (
    with_sources(slim_base.apt_install("libglvnd0", "ffmpeg")
                 .run_commands("mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d",
                               f"echo '{ICD}' > /etc/vulkan/icd.d/nvidia_icd.json",
                               f"echo '{EGL}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
                 .pip_install("pillow").env({"MUJOCO_GL": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all"}))
    .add_local_dir(ROOT / "assets", f"{W}/assets", copy=False)
    .add_local_dir(ROOT / "render", f"{W}/render", ignore=["target"], copy=False)
    .add_local_dir(RENDER_SCENE, f"{W}/tmp/render_scene", copy=False)
    .add_local_dir(ENGINE, "/Users/aymeric/Documents/Code/DAVE/reality-check-contestant-pack/reality-check-practice/engine",
                   ignore=["**/__pycache__"], copy=False)
) if modal.is_local() and RENDER_SCENE.is_dir() else slim_image


@app.function(image=ablation_image, cpu=CPUS, memory=32768, timeout=6 * 3600)
def ablation_unit(name: str, fits: dict, quick: bool = False) -> dict:
    subprocess.check_call(["cargo", "build", "--release", "--bin", "ultisim_bench"], cwd=W)
    Path("/tmp/fits.json").write_text(json.dumps(fits))
    machine = f"Modal CPU-only container (no GPU), cpu={CPUS} reserved (Modal CPU units), {CPUS} simulator processes"
    cmd = [sys.executable, "benchmarks/ablation.py", "--unit", name, "--fits", "/tmp/fits.json", "--out", "/tmp/out.json",
           "--machine", machine] + (["--quick"] if quick else [])
    p = subprocess.run(cmd, cwd=W, env={**os.environ, "ULTIBENCH_WORLD_JOBS": str(CPUS), "OMP_NUM_THREADS": "1"},
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"unit {name} failed:\n{p.stdout[-3000:]}\n{p.stderr[-6000:]}")
    return json.loads(Path("/tmp/out.json").read_text())


@app.function(image=render_image, gpu="A10G", cpu=16.0, memory=16384, timeout=3600)
def ablation_render_unit() -> dict:
    subprocess.check_call(["cargo", "build", "--release"], cwd=f"{W}/render")
    p = subprocess.run([sys.executable, "benchmarks/ablation_render.py", W, "/tmp/render.json"], cwd=W, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"render failed:\n{p.stdout[-3000:]}\n{p.stderr[-6000:]}")
    return {"unit": "render", "quick": False, "hardware": {"machine": "Modal A10G container, cpu=16 reserved"},
            "result": json.loads(Path("/tmp/render.json").read_text())}


@app.local_entrypoint()
def ablation(what: str = "units", names: str = "", quick: bool = False) -> None:
    import ablation as ab

    assert what in ("parity", "fits", "units", "speed", "render"), what
    assert what == "render" or RC_DATA.is_dir(), f"make the image-free copy of the real episodes first: {RC_DATA}"
    assert what != "render" or RENDER_SCENE.is_dir(), f"bake the scene first (benchmarks/export_render_scene.py): {RENDER_SCENE}"
    ABLATION_OUT.mkdir(parents=True, exist_ok=True)
    fits_path = ABLATION_OUT / f"fits{'_quick' if quick else ''}.json"
    fits = json.loads(fits_path.read_text()) if fits_path.exists() else {}
    assert fits or what in ("parity", "fits", "render"), f"run --what fits first ({fits_path})"

    def save(res: dict) -> None:
        path = ABLATION_OUT / f"{res['unit']}{'_quick' if res['quick'] else ''}_modal.json"
        path.write_text(json.dumps(res, indent=1) + "\n")
        print(f"wrote {path}")

    if what == "render":
        save(ablation_render_unit.remote())
    elif what in ("parity", "speed"):
        save(ablation_unit.remote(what, fits, quick))
    elif what == "fits":  # each fit unit's result is merged into fits.json (keys push_mu, ur12e)
        for res in ablation_unit.map(names.split(",") if names else ab.FIT_UNITS, kwargs={"fits": {}, "quick": quick}):
            save(res)
            fits.update({k: v for k, v in res["result"].items() if k != "unit_wall_s"})
            fits_path.write_text(json.dumps(fits, indent=1) + "\n")
    else:
        todo = names.split(",") if names else list(ab.VARIANTS)
        failed = []
        for name, res in zip(todo, ablation_unit.map(todo, kwargs={"fits": fits, "quick": quick}, return_exceptions=True)):
            if isinstance(res, Exception):
                failed.append(f"{name}: {res}")
            else:
                save(res)
        if failed:
            raise RuntimeError("units failed (the others are saved):\n" + "\n".join(failed))
