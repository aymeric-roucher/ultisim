"""Run benchmarks/ablation.py units on Modal A10G containers, all with the same explicit CPU reservation.

    tmp/strip_rc_data.py data/reality_check_real tmp/modal_data/reality_check_real   # image-free copy (13 MB)
    modal run benchmarks/modal_ablation.py::parity     # one unit, compare with a local run
    modal run benchmarks/modal_ablation.py::fits       # fit units -> tmp/ablation/fits.json
    modal run benchmarks/modal_ablation.py::units      # every variant unit, fanned out, frozen fits
    modal run benchmarks/modal_ablation.py::speed      # ONE container, every variant in sequence

Accuracy units use a slim image (Rust, MuJoCo 4.0.1); the speed unit uses main's cached UltiBench v0.3 image
definition unchanged. Binaries are built into the image. Simulators run on the CPU; the GPU is unused here.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
# The contestant pack sits beside the checkout (resolved on the local side only; containers get it mounted).
ENGINE = (next(p for p in ROOT.parents if (p / "reality-check-contestant-pack").is_dir())
          / "reality-check-contestant-pack" / "reality-check-practice" / "engine") if modal.is_local() else Path("/unused")
CPU = 16.0  # the same explicit reservation for every unit
MACHINE = f"Modal A10G container, {CPU:g} vCPU reserved"
OUT = ROOT / "tmp" / "ablation"

def with_code(base: modal.Image) -> modal.Image:
    """Our branch and vanilla built into the image, data and scripts mounted."""
    return (
        base.add_local_dir(ROOT / "src", "/work/ultisim/src", copy=True)
        .add_local_dir(ROOT / "assets", "/work/ultisim/assets", copy=True)
        .add_local_file(ROOT / "Cargo.toml", "/work/ultisim/Cargo.toml", copy=True)
        .add_local_file(ROOT / "Cargo.lock", "/work/ultisim/Cargo.lock", copy=True)
        .run_commands("cd /work/ultisim && cargo build --release --bin ultisim_bench")
        # vanilla = main at 3f1880f (tmp/vanilla worktree), for its legacy push and ring solvers
        .add_local_dir(ROOT / "tmp" / "vanilla" / "src", "/work/vanilla/src", copy=True)
        .add_local_file(ROOT / "tmp" / "vanilla" / "Cargo.toml", "/work/vanilla/Cargo.toml", copy=True)
        .run_commands("cd /work/vanilla && cargo build --release --bin ultisim_bench")
        .add_local_dir(ROOT / "benchmarks", "/work/ultisim/benchmarks", ignore=["__pycache__", "results_*.json", "ultibench_results.json"])
        .add_local_file(ROOT / "data" / "mit_push_rect1_json.zip", "/work/ultisim/data/mit_push_rect1_json.zip")
        .add_local_file(ROOT / "data" / "copper_rings_insertion.zip", "/work/ultisim/data/copper_rings_insertion.zip")
        .add_local_file(ROOT / "data" / "real_peg_hex_insertion.zip", "/work/ultisim/data/real_peg_hex_insertion.zip")
        .add_local_dir(ROOT / "tmp" / "modal_data" / "reality_check_real", "/work/ultisim/data/reality_check_real")
        .add_local_dir(ENGINE, "/work/reality-check-contestant-pack/reality-check-practice/engine", ignore=["**/__pycache__"])
    )


RUST = "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable"
ENV = {"PATH": "/root/.cargo/bin:/usr/local/bin:/usr/bin:/bin"}
# Accuracy units: slim image (Rust, MuJoCo 4.0.1, numpy, pyarrow, pillow); no Isaac is involved.
slim = with_code(modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
                 .apt_install("curl", "build-essential", "pkg-config", "libgl1", "libegl1")
                 .run_commands(RUST).pip_install("numpy", "mujoco==4.0.1", "pyarrow", "pillow").env(ENV))
# Speed comparison: main's cached UltiBench v0.3 image definition (benchmarks/modal_ultibench.py on main), unchanged.
full = with_code(
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("curl", "build-essential", "pkg-config", "libglu1-mesa", "libgl1", "libegl1", "libx11-6", "libxext6",
                 "libxt6", "libsm6", "libice6", "libvulkan1")
    .run_commands(
        RUST,
        "pip install --upgrade pip",
        "pip install numpy mujoco==4.0.1",
        "pip install 'isaacsim==6.2.0.0' 'isaacsim-core==6.2.0.0' 'isaacsim-app==6.2.0.0' "
        "'isaacsim-extscache-physics==6.2.0.0' 'isaacsim-extscache-kit==6.2.0.0' "
        "'isaacsim-extscache-kit-sdk==6.2.0.0' --extra-index-url https://pypi.nvidia.com",
    )
    .run_commands("pip install 'isaacsim[all]==6.2.0.0' --extra-index-url https://pypi.nvidia.com")
    .run_commands("pip uninstall -y mujoco mujoco-core mujoco-studio || true", "pip install --no-cache-dir mujoco==4.0.1")
    .env({**ENV, "OMNI_KIT_ACCEPT_EULA": "YES", "ACCEPT_EULA": "Y", "PRIVACY_CONSENT": "Y"})
    .pip_install("pyarrow", "pillow"))
T2 = ROOT / "tmp" / "throughput2"  # git worktree add --detach tmp/throughput2 track/throughput2 (renderer with shadows)
ICD = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3"}}'
EGL = '{"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}'
# Renderer: slim base plus the Vulkan loader and NVIDIA ICD / EGL vendor files (the driver libraries come from Modal).
render_img = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("curl", "build-essential", "pkg-config", "libgl1", "libegl1", "libvulkan1", "libglvnd0", "ffmpeg")
    .run_commands(RUST, "mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d",
                  f"echo '{ICD}' > /etc/vulkan/icd.d/nvidia_icd.json", f"echo '{EGL}' > /usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    .pip_install("numpy", "mujoco==4.0.1", "pillow")
    .env({**ENV, "MUJOCO_GL": "egl", "NVIDIA_DRIVER_CAPABILITIES": "all"})
    .add_local_dir(T2 / "src", "/work/t2/src", copy=True)
    .add_local_dir(T2 / "assets", "/work/t2/assets", copy=True)
    .add_local_file(T2 / "Cargo.toml", "/work/t2/Cargo.toml", copy=True)
    .add_local_dir(T2 / "render", "/work/t2/render", copy=True, ignore=["target"])
    .run_commands("cd /work/t2/render && cargo build --release")
    .add_local_dir(T2 / "benchmarks", "/work/t2/benchmarks", ignore=["__pycache__", "*.json"])
    .add_local_dir(ROOT / "tmp" / "render_scene", "/work/t2/tmp/render_scene")
    .add_local_file(ROOT / "benchmarks" / "ablation_render.py", "/work/ablation_render.py")
    .add_local_dir(ENGINE, "/Users/aymeric/Documents/Code/DAVE/reality-check-contestant-pack/reality-check-practice/engine",
                   ignore=["**/__pycache__"])
) if modal.is_local() and T2.is_dir() else modal.Image.debian_slim()
app = modal.App("ultisim-ablation")


def run_unit(name: str, fits: dict, quick: bool) -> dict:
    Path("/tmp/fits.json").write_text(json.dumps(fits))
    env = {"ULTIBENCH_WORLD_JOBS": str(int(CPU)), "OMP_NUM_THREADS": "1", "ULTISIM_VANILLA_BIN": "/work/vanilla/target/release/ultisim_bench", **ENV}
    cmd = ["python", "benchmarks/ablation.py", "--unit", name, "--fits", "/tmp/fits.json", "--out", "/tmp/out.json",
           "--machine", MACHINE] + (["--quick"] if quick else [])
    p = subprocess.run(cmd, cwd="/work/ultisim", env=env, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"unit {name} failed:\n{p.stdout[-3000:]}\n{p.stderr[-6000:]}")
    return json.loads(Path("/tmp/out.json").read_text())


@app.function(image=slim, gpu="A10G", cpu=CPU, memory=16384, timeout=4 * 3600)
def unit(name: str, fits: dict, quick: bool = False) -> dict:
    return run_unit(name, fits, quick)


@app.function(image=full, gpu="A10G", cpu=CPU, memory=16384, timeout=4 * 3600)
def speed_unit(fits: dict, quick: bool = False) -> dict:
    return run_unit("speed", fits, quick)


@app.function(image=slim, gpu="A10G", cpu=CPU, memory=16384, timeout=3600)
def shell_cmd(cmd: str) -> str:
    """Debug helper: run one shell command in the slim image (e.g. a single failing replay)."""
    p = subprocess.run(["bash", "-c", cmd], cwd="/work/ultisim", capture_output=True, text=True, env=ENV)
    return f"exit {p.returncode}\n{p.stdout[-6000:]}\n{p.stderr[-6000:]}"


def save(res: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{res['unit']}{'_quick' if res['quick'] else ''}_modal.json"
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {path}")


@app.local_entrypoint()
def parity() -> None:
    save(unit.remote("parity", {}))


@app.local_entrypoint()
def fits(names: str = "fit_push_world,fit_ur12e", quick: bool = False) -> None:
    """Fit units; results merged into tmp/ablation/fits.json (keys push_mu, ur12e)."""
    path = OUT / f"fits{'_quick' if quick else ''}.json"
    merged = json.loads(path.read_text()) if path.exists() else {}
    for res in unit.map(names.split(","), kwargs={"fits": {}, "quick": quick}):
        save(res)
        merged.update({k: v for k, v in res["result"].items() if k != "unit_wall_s"})
        path.write_text(json.dumps(merged, indent=1) + "\n")


EVAL_UNITS = ["full", "legacy", "dhat_0.8mm", "dhat_1.5mm", "legacy_seat_small_dhat", "err_tol_2e-5", "fixed_1ms",
              "fixed_5ms", "no_multi_fidelity", "friction_3_passes", "grip_linkage_drive", "grip_vanilla_8dof",
              "grip_vanilla_8dof_no_pad_fix"]  # = benchmarks/ablation.py VARIANTS


@app.local_entrypoint()
def units(names: str = "", quick: bool = False) -> None:
    f = json.loads((OUT / f"fits{'_quick' if quick else ''}.json").read_text())
    todo = names.split(",") if names else EVAL_UNITS
    failed = []
    for name, res in zip(todo, unit.map(todo, kwargs={"fits": f, "quick": quick}, return_exceptions=True)):
        if isinstance(res, Exception):
            failed.append(f"{name}: {res}")
            continue
        save(res)
    if failed:
        raise RuntimeError("units failed (the others are saved):\n" + "\n".join(failed))


@app.local_entrypoint()
def sh(cmd: str) -> None:
    print(shell_cmd.remote(cmd))


@app.local_entrypoint()
def speed(quick: bool = False) -> None:
    f = json.loads((OUT / f"fits{'_quick' if quick else ''}.json").read_text())
    save(speed_unit.remote(f, quick))


@app.function(image=render_img, gpu="A10G", cpu=CPU, memory=16384, timeout=3600)
def render_unit() -> dict:
    p = subprocess.run(["python", "/work/ablation_render.py", "/work/t2", "/tmp/render.json"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"render failed:\n{p.stdout[-3000:]}\n{p.stderr[-6000:]}")
    return {"unit": "render", "quick": False, "hardware": {"machine": MACHINE}, "result": json.loads(Path("/tmp/render.json").read_text())}


@app.local_entrypoint()
def render() -> None:
    save(render_unit.remote())
