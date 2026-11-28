"""Run every throughput measurement and write benchmarks/results_throughput.json.

    cargo build --release --bin ultisim_bench
    (cd render && cargo +1.91.1 build --release)          # renderer crate, needs Rust >= 1.85
    env -u PYTHONPATH .venv/bin/python benchmarks/run_throughput.py

Steps: batched physics (ultisim throughput_batch, pool ablation, World batch, MuJoCo rollout on the same
leaning-bolt scene), scene bake from rc_engine, arm posing check, batched rendering (ultisim-render bench with
and without shadows, MuJoCo Renderer bench), one loop for physics + 3 cameras (ultisim loop vs rc_engine
env.step), image accuracy (ultisim vs MuJoCo vs real Reality Check frames: legacy shading, MuJoCo lights,
MuJoCo lights + shadow maps, decimated, low resolution), startup time and peak memory. Every section records the
load average before and after it, and the file starts with a hardware block.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / "tmp"
SCENE = TMP / "render_scene"
DATASET = Path("/Users/aymeric/Documents/Code/DAVE/capture/rc_dataset")
PY = str(ROOT / ".venv/bin/python")
US_BENCH = str(ROOT / "target/release/ultisim_bench")
US_RENDER = str(ROOT / "render/target/release/ultisim_render")
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
COMPARE_FRAMES = "0,16,64,65,66,67"  # two demo frames + the four real frames


def run_json(cmd: list[str], env: dict | None = None) -> dict:
    before = os.getloadavg()
    p = subprocess.run(cmd, capture_output=True, text=True, env={**ENV, **(env or {})}, cwd=ROOT, check=True)
    return {**json.loads(p.stdout.strip().splitlines()[-1]), "loadavg_before": list(before),
            "loadavg_after": list(os.getloadavg())}


def load_avg() -> str:
    return subprocess.run(["uptime"], capture_output=True, text=True, check=True).stdout.strip()


def sysctl(key: str) -> str:
    return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, check=True).stdout.strip()


def hardware() -> dict:
    gpu = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, check=True).stdout
    field = lambda name: next(ln.split(":", 1)[1].strip() for ln in gpu.splitlines() if ln.strip().startswith(name))
    return {"label": "laptop (Apple M4 MacBook), shared with other sessions", "cpu": sysctl("machdep.cpu.brand_string"),
            "performance_cores": int(sysctl("hw.perflevel0.physicalcpu")),
            "efficiency_cores": int(sysctl("hw.perflevel1.physicalcpu")), "logical_cpus": int(sysctl("hw.ncpu")),
            "memory_gb": int(sysctl("hw.memsize")) / 2**30, "gpu": f"{field('Chipset Model')}, {field('Total Number of Cores')} cores",
            "threads_used": int(sysctl("hw.ncpu")), "os": f"macOS {subprocess.run(['sw_vers', '-productVersion'], capture_output=True, text=True, check=True).stdout.strip()}"}


def loop_runs(n: int, physics: str, shadow: int, repeats: int = 3) -> dict:
    """ultisim loop: fastest of `repeats` runs, each with its load average."""
    runs = [run_json([US_RENDER, "loop", str(SCENE), str(n), "640", "360", "40", physics], {"ULTISIM_SHADOW": str(shadow)})
            for _ in range(repeats)]
    best = min(runs, key=lambda r: r["wall_s"])
    return {**best, "shadow_size": shadow, "repeats": repeats, "all_wall_s": [r["wall_s"] for r in runs]}


def startup(cmd: list[str]) -> dict:
    walls, rss, inner = [], [], None
    for _ in range(5):
        t = time.perf_counter()
        p = subprocess.run(["/usr/bin/time", "-l", *cmd], capture_output=True, text=True, env=ENV, cwd=ROOT, check=True)
        walls.append(time.perf_counter() - t)
        rss.append(int(re.search(r"(\d+)\s+maximum resident set size", p.stderr).group(1)) / 2**20)
        inner = json.loads(p.stdout.strip().splitlines()[-1])
    return {"process_wall_s_median_of_5": statistics.median(walls), "peak_rss_mb_median_of_5": statistics.median(rss),
            "breakdown_last_run": inner}


def image_accuracy(label: str, w: int, h: int, cell: float, lighting: str = "mujoco", shadow: int = 2048) -> dict:
    us_dir, mj_dir = TMP / f"us_{label}", TMP / f"mj_{w}x{h}"
    subprocess.run([US_RENDER, "dump", str(SCENE), str(us_dir), str(w), str(h), COMPARE_FRAMES, "viewport", str(cell)],
                   check=True, env={**ENV, "ULTISIM_LIGHTING": lighting, "ULTISIM_SHADOW": str(shadow)}, cwd=ROOT,
                   capture_output=True)
    if not (mj_dir / "mj_0_wrist.png").exists():
        subprocess.run([PY, "benchmarks/render_mujoco_bench.py", "dump", str(mj_dir), str(w), str(h), COMPARE_FRAMES],
                       check=True, env=ENV, cwd=ROOT, capture_output=True)
    res = run_json([PY, "benchmarks/compare_render_images.py", str(SCENE), str(us_dir), str(mj_dir), str(w), str(h),
                    COMPARE_FRAMES, str(TMP / f"sheet_{label}.png")])
    return {"config": label, "width": w, "height": h, "decimate_cell_m": cell, "lighting": lighting,
            "shadow_size": shadow, **res["summary"]}


def main() -> None:
    out: dict = {"hardware": hardware(), "load_before": load_avg(),
                 "note": "laptop numbers only; the Modal A10G pass is benchmarks/results_throughput_a10g.json, never "
                         "mixed into one ratio with these"}
    print("physics: ultisim throughput_batch", file=sys.stderr)
    out["physics_ultisim"] = run_json([US_BENCH, "throughput_batch"])
    out["physics_pool_ablation"] = run_json([US_BENCH, "pool_ablation"])
    out["physics_world_batch"] = run_json([US_BENCH, "world_batch"])
    out["physics_ultibench_leaning_batch"] = run_json([US_BENCH, "ultibench_leaning_batch"])
    print("physics: MuJoCo rollout", file=sys.stderr)
    out["physics_mujoco_leaning_bolt"] = run_json([PY, "benchmarks/mujoco_batch_physics.py"])
    if not (SCENE / "scene.json").exists():
        subprocess.run([PY, "benchmarks/export_render_scene.py", str(SCENE), "--demo", "64", "--real", str(DATASET)],
                       check=True, env=ENV, cwd=ROOT)
    out["arm_posing_check"] = run_json([US_RENDER, "check_arm", str(SCENE)])
    print("render: ultisim", file=sys.stderr)
    out["render_ultisim"] = run_json([US_RENDER, "bench", str(SCENE)], {"ULTISIM_SHADOW": "0"})
    out["render_ultisim_shadows_2048"] = run_json([US_RENDER, "bench", str(SCENE)], {"ULTISIM_SHADOW": "2048"})
    print("render: MuJoCo", file=sys.stderr)
    out["render_mujoco"] = run_json([PY, "benchmarks/render_mujoco_bench.py", "bench"])
    print("render: image accuracy", file=sys.stderr)
    out["render_image_accuracy"] = [
        image_accuracy("legacy_shading_640x360", 640, 360, 0.0, "legacy", 0),
        image_accuracy("mujoco_lights_no_shadows_640x360", 640, 360, 0.0, "mujoco", 0),
        image_accuracy("mujoco_lights_shadows1024_640x360", 640, 360, 0.0, "mujoco", 1024),
        image_accuracy("full_640x360", 640, 360, 0.0, "mujoco", 2048),
        image_accuracy("mujoco_lights_shadows4096_640x360", 640, 360, 0.0, "mujoco", 4096),
        image_accuracy("decimate5mm_640x360", 640, 360, 0.005),
        image_accuracy("full_320x180", 320, 180, 0.0),
    ]
    print("loop: physics + 3 cameras every 50 ms", file=sys.stderr)
    out["loop_ultisim"] = [loop_runs(n, phys, sh) for phys in ("leaning", "hole") for n in (1, 64) for sh in (2048, 0)]
    out["loop_mujoco_rc_engine"] = run_json([PY, "benchmarks/loop_mujoco.py", "40"])
    print("startup", file=sys.stderr)
    out["startup_to_first_frame"] = {
        "what": "process start to exit after the first 3-camera 224x224 RGB + depth frame is in host memory; warm "
                "file cache; ultisim reads the pre-baked scene (bake: benchmarks/export_render_scene.py, one-off)",
        "ultisim_render": startup([US_RENDER, "first_frame", str(SCENE)]),
        "mujoco_rc_engine": startup([PY, "benchmarks/render_mujoco_bench.py", "first_frame"]),
    }
    out["load_after"] = load_avg()
    (ROOT / "benchmarks/results_throughput.json").write_text(json.dumps(out, indent=1))
    print("wrote benchmarks/results_throughput.json", file=sys.stderr)


if __name__ == "__main__":
    main()
