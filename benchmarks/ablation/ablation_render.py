"""Item 7 of the ablation: ultisim-render (track/throughput2, with shadow maps) against MuJoCo's Renderer on the
rc_engine scene, in one container: image error against MuJoCo renders and the real Reality Check frames, and speed.

    python benchmarks/ablation/ablation_render.py <throughput2 checkout> <out.json>

The checkout must hold tmp/render_scene (export_render_scene.py output, with real frames) and a built
render/target/release/ultisim_render. Uses that checkout's render_mujoco_bench.py and compare_render_images.py.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

T2 = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SCENE = T2 / "tmp" / "render_scene"
US = str(T2 / "render" / "target" / "release" / "ultisim_render")
FRAMES = "0,16,64,65,66,67"  # two demo frames + the four real frames
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def last_json(cmd: list[str], env: dict | None = None) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True, env={**ENV, **(env or {})}, cwd=T2, check=True)
    return json.loads(p.stdout.strip().splitlines()[-1])


def accuracy(label: str, lighting: str, shadow: int) -> dict:
    us_dir, mj_dir = T2 / "tmp" / f"us_{label}", T2 / "tmp" / "mj_640x360"
    subprocess.run([US, "dump", str(SCENE), str(us_dir), "640", "360", FRAMES, "viewport", "0"], check=True, cwd=T2,
                   env={**ENV, "ULTISIM_LIGHTING": lighting, "ULTISIM_SHADOW": str(shadow)}, capture_output=True)
    if not (mj_dir / "mj_0_wrist.png").exists():
        subprocess.run([sys.executable, "benchmarks/render_mujoco_bench.py", "dump", str(mj_dir), "640", "360", FRAMES],
                       check=True, env=ENV, cwd=T2, capture_output=True)
    r = last_json([sys.executable, "benchmarks/compare_render_images.py", str(SCENE), str(us_dir), str(mj_dir), "640", "360",
                   FRAMES, str(T2 / "tmp" / f"sheet_{label}.png")])
    return {"config": label, "lighting": lighting, "shadow_size": shadow, **r["summary"]}


gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
out = {
    "gpu": gpu,
    "ultisim_shadows_off": last_json([US, "bench", str(SCENE)], {"ULTISIM_SHADOW": "0"}),
    "ultisim_shadows_2048": last_json([US, "bench", str(SCENE)], {"ULTISIM_SHADOW": "2048"}),
    "mujoco": last_json([sys.executable, "benchmarks/render_mujoco_bench.py", "bench"]),
    "image_accuracy": [accuracy("legacy_shading", "legacy", 0), accuracy("mujoco_lights_no_shadows", "mujoco", 0),
                       accuracy("mujoco_lights_shadows_2048", "mujoco", 2048)],
}
adapter = out["ultisim_shadows_off"]["adapter"]
assert "NVIDIA" in adapter or "A10G" in adapter, f"wgpu did not get the A10G: {adapter}"
OUT.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "mujoco"})[:3000])
