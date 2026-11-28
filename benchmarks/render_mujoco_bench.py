"""MuJoCo side of the render comparison: the rc_engine scene, the same frames and cameras as ultisim-render.

Loads the scene exactly as rc_engine does (builtin_catalog().make(task); reset(seed, room=real_cell)), poses it
with the qpos of each frame of tmp/render_scene/scene.json (mj_kinematics + mj_camlight), and renders the three policy cameras with mujoco.Renderer and the shadow flag rc_engine sets.

    env -u PYTHONPATH .venv/bin/python benchmarks/render_mujoco_bench.py bench   > tmp/mj_bench.json
    env -u PYTHONPATH .venv/bin/python benchmarks/render_mujoco_bench.py dump <out_dir> <w> <h> <frames>
    env -u PYTHONPATH .venv/bin/python benchmarks/render_mujoco_bench.py first_frame
"""
from __future__ import annotations

import json
import sys
import time

T0 = time.perf_counter()

from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_render_scene import CAMERAS, make_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "tmp/render_scene/scene.json"
REPEATS = 5


def pose(m: mujoco.MjModel, d: mujoco.MjData, qpos: list[float]) -> None:
    """MuJoCo's own path: set the frame's qpos and run forward kinematics."""
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)


def render_all(renderer: mujoco.Renderer, d: mujoco.MjData, shadows: bool, depth: bool) -> list[np.ndarray]:
    out = []
    for cam in CAMERAS:
        renderer.update_scene(d, camera=cam)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = shadows
        out.append(renderer.render().copy())
        if depth:
            renderer.enable_depth_rendering()
            out.append(renderer.render().copy())
            renderer.disable_depth_rendering()
    return out


def bench() -> None:
    env = make_env()
    m, d = env.model, env.data
    frames = json.loads(SCENE.read_text())["qpos"][:64]
    res = {"what": "mujoco.Renderer, one image per update_scene + render call, rc_engine scene (real_cell room)",
           "offsamples": int(m.vis.quality.offsamples), "shadowsize": int(m.vis.quality.shadowsize), "variants": []}
    for (w, h) in ((224, 224), (640, 360)):
        renderer = mujoco.Renderer(m, h, w)
        for shadows in (True, False):
            for depth in (True, False):
                for n in (1, 16, 64):
                    def run() -> float:
                        t = time.perf_counter()
                        for e in range(n):
                            pose(m, d, frames[e % len(frames)])
                            render_all(renderer, d, shadows, depth)
                        return time.perf_counter() - t
                    run()
                    s = float(np.median([run() for _ in range(REPEATS)]))
                    res["variants"].append({"width": w, "height": h, "shadows": shadows, "depth": depth, "n_envs": n,
                                            "batch_s": s, "images_per_s": n * len(CAMERAS) / s,
                                            "rgb_images_and_depth_maps_counted_as": "one image per camera"})
        renderer.close()
    res["timing"] = f"median of {REPEATS} batches after 1 warm-up; includes qpos -> mj_kinematics per env"
    print(json.dumps(res))


def dump(out: Path, w: int, h: int, frames_idx: list[int]) -> None:
    env = make_env()
    m, d = env.model, env.data
    frames = json.loads(SCENE.read_text())["qpos"]
    out.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    renderer = mujoco.Renderer(m, h, w)
    for f in frames_idx:
        pose(m, d, frames[f])
        imgs = render_all(renderer, d, True, True)
        for k, cam in enumerate(CAMERAS):
            Image.fromarray(imgs[2 * k]).save(out / f"mj_{f}_{cam}.png")
            imgs[2 * k + 1].astype("<f4").tofile(out / f"mj_{f}_{cam}.depth.f32")
    renderer.close()
    print(f"{len(frames_idx)} frames x {len(CAMERAS)} cameras {w}x{h} -> {out}")


def first_frame() -> None:
    env = make_env()
    t_env = time.perf_counter() - T0
    renderer = mujoco.Renderer(env.model, 224, 224)
    imgs = render_all(renderer, env.data, True, True)
    t = time.perf_counter() - T0
    assert imgs[0].any(), "first frame is black"
    print(json.dumps({"import_and_env_s": t_env, "since_interpreter_start_s": t}))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bench":
        bench()
    elif cmd == "dump":
        dump(Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), [int(x) for x in sys.argv[5].split(",")])
    elif cmd == "first_frame":
        first_frame()
    else:
        raise SystemExit(f"unknown command {cmd}")
