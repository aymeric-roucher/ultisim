"""MuJoCo side of the physics + cameras loop: rc_engine's own step (servo drive, 10 MuJoCo substeps of 5 ms per
50 ms control step, full model with arm dynamics and parts) and its own observation render (3 policy cameras,
640x360 RGB, shadows as rc_engine sets them), driven by a scripted joint motion like ultisim_render loop.

rc_engine runs one environment per process and renders on one GL context, so N environments cost N times one;
the number reported is per environment. Minimum wall time of 3 runs, with and without rendering.

    env -u PYTHONPATH .venv/bin/python benchmarks/loop_mujoco.py 40 > tmp/loop_mujoco.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_render_scene import make_env  # noqa: E402

from rc_engine.schema import JointDelta  # noqa: E402


def run(steps: int, render: bool) -> tuple[float, int]:
    env = make_env()
    env.render = render
    n_images = 0
    t = time.perf_counter()
    for k in range(1, steps + 1):
        phase = 2 * np.pi * k / 40.0
        delta = 0.2 * (2 * np.pi / 40.0) * np.cos(phase + np.arange(6))  # d/dk of 0.2 sin(phase + j)
        res = env.step(JointDelta(values=tuple(delta.tolist()), gripper=0.5 * (1 + np.sin(2 * phase))))
        n_images += len(res.obs.images)
    return time.perf_counter() - t, n_images


def main() -> None:
    steps = int(sys.argv[1])
    out = {"what": "rc_engine env.step: servo drive + 10 x 5 ms MuJoCo substeps per 50 ms step, full tabletop model, "
                   "then 3 policy cameras rendered (rc_engine _obs) when render is on",
           "control_steps": steps, "timing": "minimum of 3 runs, env construction excluded"}
    for render in (True, False):
        walls, n_img = [], 0
        for _ in range(3):
            w, n_img = run(steps, render)
            walls.append(w)
        s = min(walls)
        key = "with_cameras" if render else "physics_only"
        out[key] = {"wall_s": s, "images": n_img, "images_per_s": n_img / s, "env_control_steps_per_s": steps / s}
    env = make_env()
    out["camera_sizes"] = {c.name: [c.width, c.height] for c in env.spec.cameras}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
