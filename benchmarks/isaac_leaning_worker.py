"""Isaac Sim (PhysX) side of the leaning-bolt speed comparison. Runs in its own process because
SimulationApp.close() ends the container's main process; prints one line `ISAAC_JSON:{...}`.

    python benchmarks/isaac_leaning_worker.py <n_envs> <control_steps> <device: cpu|cuda:0>

Scene per environment (0.5 m apart): a fixed wall box and a 35 g cylinder (radius 18 mm, length 70 mm, the
bolt's head radius and length) leaning on it 8 +- 3 deg past tip-over, friction 0.55 static / 0.40 dynamic,
5 ms physics steps, 10 per 50 ms control step, as benchmarks/mujoco_batch_physics.py.

Poses are read through one RigidPrim view over every bolt. On cuda:0 the view returns CUDA torch tensors, which
are copied to the host before numpy sees them (the earlier per-object np.asarray(get_world_pose()) raised
"can't convert cuda:0 device type tensor to numpy" on every GPU run).
"""
from __future__ import annotations

import json
import math
import sys
import time

T0 = time.perf_counter()
n_envs, steps, device = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True, "hide_ui": True, "extra_args": ["--/app/renderer/enabled=false"]})
boot_s = time.perf_counter() - T0

import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.materials import PhysicsMaterial  # noqa: E402
from isaacsim.core.api.objects import DynamicCylinder, FixedCuboid  # noqa: E402
from isaacsim.core.prims import RigidPrim  # noqa: E402

LENGTH, R = 0.070, 0.018
t1 = time.perf_counter()
world = World(stage_units_in_meters=1.0, physics_dt=0.005, rendering_dt=0.05, device=device,
              backend="torch" if device.startswith("cuda") else "numpy")
world.scene.add_default_ground_plane(static_friction=0.55, dynamic_friction=0.40)
mat = PhysicsMaterial("/World/bolt_mat", static_friction=0.55, dynamic_friction=0.40, restitution=0.0)
rng = np.random.default_rng(1000)
side = math.ceil(math.sqrt(n_envs))
for i in range(n_envs):
    ox, oy = 0.5 * (i % side), 0.5 * (i // side)
    th = math.radians(math.degrees(math.atan(R / (0.5 * LENGTH))) + 8.0 + 3.0 * rng.uniform(-1, 1))
    x0 = 0.5 * LENGTH * math.sin(th) + R * math.cos(th) + 0.0002
    z0 = 0.5 * LENGTH * math.cos(th) + R * math.sin(th) + 0.0002
    FixedCuboid(prim_path=f"/World/env{i}/wall", name=f"wall{i}", position=np.array([ox - 0.02, oy, 0.05]),
                scale=np.array([0.04, 0.4, 0.1]), physics_material=mat)
    DynamicCylinder(prim_path=f"/World/env{i}/bolt", name=f"bolt{i}", position=np.array([ox + x0, oy, z0]),
                    orientation=np.array([math.cos(-th / 2), 0.0, math.sin(-th / 2), 0.0]), radius=R, height=LENGTH,
                    mass=0.035, physics_material=mat)
bolts = world.scene.add(RigidPrim("/World/env.*/bolt", name="bolts"))
world.reset()
assert bolts.count == n_envs, f"the view holds {bolts.count} bolts, expected {n_envs}"
scene_s = time.perf_counter() - t1


def tilts() -> np.ndarray:
    quat = bolts.get_world_poses()[1]  # (n, 4) as w, x, y, z
    q = quat.cpu().numpy() if device.startswith("cuda") else np.asarray(quat)
    return np.degrees(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)))


t2 = time.perf_counter()
for _ in range(5 * 10):
    world.step(render=False)
first_s = time.perf_counter() - t2
tilt5 = tilts()
t3 = time.perf_counter()
for _ in range((steps - 5) * 10):
    world.step(render=False)
wall = time.perf_counter() - t3
res = {"simulator": "isaac_sim_physx", "device": device, "n_envs": n_envs, "control_steps": steps,
       "kit_boot_s": boot_s, "scene_build_and_reset_s": scene_s, "first_5_control_steps_s": first_s,
       "wall_s_after_step_5": wall, "env_steps_per_s": n_envs * (steps - 5) / wall,
       "mean_tilt_deg_at_step_5": float(np.mean(tilt5)), "mean_abs_tilt_change_deg": float(np.mean(np.abs(tilts() - tilt5)))}
print("ISAAC_JSON:" + json.dumps(res), flush=True)
app.close()
