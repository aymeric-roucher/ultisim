"""MuJoCo batched physics on the leaning-bolt scene, for the throughput_batch comparison.

Same model as benchmarks/compare_vs_mujoco.py run_mujoco_leaning_bolt (rc_engine-like options, 5 ms timestep,
10 substeps per 50 ms control step), 256 environments with the lean angle jittered by up to +-3 deg like ultisim's
batch, stepped with mujoco.rollout (C++ thread pool) for 60 s of simulated time. Throughput is reported in 50 ms
control steps per second, the unit of ultisim's env_steps_per_s for this scene (one ultisim step = 50 ms).

    env -u PYTHONPATH .venv/bin/python benchmarks/mujoco_batch_physics.py > tmp/mj_batch_physics.json
"""
from __future__ import annotations

import json
import math
import os
import statistics
import time

import mujoco
import numpy as np
from mujoco import rollout

LENGTH, R_HEAD = 0.070, 0.018
N_ENVS, CTRL_STEPS, SUBSTEPS, CHUNK = 256, 1200, 10, 100

XML = """
<mujoco model="leaning_bolt">
  <option timestep="0.005" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <worldbody>
    <geom name="table" type="plane" pos="0 0 0" size="1 1 0.1" friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
    <geom name="wall" type="box" pos="-0.02 0 0.05" size="0.02 0.2 0.05" friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
    <body name="bolt">
      <freejoint/>
      <inertial pos="0 0 0" mass="0.035" diaginertia="1.7e-5 1.7e-5 5.6e-6"/>
      <geom name="bolt_geom" type="cylinder" size="0.018 0.035" friction="0.55 0.005 0.0001" condim="4" solref="0.01 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def initial_qpos(lean_deg: float) -> np.ndarray:
    tip_over = math.degrees(math.atan(R_HEAD / (0.5 * LENGTH)))
    th = math.radians(tip_over + lean_deg)
    half = 0.5 * LENGTH
    x0 = half * math.sin(th) + R_HEAD * math.cos(th) + 0.0002
    z0 = half * math.cos(th) + R_HEAD * math.sin(th) + 0.0002
    return np.array([x0, 0.0, z0, math.cos(-th / 2), 0.0, math.sin(-th / 2), 0.0])


def tilt_deg(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.T
    zz = 1 - 2 * (x * x + y * y)  # world z component of the body z axis
    return np.degrees(np.arccos(np.clip(zz, -1, 1)))


def run(nthread: int) -> dict:
    model = mujoco.MjModel.from_xml_string(XML)
    rng = np.random.default_rng(1000)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    nstate = mujoco.mj_stateSize(model, spec)
    data = mujoco.MjData(model)
    states = np.zeros((N_ENVS, nstate))
    for i in range(N_ENVS):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = initial_qpos(8.0 + 3.0 * rng.uniform(-1, 1))
        mujoco.mj_forward(model, data)
        mujoco.mj_getState(model, data, states[i], spec)
    datas = [mujoco.MjData(model) for _ in range(nthread)]
    qadr = 1 + 3  # time, then qpos: xyz, quat
    tilt0 = None
    wall = 0.0
    with rollout.Rollout(nthread=nthread) as r:
        for c in range(CTRL_STEPS // CHUNK):
            t = time.perf_counter()
            out, _ = r.rollout(model, datas, states, nstep=CHUNK * SUBSTEPS)
            wall += time.perf_counter() - t
            states = out[:, -1, :].copy()
            if c == 0:
                tilt0 = tilt_deg(out[:, 5 * SUBSTEPS - 1, qadr:qadr + 4])
    tilt1 = tilt_deg(states[:, qadr:qadr + 4])
    return {"nthread": nthread, "wall_s": wall, "control_steps_per_s": N_ENVS * CTRL_STEPS / wall,
            "substeps_per_s": N_ENVS * CTRL_STEPS * SUBSTEPS / wall,
            "mean_abs_tilt_change_deg_step5_to_60s": float(np.mean(np.abs(tilt1 - tilt0)))}


if __name__ == "__main__":
    threads = os.cpu_count()
    res = {"scene": "leaning bolt, 8 deg +- 3 deg past tip-over, 60 s idle", "n_envs": N_ENVS,
           "control_step_s": 0.05, "substeps_per_control_step": SUBSTEPS,
           "timing": "median of 3 runs; wall time of rollout calls only"}
    for n in (1, threads):
        runs = [run(n) for _ in range(3)]
        runs.sort(key=lambda x: x["control_steps_per_s"])
        res[f"threads_{n}"] = runs[1]
    print(json.dumps(res))
