"""Headless NVIDIA Isaac Sim 6.2 (PhysX 5) worker for UltiBench, run by benchmarks/modal_ultibench_merged.py in its own
process (Kit owns the process and its shutdown hooks).

    python isaac_worker.py PACK OUT_JSON [--subset N] [--cases a,b]

Reads the same pack as every other simulator and scores with the same metric functions (ultibench_cases).
Cases: mit_push, copper_rings, ur12e_gripper, silicone_biaxial. Not run in Isaac: peg_hex_real (needs the
socket meshes as USD) and leaning_bolt (analytic).

Per case, two variants, fitted on the train split only:
  - isaac_default: PhysX default solver settings (ISAAC_DEFAULT: 4 position / 1 velocity iterations, default
    contact and rest offsets) at v0.3's timesteps; physical parameters fitted with ISAAC_PHYS_GRIDS. These grids
    are coarser than the shared MuJoCo / ultisim search (each Isaac evaluation steps PhysX from Python): flagged
    in the results.
  - isaac_tuned: one coordinate-descent round over ISAAC_TUNE_SPACE (a coarser timestep, iterations, contact and
    rest offsets; finer timesteps were left out for cost) from the default fit, physical parameters held at the
    default fit (a modest tune).
Isaac's models are v0.3's: a kinematic cylinder pushing a box; a sphere probe in a 24-box polygonal hole (NOT the
chamfered bore of the other simulators); a single revolute finger with a PD drive (not the 2F-140 linkage); a
hand-written Warp Neo-Hookean relaxation (NOT a PhysX solver) for the silicone sheet.
Latency: the worker runs alone with every Kit thread pinned to ultibench_merged.latency_cores() (the single core of the
other simulators' latency runs); the test evaluation's per-trial times are the latency.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultibench_merged import latency_cores, load_pack, uc_json  # noqa: E402
import ultibench_cases as uc  # noqa: E402

t_boot0 = time.perf_counter()
from isaacsim import SimulationApp  # noqa: E402

sim_app = SimulationApp({"headless": True, "hide_ui": True, "extra_args": ["--/app/renderer/enabled=false"]})
KIT_BOOT_S = time.perf_counter() - t_boot0

import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, UsdPhysics  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.materials import PhysicsMaterial  # noqa: E402
from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder, DynamicSphere, FixedCuboid  # noqa: E402

print(f"[isaac_worker] Kit + PhysX 5 ready in {KIT_BOOT_S:.2f}s", flush=True)

ISAAC_DEFAULT = {"dt_scale": 1.0, "pos_iters": 4, "vel_iters": 1, "contact_offset": None, "rest_offset": None}
ISAAC_TUNE_SPACE: dict[str, list] = {"dt_scale": [2.0], "pos_iters": [8, 16, 32], "vel_iters": [4],
                                     "contact_offset": [0.0005, 0.002, 0.01], "rest_offset": [0.0, 0.0002]}
# The gripper model has no contact: only the timestep and iterations are tuned.
GRIP_TUNE_SPACE = {k: ISAAC_TUNE_SPACE[k] for k in ("dt_scale", "pos_iters", "vel_iters")}
FEM_DEFAULT = {"n_xy": 3, "iters": 10}
FEM_TUNE_SPACE: dict[str, list] = {"n_xy": [2, 4, 5], "iters": [4, 20, 35]}
ISAAC_PHYS_GRIDS: dict[str, dict[str, list]] = {
    "mit_push": {"mu_table": [0.05, 0.12, 0.27, 0.6], "mu_pusher": [0.05, 0.12, 0.27, 0.6]},
    "copper_rings": {"kp_xy": [400.0, 900.0, 3000.0], "kp_z": [400.0, 900.0, 3000.0], "kd": [30.0, 60.0, 120.0],
                     "hole_r": [0.0006, 0.0012, 0.0018], "top_z": [0.0035, 0.0045, 0.0055], "mu": [0.1, 0.25, 0.4]},
    "ur12e_gripper": {"damp": [2.0, 6.0, 14.0], "stop": [0.18, 0.21, 0.24], "lag": [0, 1, 2]},
}
ISAAC_START = {"copper_rings": {"kp_xy": 900.0, "kp_z": 900.0, "kd": 60.0, "hole_r": 0.0012, "top_z": 0.0045, "mu": 0.25},
               "ur12e_gripper": {"damp": 6.0, "stop": 0.21, "lag": 1}}


def pin_all_threads(cores: set[int]) -> None:
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cores)


def new_world(dt: float, gravity: bool = True) -> tuple[World, object]:
    omni.usd.get_context().new_stage()
    world = World(stage_units_in_meters=1.0, physics_dt=dt, rendering_dt=dt)
    stage = omni.usd.get_context().get_stage()
    if not gravity:
        scene_prim = stage.GetPrimAtPath("/physicsScene")
        assert scene_prim.IsValid(), "no /physicsScene prim"
        UsdPhysics.Scene(scene_prim).CreateGravityMagnitudeAttr(0.0)
    return world, stage


def apply_settings(stage: object, s: dict) -> None:
    """Iterations on every rigid body, contact / rest offsets on every collider (None = PhysX default)."""
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            api.CreateSolverPositionIterationCountAttr(s["pos_iters"])
            api.CreateSolverVelocityIterationCountAttr(s["vel_iters"])
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            if s["contact_offset"] is not None:
                api.CreateContactOffsetAttr(s["contact_offset"])
            if s["rest_offset"] is not None:
                api.CreateRestOffsetAttr(s["rest_offset"])


def push_isaac(trials: list[dict], meta: dict, f: dict) -> dict:
    s, p = f["settings"], f["params"]
    dt_phys = 0.002 * s["dt_scale"]
    world, stage = new_world(dt_phys)
    mt, mp = p["mu_table"], p["mu_pusher"]
    mat_table = PhysicsMaterial(prim_path="/World/MatTable", static_friction=mt, dynamic_friction=mt, restitution=0.0)
    mat_push = PhysicsMaterial(prim_path="/World/MatPush", static_friction=mp, dynamic_friction=mp, restitution=0.0)
    world.scene.add_default_ground_plane(static_friction=mt, dynamic_friction=mt, restitution=0.0)
    rect = world.scene.add(DynamicCuboid(prim_path="/World/Rect1", name="rect1", position=np.array([0.0, 0.0, uc.PUSH_HALF_Z]),
                                         scale=np.array([2 * uc.PUSH_HALF, 2 * uc.PUSH_HALF, 2 * uc.PUSH_HALF_Z]),
                                         mass=uc.PUSH_MASS, physics_material=mat_table))
    pusher = world.scene.add(DynamicCylinder(prim_path="/World/Pusher", name="pusher", position=np.array([0.0, 0.3, 0.015]),
                                             radius=uc.PUSH_RADIUS, height=0.030, mass=50.0, physics_material=mat_push))
    UsdPhysics.RigidBodyAPI(pusher.prim).CreateKinematicEnabledAttr(True)
    apply_settings(stage, s)
    world.reset()
    finals, trial_ms = [], []
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        tips = tr["tip_xy"]
        sub = max(1, round(tr["dt"] / dt_phys))
        t0 = time.perf_counter()
        rect.set_world_pose(position=np.array([ox, oy, uc.PUSH_HALF_Z]),
                            orientation=np.array([math.cos(oth / 2.0), 0.0, 0.0, math.sin(oth / 2.0)]))
        rect.set_linear_velocity(np.zeros(3))
        rect.set_angular_velocity(np.zeros(3))
        pusher.set_world_pose(position=np.array([tips[0][0], tips[0][1], 0.015]))
        world.step(render=False)
        for k in range(1, len(tips)):
            for j in range(1, sub + 1):
                q = tips[k - 1] + (j / sub) * (tips[k] - tips[k - 1])
                pusher.set_world_pose(position=np.array([q[0], q[1], 0.015]))
                world.step(render=False)
        trial_ms.append((time.perf_counter() - t0) * 1e3)
        pos, quat = rect.get_world_pose()
        finals.append((float(pos[0]), float(pos[1]), 2.0 * math.atan2(float(quat[3]), float(quat[0]))))
    world.clear_instance()
    out = uc.push_errors(trials, finals)
    out["trial_ms"] = trial_ms
    out["ctrl_steps_per_s"] = sum(len(t["tip_xy"]) - 1 for t in trials) / (sum(trial_ms) * 1e-3)
    return out


def ring_isaac(eps: list[dict], meta: dict, f: dict) -> dict:
    s, p = f["settings"], f["params"]
    dt_phys = 0.004 * s["dt_scale"]
    world, stage = new_world(dt_phys, gravity=False)
    mu = p["mu"]
    mat = PhysicsMaterial(prim_path="/World/MatHole", static_friction=mu, dynamic_friction=mu, restitution=0.0)
    n_sides, wt = 24, 0.015
    hr, top = p["hole_r"], p["top_z"]
    ww = 2.0 * (hr + uc.RING_PROBE_R) * math.tan(math.pi / n_sides) * 1.15
    # Same bore as the other simulators without the chamfer: radius hole_r, floor RING_DEPTH under top_z, faces
    # offset outward by the probe radius so the probe centre's free space matches ultisim's point free space.
    rs = uc.RING_PROBE_R
    world.scene.add(FixedCuboid(prim_path="/World/Floor", name="floor", position=np.array([0.0, 0.0, top - uc.RING_DEPTH - rs - 0.005]),
                                scale=np.array([0.06, 0.06, 0.01]), physics_material=mat))
    for k in range(n_sides):
        ang = k * 2.0 * math.pi / n_sides
        r_mid = hr + rs + wt
        world.scene.add(FixedCuboid(prim_path=f"/World/Wall_{k}", name=f"wall_{k}",
                                    position=np.array([r_mid * math.cos(ang), r_mid * math.sin(ang), top - rs - 0.5 * uc.RING_DEPTH]),
                                    orientation=np.array([math.cos(ang / 2.0), 0.0, 0.0, math.sin(ang / 2.0)]),
                                    scale=np.array([2.0 * wt, ww, uc.RING_DEPTH]), physics_material=mat))
    ring = world.scene.add(DynamicSphere(prim_path="/World/Ring", name="ring", position=np.array([0.0, 0.0, 0.03]),
                                         radius=uc.RING_PROBE_R, mass=0.5, physics_material=mat))
    apply_settings(stage, s)
    world.reset()
    kp = np.array([p["kp_xy"], p["kp_xy"], p["kp_z"]])
    preds, trial_ms = [], []
    for ep in eps:
        sub = max(1, round(ep["dt"] / dt_phys))
        t0 = time.perf_counter()
        ring.set_world_pose(position=ep["x_real"][0], orientation=np.array([1.0, 0.0, 0.0, 0.0]))
        ring.set_linear_velocity(np.zeros(3))
        x = np.empty_like(ep["x_real"])
        fz = np.empty(len(ep["x_ref"]))
        for k, xr in enumerate(ep["x_ref"]):
            acc = 0.0
            for _ in range(sub):
                pos, _ = ring.get_world_pose()
                vel = ring.get_linear_velocity()
                v_next = vel + ((kp * (xr - pos) - p["kd"] * vel) / 0.5) * dt_phys  # impedance as a velocity update
                ring.set_linear_velocity(v_next)
                world.step(render=False)
                acc += 0.5 * (float(ring.get_linear_velocity()[2]) - float(v_next[2])) / dt_phys  # contact fz
            x[k] = ring.get_world_pose()[0]
            fz[k] = acc / sub
        trial_ms.append((time.perf_counter() - t0) * 1e3)
        preds.append((x, fz))
    world.clear_instance()
    return uc.ring_scores(eps, preds, trial_ms, [float("nan")])


def gripper_isaac_raw(eps: list[dict], f: dict) -> tuple[list[np.ndarray], list[float]]:
    """Unclamped openings per episode (the part stop is applied afterwards, so one simulation scores every stop).
    Episodes start from the recorded opening by posing the finger, without rebuilding the PhysX scene (from
    main's working-tree edit of isaac_worker.py)."""
    s, p = f["settings"], f["params"]
    dt_phys = 0.002 * s["dt_scale"]
    world, stage = new_world(dt_phys)
    world.scene.add(FixedCuboid(prim_path="/World/Base", name="base", position=np.array([0.0, 0.0, 0.2]),
                                scale=np.array([0.06, 0.06, 0.04])))
    finger = world.scene.add(DynamicCuboid(prim_path="/World/Finger", name="finger", position=np.array([0.0, 0.04, 0.2]),
                                           scale=np.array([0.02, 0.08, 0.02]), mass=0.05))
    j_prim = UsdPhysics.RevoluteJoint.Define(stage, "/World/DriverJoint")
    j_prim.CreateAxisAttr("X")
    j_prim.CreateBody0Rel().SetTargets(["/World/Base"])
    j_prim.CreateBody1Rel().SetTargets(["/World/Finger"])
    j_prim.CreateLocalPos0Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    j_prim.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, -0.04, 0.0))
    j_prim.CreateLowerLimitAttr(0.0)
    j_prim.CreateUpperLimitAttr(math.degrees(0.8))
    drive = UsdPhysics.DriveAPI.Apply(j_prim.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(120.0)
    drive.CreateDampingAttr(p["damp"])
    drive.CreateMaxForceAttr(6.2)
    target = drive.CreateTargetPositionAttr(0.0)
    apply_settings(stage, s)
    world.reset()
    lag = int(round(p["lag"]))
    preds, trial_ms = [], []
    for ep in eps:
        sub = max(1, round(ep["dt"] / dt_phys))
        q0 = 0.8 * max(0.0, min(1.0, 1.0 - float(ep["meas"][0])))
        target.Set(math.degrees(q0))
        finger.set_world_pose(position=np.array([0.0, 0.04, 0.2]),
                              orientation=np.array([math.cos(q0 / 2.0), math.sin(q0 / 2.0), 0.0, 0.0]))
        finger.set_linear_velocity(np.zeros(3))
        finger.set_angular_velocity(np.zeros(3))
        world.step(render=False)
        t0 = time.perf_counter()
        pr = np.empty(len(ep["cmds"]))
        for k in range(len(ep["cmds"])):
            target.Set(math.degrees(0.8 * max(0.0, min(1.0, 1.0 - float(ep["cmds"][max(0, k - lag)])))))
            for _ in range(sub):
                world.step(render=False)
            _, quat = finger.get_world_pose()
            ang = 2.0 * math.atan2(float(quat[1]), float(quat[0]))
            pr[k] = max(0.0, min(1.0, 1.0 - max(0.0, min(0.8, abs(ang))) / 0.8))
        trial_ms.append((time.perf_counter() - t0) * 1e3)
        preds.append(pr)
    world.clear_instance()
    return preds, trial_ms


def gripper_score(eps: list[dict], raw: tuple[list[np.ndarray], list[float]], stop: float) -> dict:
    return uc.grip_scores(eps, [np.maximum(stop, pr) for pr in raw[0]], raw[1])


def gripper_isaac(eps: list[dict], meta: dict, f: dict) -> dict:
    return gripper_score(eps, gripper_isaac_raw(eps, f), f["params"]["stop"])


def biaxial_warp(specs: list[dict], meta: dict, f: dict) -> dict:
    """NVIDIA Warp (ships with Isaac Sim) 3D Neo-Hookean tetrahedral sheet, free thickness relaxed by gradient steps."""
    import warp as wp

    wp.init()
    s = f["settings"]

    @wp.kernel
    def snh_grad(x: wp.array(dtype=wp.vec3), tets: wp.array(dtype=wp.vec4i), dm_inv: wp.array(dtype=wp.mat33),
                 vols: wp.array(dtype=float), mu: float, lam: float, grad: wp.array(dtype=wp.vec3)):
        ti = wp.tid()
        t = tets[ti]
        x0, x1, x2, x3 = x[t[0]], x[t[1]], x[t[2]], x[t[3]]
        ds = wp.mat33(x1[0] - x0[0], x2[0] - x0[0], x3[0] - x0[0], x1[1] - x0[1], x2[1] - x0[1], x3[1] - x0[1],
                      x1[2] - x0[2], x2[2] - x0[2], x3[2] - x0[2])
        F = ds * dm_inv[ti]
        J = wp.determinant(F)
        c0 = wp.vec3(F[0, 0], F[1, 0], F[2, 0])
        c1 = wp.vec3(F[0, 1], F[1, 1], F[2, 1])
        c2 = wp.vec3(F[0, 2], F[1, 2], F[2, 2])
        k0, k1, k2 = wp.cross(c1, c2), wp.cross(c2, c0), wp.cross(c0, c1)
        cof = wp.mat33(k0[0], k1[0], k2[0], k0[1], k1[1], k2[1], k0[2], k1[2], k2[2])
        H = vols[ti] * (mu * F + (lam * (J - 1.0) - mu) * cof) * wp.transpose(dm_inv[ti])
        g1 = wp.vec3(H[0, 0], H[1, 0], H[2, 0])
        g2 = wp.vec3(H[0, 1], H[1, 1], H[2, 1])
        g3 = wp.vec3(H[0, 2], H[1, 2], H[2, 2])
        wp.atomic_add(grad, t[0], -(g1 + g2 + g3))
        wp.atomic_add(grad, t[1], g1)
        wp.atomic_add(grad, t[2], g2)
        wp.atomic_add(grad, t[3], g3)

    @wp.kernel
    def relax_z(x: wp.array(dtype=wp.vec3), grad: wp.array(dtype=wp.vec3), step: float):
        i = wp.tid()
        x[i] = wp.vec3(x[i][0], x[i][1], x[i][2] - step * grad[i][2])

    preds, trial_ms = [], []
    n = s["n_xy"]
    for sp in specs:
        L, h, E, nu = sp["length_m"], sp["thickness_m"], f["params"][sp["material"]], 0.45
        mu, lam = E / (2.0 * (1.0 + nu)), E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        xs = np.linspace(-0.5 * L, 0.5 * L, n + 1)
        rest = np.array([[x, y, z] for z in (-0.5 * h, 0.5 * h) for y in xs for x in xs], dtype=np.float32)
        idx = lambda ix, iy, iz: (iz * (n + 1) + iy) * (n + 1) + ix
        tets = []
        for iy in range(n):
            for ix in range(n):
                v = [idx(ix + a, iy + b, c) for c in (0, 1) for b in (0, 1) for a in (0, 1)]
                v000, v100, v010, v110, v001, v101, v011, v111 = v
                tets += [[v000, v100, v110, v111], [v000, v100, v111, v101], [v000, v010, v111, v110],
                         [v000, v010, v011, v111], [v000, v001, v101, v111], [v000, v001, v111, v011]]
        tets_np = np.array(tets, dtype=np.int32)
        dms = [np.column_stack([rest[t[1]] - rest[t[0]], rest[t[2]] - rest[t[0]], rest[t[3]] - rest[t[0]]]) for t in tets_np]
        tets_wp = wp.array(tets_np, dtype=wp.vec4i, device="cuda")
        dminv_wp = wp.array(np.array([np.linalg.inv(d) for d in dms], dtype=np.float32), dtype=wp.mat33, device="cuda")
        vols_wp = wp.array(np.array([np.linalg.det(d) / 6.0 for d in dms], dtype=np.float32), dtype=float, device="cuda")
        grad_wp = wp.zeros(len(rest), dtype=wp.vec3, device="cuda")
        xmask, ymask = np.abs(rest[:, 0] - 0.5 * L) < 1e-5, np.abs(rest[:, 1] - 0.5 * L) < 1e-5
        step = 0.08 * h / max(lam + 2.0 * mu, 1e3)
        fx, fy = np.empty(len(sp["dx_m"])), np.empty(len(sp["dy_m"]))
        wp.synchronize()
        t0 = time.perf_counter()
        for k, (dx, dy) in enumerate(zip(sp["dx_m"], sp["dy_m"])):
            sx, sy = 1.0 + dx / L, 1.0 + dy / L
            pos = rest * np.array([sx, sy, 1.0 / max(sx * sy, 0.2)], dtype=np.float32)
            x_wp = wp.array(pos, dtype=wp.vec3, device="cuda")
            for _ in range(s["iters"]):
                grad_wp.zero_()
                wp.launch(snh_grad, dim=len(tets_np), inputs=[x_wp, tets_wp, dminv_wp, vols_wp, mu, lam, grad_wp], device="cuda")
                wp.launch(relax_z, dim=len(rest), inputs=[x_wp, grad_wp, step], device="cuda")
            grad_wp.zero_()
            wp.launch(snh_grad, dim=len(tets_np), inputs=[x_wp, tets_wp, dminv_wp, vols_wp, mu, lam, grad_wp], device="cuda")
            g = grad_wp.numpy()
            fx[k], fy[k] = float(g[xmask, 0].sum()), float(g[ymask, 1].sum())
        wp.synchronize()
        trial_ms.append((time.perf_counter() - t0) * 1e3)
        preds.append((fx, fy))
    return uc.elasto_scores(specs, preds, trial_ms)


EVAL = {"mit_push": push_isaac, "copper_rings": ring_isaac, "ur12e_gripper": gripper_isaac, "silicone_biaxial": biaxial_warp}
SPEED = {"mit_push": "ctrl_steps_per_s", "copper_rings": "ctrl_steps_per_s", "ur12e_gripper": "ctrl_steps_per_s",
         "silicone_biaxial": "points_per_s"}


def fit_default(name: str, train: list[dict], meta: dict) -> dict:
    run = lambda s, p: EVAL[name](train, meta, {"settings": s, "params": p})
    if name == "silicone_biaxial":
        by = {sp["material"]: sp for sp in train}
        fit = uc.elasto_fit_e(lambda m, e: EVAL[name]([by[m]], meta, {"settings": FEM_DEFAULT, "params": {m: e}})["score"], train)
        return {**fit, "settings": FEM_DEFAULT}
    if name == "mit_push":
        grid = ISAAC_PHYS_GRIDS[name]
        best = min((run(ISAAC_DEFAULT, {"mu_table": a, "mu_pusher": b})["score"], a, b) for a in grid["mu_table"] for b in grid["mu_pusher"])
        params = {"mu_table": best[1], "mu_pusher": best[2]}
        return {"settings": ISAAC_DEFAULT, "params": params, "train_score": best[0],
                "on_grid_edge": {k: params[k] in (grid[k][0], grid[k][-1]) for k in params}}
    if name == "ur12e_gripper":  # exhaustive grid: one simulation per (damp, lag) scores every stop
        grid = ISAAC_PHYS_GRIDS[name]
        best = None
        for damp in grid["damp"]:
            for lag in grid["lag"]:
                raw = gripper_isaac_raw(train, {"settings": ISAAC_DEFAULT, "params": {"damp": damp, "lag": lag}})
                for stop in grid["stop"]:
                    sc = gripper_score(train, raw, stop)["score"]
                    if best is None or sc < best[0]:
                        best = (sc, {"damp": damp, "stop": stop, "lag": lag})
        return {"settings": ISAAC_DEFAULT, "params": best[1], "train_score": best[0],
                "on_grid_edge": {k: v in (grid[k][0], grid[k][-1]) for k, v in best[1].items()}}
    fit = uc.fit_cd(lambda p: run(ISAAC_DEFAULT, p), ISAAC_PHYS_GRIDS[name], ISAAC_START[name], SPEED[name], rounds=1)
    fit["settings"] = ISAAC_DEFAULT
    return fit


def fit_tuned(name: str, train: list[dict], meta: dict, default: dict) -> dict:
    space = {"silicone_biaxial": FEM_TUNE_SPACE, "ur12e_gripper": GRIP_TUNE_SPACE}.get(name, ISAAC_TUNE_SPACE)
    s = dict(FEM_DEFAULT if name == "silicone_biaxial" else ISAAC_DEFAULT)
    params, best = default["params"], default["train_score"]
    tried = []
    for key, values in space.items():
        for v in values:
            cand = {**s, key: v}
            r = EVAL[name](train, meta, {"settings": cand, "params": params})
            tried.append({"fitted": {"settings": cand, "params": params}, "train_score": r["score"], SPEED[name]: r[SPEED[name]]})
            if r["score"] < best:
                s, best = cand, r["score"]
    return {"settings": s, "params": params, "train_score": best, "tried": tried,
            "note": "one coordinate-descent round over the solver settings; physical parameters from isaac_default"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("out")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--cases", default=",".join(EVAL))
    args = ap.parse_args()
    pack = load_pack(Path(args.pack), args.subset)
    out: dict = {"kit_boot_s": KIT_BOOT_S, "cases": {}}
    # The worker runs alone (exclusive) with every Kit thread on the same single core as the other simulators'
    # latency runs, so the test evaluation doubles as the latency measurement.
    all_cores = os.sched_getaffinity(0)
    pin_all_threads(latency_cores())
    for name in args.cases.split(","):
        data = pack[name]
        train = data["items"]["train"]
        res: dict = {}
        t0 = time.perf_counter()
        print(f"[isaac_worker] {name}: default fit", flush=True)
        fd = fit_default(name, train, data["meta"])
        print(f"[isaac_worker] {name}: tuned fit ({time.perf_counter() - t0:.0f} s so far)", flush=True)
        ft = fit_tuned(name, train, data["meta"], fd)
        for label, fitted in (("isaac_default", fd), ("isaac_tuned", ft)):
            r: dict = {"fitted": fitted, "fit_wall_s": time.perf_counter() - t0}
            for part in ("train", "test", "holdout"):
                if data["items"][part]:
                    m = EVAL[name](data["items"][part], data["meta"], fitted)
                    ms = np.asarray(m.pop("trial_ms"))
                    err = m.pop("trial_err")
                    r[part] = m
                    if part == "test":
                        r["test_trial_err"] = err
                        r["latency"] = {"part": "test", "n_trials": len(ms), "median_ms": float(np.median(ms)),
                                        "p90_ms": float(np.percentile(ms, 90)), SPEED[name]: m[SPEED[name]],
                                        "score": m["score"], "trial_ms": ms.tolist()}
            res[label] = r
        print(f"[isaac_worker] {name}: done in {time.perf_counter() - t0:.0f} s", flush=True)
        out["cases"][name] = res
    pin_all_threads(all_cores)
    out["batched_gpu"] = bench_batched_physx_gpu()
    Path(args.out).write_text(json.dumps(uc_json(out)))
    print(f"[isaac_worker] wrote {args.out}", flush=True)


def bench_batched_physx_gpu(n_envs: int = 1024, n_steps: int = 200) -> dict:
    """PhysX 5 GPU: n_envs free boxes resting on a plane (a different scene from the CPU push batch)."""
    omni.usd.get_context().new_stage()
    world = World(stage_units_in_meters=1.0, physics_dt=0.005, rendering_dt=0.005, backend="torch", device="cuda:0")
    world.scene.add_default_ground_plane()
    grid = int(math.ceil(math.sqrt(n_envs)))
    for i in range(n_envs):
        world.scene.add(DynamicCuboid(prim_path=f"/World/B_{i}", name=f"b_{i}",
                                      position=np.array([(i % grid) * 0.25, (i // grid) * 0.25, 0.02]),
                                      scale=np.array([0.09, 0.09, 0.013]), mass=0.837))
    world.reset()
    for _ in range(5):
        world.step(render=False)
    t0 = time.perf_counter()
    for _ in range(n_steps):
        world.step(render=False)
    wall = time.perf_counter() - t0
    world.clear_instance()
    return {"backend": "PhysX 5 GPU (Isaac Sim 6.2)", "scene": f"{n_envs} free boxes on a plane", "n_envs": n_envs,
            "n_steps": n_steps, "wall_s": wall, "env_steps_per_sec": n_envs * n_steps / wall}


if __name__ == "__main__":
    main()
    sim_app.close()
