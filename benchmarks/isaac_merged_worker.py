"""Headless NVIDIA Isaac Sim 6.2 (PhysX 5) evaluation server for UltiBench. benchmarks/isaac_merged.py starts several
of these (Kit owns each process and its shutdown hooks) and sends them jobs over a local socket.

    python isaac_merged_worker.py SOCKET PACK SUBSET        (SUBSET 0 = every item)
    python isaac_merged_worker.py leaning N_ENVS CONTROL_STEPS cpu|cuda:0    (the speed pass of a10g_throughput.py:
                                                            one batch, printed as one line `ISAAC_JSON:{...}`)

Each job evaluates one fitted setting on one split part of one case, on the same pack and with the same metric
functions (ultibench_cases) as every other simulator. An exception ends the process: the caller reports it.

Isaac's models, case by case:
  mit_push          a box on a table pushed by a 1000 kg cylinder whose velocity is set to follow the recorded tip
                    path (a rigid pusher with a true contact velocity). Friction: the table and the pusher carry the
                    fitted values with PhysX combine mode "max" and the box carries 0, so each pair gets exactly
                    its fitted coefficient (the MuJoCo side uses explicit pairs for the same reason).
  copper_rings      a sphere probe under the fitted impedance in the SAME chamfered bore as MuJoCo: the 48 convex
                    sector prisms of ultibench_cases.ring_hole_xml as PhysX convex hulls.
  ur12e_gripper     the 2F-140 linkage built from the cell's 2f140.xml (the file MuJoCo loads), read through MuJoCo's
                    compiler: every body, hinge, limit, armature, spring and damper, the two loop-closing connects
                    (spherical joints outside the articulation), the joint couplings (PhysX mimic joints), the pad
                    boxes, and the tendon position drive with its force clamp applied as joint efforts every physics
                    step. Link collision meshes other than the pads are left out (the pads meet first).
  silicone_biaxial  a hand-written Warp Neo-Hookean relaxation (NOT a PhysX solver; unchanged from v0.3).
  peg_hex_real      the socket and tool collision meshes of the pack's MuJoCo model as PhysX convex hulls. The
                    fitted damper F = c v (c dt / m = 62 at 2 ms, far outside what PhysX's own damping can
                    integrate) is integrated implicitly around the contact solve: the PhysX body carries the
                    effective inertia M + dt D about the tool origin and its velocity is set to
                    (M + dt D)^-1 (M u + dt Q) before every step, which is MuJoCo's implicit-damping Euler
                    step without the gyroscopic term. Contact force = effective mass x velocity change / dt.
  leaning_bolt      the cell's M24x70 bolt as one body: the hex head (convex hull of its 12 corners) and the shank
                    cylinder, on a table box against a wall box, friction 1.2 everywhere.
Gaps: mit_push reports the geometric pusher to box gap at control steps (counted when under 0.1 mm), leaning_bolt
the geometric gap of the bolt's surface samples to the table and the wall; copper_rings and peg_hex_real report
none (PhysX contact separations are not read).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultibench_merged import load_pack  # noqa: E402
import ultibench_cases as uc  # noqa: E402

t_boot0 = time.perf_counter()
from isaacsim import SimulationApp  # noqa: E402

sim_app = SimulationApp({"headless": True, "hide_ui": True, "extra_args": ["--/app/renderer/enabled=false"]})
KIT_BOOT_S = time.perf_counter() - t_boot0

import carb  # noqa: E402
import omni.physx  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.api.materials import PhysicsMaterial  # noqa: E402
from isaacsim.core.api.objects import DynamicCuboid, DynamicCylinder, DynamicSphere, FixedCuboid  # noqa: E402
from isaacsim.core.prims import RigidPrim, SingleArticulation, SingleRigidPrim  # noqa: E402

print(f"[isaac_worker] Kit + PhysX 5 ready in {KIT_BOOT_S:.2f}s", flush=True)

# Stepping harness, measured on the A10G container (one box on a table, microseconds per 2 ms step): World.step
# 800 to 2250; without the per-step USD write-back 510; PhysX on the calling thread (no worker threads) 230;
# simulate + fetch_results called directly 115. Poses and velocities are read through the physics tensors, so
# none of this changes the physics. The GPU batch at the end keeps World.step, and the leaning-bolt speed pass
# runs Kit as it boots (none of these settings), as its results were measured.
LEANING = sys.argv[1] == "leaning"
_settings = carb.settings.get_settings()
if not LEANING:
    _settings.set("/physics/updateToUsd", False)
    _settings.set("/physics/updateVelocitiesToUsd", False)
    _settings.set("/persistent/physics/numThreads", 0)
PHYSX = omni.physx.get_physx_simulation_interface()


def physx_step(dt: float) -> None:
    PHYSX.simulate(dt, 0.0)
    PHYSX.fetch_results()


PUSH_GAP_CONTACT = 1e-4  # a pusher to box gap under 0.1 mm counts as contact


def pin_all_threads(cores: set[int]) -> None:
    for tid in os.listdir("/proc/self/task"):
        os.sched_setaffinity(int(tid), cores)


# ----------------------------------------------------------------------------------------------------------
# Scene helpers
# ----------------------------------------------------------------------------------------------------------
def new_world(s: dict, gravity: bool = True) -> tuple[World, object]:
    omni.usd.get_context().new_stage()
    world = World(stage_units_in_meters=1.0, physics_dt=s["timestep"], rendering_dt=s["timestep"])
    stage = omni.usd.get_context().get_stage()
    scene_prim = stage.GetPrimAtPath("/physicsScene")
    assert scene_prim.IsValid(), "no /physicsScene prim"
    if not gravity:
        UsdPhysics.Scene(scene_prim).CreateGravityMagnitudeAttr(0.0)
    if s["solver"] is not None:
        PhysxSchema.PhysxSceneAPI.Apply(scene_prim).CreateSolverTypeAttr(s["solver"])
    return world, stage


def apply_settings(stage: object, s: dict) -> None:
    """Solver iterations on every rigid body and articulation, contact / rest offsets on every collider.
    None leaves the attribute unauthored (Isaac Sim's own default)."""
    for prim in stage.Traverse():
        for has, api in ((UsdPhysics.RigidBodyAPI, PhysxSchema.PhysxRigidBodyAPI),
                         (UsdPhysics.ArticulationRootAPI, PhysxSchema.PhysxArticulationAPI)):
            if prim.HasAPI(has):
                a = api.Apply(prim)
                if s["pos_iters"] is not None:
                    a.CreateSolverPositionIterationCountAttr(s["pos_iters"])
                if s["vel_iters"] is not None:
                    a.CreateSolverVelocityIterationCountAttr(s["vel_iters"])
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            a = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            if s["contact_offset"] is not None:
                a.CreateContactOffsetAttr(s["contact_offset"])
            if s["rest_offset"] is not None:
                a.CreateRestOffsetAttr(s["rest_offset"])


def material(path: str, mu: float, combine: str | None = None) -> PhysicsMaterial:
    mat = PhysicsMaterial(prim_path=path, static_friction=mu, dynamic_friction=mu, restitution=0.0)
    if combine is not None:
        PhysxSchema.PhysxMaterialAPI.Apply(mat.prim).CreateFrictionCombineModeAttr(combine)
    return mat


def bind_material(prim: object, mat: PhysicsMaterial) -> None:
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(UsdShade.Material(mat.prim), UsdShade.Tokens.weakerThanDescendants, "physics")


def place(prim: object, pos: np.ndarray, quat_wxyz: np.ndarray, scale: np.ndarray | None = None) -> None:
    x = UsdGeom.Xformable(prim)
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    w, qx, qy, qz = map(float, quat_wxyz)
    x.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, qx, qy, qz))
    if scale is not None:
        x.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, scale)))


def quat_to_mat(quat_wxyz: np.ndarray) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(quat_wxyz, dtype=np.float64))
    return m.reshape(3, 3)


def mat_to_quat(rot: np.ndarray) -> np.ndarray:
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(rot, dtype=np.float64).ravel())
    return q


def body_prim(stage: object, path: str, pos: np.ndarray, quat_wxyz: np.ndarray, mass: float, com: np.ndarray,
              inertia_diag: np.ndarray, principal_wxyz: np.ndarray) -> object:
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    place(prim, pos, quat_wxyz)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(float(mass))
    m.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia_diag)))
    w, x, y, z = map(float, principal_wxyz)
    m.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
    return prim


def add_mj_geom(stage: object, path: str, model: mujoco.MjModel, g: int, mat: PhysicsMaterial) -> None:
    """One MuJoCo collision geom as a PhysX collider under `path`'s parent, in the frame of the geom's body
    (the world for static geoms). Meshes become convex hulls of the compiled mesh vertices (MuJoCo collides
    with the same hull)."""
    gtype, pos, quat, size = model.geom_type[g], model.geom_pos[g], model.geom_quat[g], model.geom_size[g]
    if gtype == mujoco.mjtGeom.mjGEOM_MESH:
        did = model.geom_dataid[g]
        verts = model.mesh_vert[model.mesh_vertadr[did]:model.mesh_vertadr[did] + model.mesh_vertnum[did]]
        faces = model.mesh_face[model.mesh_faceadr[did]:model.mesh_faceadr[did] + model.mesh_facenum[did]]
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([Gf.Vec3f(*map(float, v)) for v in verts @ quat_to_mat(quat).T + pos])
        mesh.CreateFaceVertexCountsAttr([3] * len(faces))
        mesh.CreateFaceVertexIndicesAttr([int(i) for i in faces.ravel()])
        prim = mesh.GetPrim()
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    elif gtype == mujoco.mjtGeom.mjGEOM_BOX:
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.0)
        prim = cube.GetPrim()
        place(prim, pos, quat, 2.0 * size)
    elif gtype == mujoco.mjtGeom.mjGEOM_CYLINDER:
        cyl = UsdGeom.Cylinder.Define(stage, path)
        cyl.CreateAxisAttr("Z")
        cyl.CreateRadiusAttr(float(size[0]))
        cyl.CreateHeightAttr(float(2.0 * size[1]))
        prim = cyl.GetPrim()
        place(prim, pos, quat)
    else:
        raise ValueError(f"geom type {gtype} of {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)} has no PhysX collider here")
    UsdPhysics.CollisionAPI.Apply(prim)
    bind_material(prim, mat)


def rigid(world: World, path: str, name: str) -> SingleRigidPrim:
    return world.scene.add(SingleRigidPrim(prim_path=path, name=name))


# ----------------------------------------------------------------------------------------------------------
# mit_push
# ----------------------------------------------------------------------------------------------------------
def push_gap(tip: np.ndarray, box_xy: np.ndarray, yaw: float) -> float:
    """Signed distance from the pusher cylinder to the box, in the table plane."""
    c, s = math.cos(yaw), math.sin(yaw)
    d = tip - box_xy
    q = np.abs(np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])) - uc.PUSH_HALF
    return float(np.linalg.norm(np.maximum(q, 0.0)) + min(max(q[0], q[1]), 0.0)) - uc.PUSH_RADIUS


def push_isaac(trials: list[dict], meta: dict, f: dict) -> dict:
    s, p = f["settings"], f["params"]
    dt = s["timestep"]
    world, stage = new_world(s)
    mat_table = material("/World/MatTable", p["mu_table"], "max")
    mat_push = material("/World/MatPush", p["mu_pusher"], "max")
    mat_box = material("/World/MatBox", 0.0)
    world.scene.add(FixedCuboid(prim_path="/World/Table", name="table", position=np.array([0.0, 0.0, -0.05]),
                                scale=np.array([4.0, 4.0, 0.1]), physics_material=mat_table))
    rect = world.scene.add(DynamicCuboid(prim_path="/World/Rect1", name="rect1", position=np.array([0.0, 0.0, uc.PUSH_HALF_Z]),
                                         scale=np.array([2 * uc.PUSH_HALF, 2 * uc.PUSH_HALF, 2 * uc.PUSH_HALF_Z]),
                                         mass=uc.PUSH_MASS, physics_material=mat_box))
    z_push = 0.016  # 1 mm above the table: the pusher only touches the box
    pusher = world.scene.add(DynamicCylinder(prim_path="/World/Pusher", name="pusher", position=np.array([0.0, 0.3, z_push]),
                                             radius=uc.PUSH_RADIUS, height=0.030, mass=1000.0, physics_material=mat_push))
    pusher_api = PhysxSchema.PhysxRigidBodyAPI.Apply(pusher.prim)
    pusher_api.CreateDisableGravityAttr(True)
    pusher_api.CreateSleepThresholdAttr(0.0)  # velocity-driven every step: never asleep
    apply_settings(stage, s)
    world.reset()
    finals, gaps, trial_ms = [], [], []
    upright = np.array([1.0, 0.0, 0.0, 0.0])
    for tr in trials:
        ox, oy, oth = tr["obj_init"]
        tips = tr["tip_xy"]
        sub = max(1, round(tr["dt"] / dt))
        t0 = time.perf_counter()
        rect.set_world_pose(position=np.array([ox, oy, uc.PUSH_HALF_Z]),
                            orientation=np.array([math.cos(oth / 2.0), 0.0, 0.0, math.sin(oth / 2.0)]))
        rect.set_linear_velocity(np.zeros(3))
        rect.set_angular_velocity(np.zeros(3))
        pusher.set_world_pose(position=np.array([tips[0][0], tips[0][1], z_push]), orientation=upright)
        for k in range(1, len(tips)):
            at = pusher.get_world_pose()[0]
            v = (np.array([tips[k][0], tips[k][1], z_push]) - at) / (sub * dt)
            pusher.set_angular_velocity(np.zeros(3))
            for _ in range(sub):
                pusher.set_linear_velocity(v)
                physx_step(dt)
            pos, quat = rect.get_world_pose()
            gap = push_gap(tips[k], np.asarray(pos[:2], dtype=float), 2.0 * math.atan2(float(quat[3]), float(quat[0])))
            if gap < PUSH_GAP_CONTACT:
                gaps.append(gap)
        trial_ms.append((time.perf_counter() - t0) * 1e3)
        pos, quat = rect.get_world_pose()
        finals.append((float(pos[0]), float(pos[1]), 2.0 * math.atan2(float(quat[3]), float(quat[0]))))
    world.clear_instance()
    out = uc.push_errors(trials, finals)
    out.update(uc.gap_stats(gaps))
    out["trial_ms"] = trial_ms
    out["ctrl_steps_per_s"] = sum(len(t["tip_xy"]) - 1 for t in trials) / (sum(trial_ms) * 1e-3)
    return out


# ----------------------------------------------------------------------------------------------------------
# copper_rings
# ----------------------------------------------------------------------------------------------------------
def ring_isaac(eps: list[dict], meta: dict, f: dict) -> dict:
    s, p = f["settings"], f["params"]
    dt = s["timestep"]
    world, stage = new_world(s, gravity=False)
    mat = material("/World/MatHole", p["mu"])
    meshes, geoms = uc.ring_hole_xml(p)
    hole = mujoco.MjModel.from_xml_string(f"<mujoco><asset>{meshes}</asset><worldbody>{geoms}</worldbody></mujoco>")
    UsdGeom.Xform.Define(stage, "/World/Hole")
    for g in range(hole.ngeom):
        add_mj_geom(stage, f"/World/Hole/g{g}", hole, g, mat)
    ring = world.scene.add(DynamicSphere(prim_path="/World/Ring", name="ring", position=np.array([0.0, 0.0, 0.03]),
                                         radius=uc.RING_PROBE_R, mass=0.5, physics_material=mat))
    PhysxSchema.PhysxRigidBodyAPI.Apply(ring.prim).CreateSleepThresholdAttr(0.0)  # velocity-driven: never asleep
    apply_settings(stage, s)
    world.reset()
    kp = np.array([p["kp_xy"], p["kp_xy"], p["kp_z"]])
    preds, trial_ms = [], []
    for ep in eps:
        sub = max(1, round(ep["dt"] / dt))
        t0 = time.perf_counter()
        ring.set_world_pose(position=ep["x_real"][0], orientation=np.array([1.0, 0.0, 0.0, 0.0]))
        vel = np.zeros(3)
        x = np.empty_like(ep["x_real"])
        fz = np.empty(len(ep["x_ref"]))
        for k, xr in enumerate(ep["x_ref"]):
            acc = 0.0
            for _ in range(sub):
                pos = np.asarray(ring.get_world_pose()[0], dtype=float)
                v_next = vel + ((kp * (xr - pos) - p["kd"] * vel) / 0.5) * dt  # impedance as a velocity update
                ring.set_linear_velocity(v_next)
                physx_step(dt)
                vel = np.asarray(ring.get_linear_velocity(), dtype=float)
                acc += 0.5 * (vel[2] - v_next[2]) / dt  # contact fz
            x[k] = ring.get_world_pose()[0]
            fz[k] = acc / sub
        trial_ms.append((time.perf_counter() - t0) * 1e3)
        preds.append((x, fz))
    world.clear_instance()
    return uc.ring_scores(eps, preds, trial_ms, [float("nan")])


# ----------------------------------------------------------------------------------------------------------
# ur12e_gripper: the 2F-140 linkage of the cell's 2f140.xml
# ----------------------------------------------------------------------------------------------------------
GRIP_ROOT = "/World/G"
GRIP_SETTLE_S = 0.5  # hold the first recorded opening before the replay (not timed)


def build_gripper(stage: object, model: mujoco.MjModel) -> None:
    """Every body of the MJCF as a rigid link at its qpos0 pose, hinges with their limits, armature, springs and
    dampers, welded bodies as fixed joints, connects as spherical joints outside the articulation, joint
    equalities as mimic joints, pad boxes as colliders. The tendon's damping is spread on its joints
    (coef^2 x damping each, exact while the two drivers move together, which the mimic joint enforces)."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    name = lambda b: model.body(b).name
    UsdGeom.Xform.Define(stage, GRIP_ROOT)
    UsdGeom.Scope.Define(stage, f"{GRIP_ROOT}/joints")
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(GRIP_ROOT))
    art_api = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(GRIP_ROOT))
    art_api.CreateEnabledSelfCollisionsAttr(True)  # the two pads meet
    art_api.CreateSleepThresholdAttr(0.0)  # driven by joint efforts every step: never asleep
    for b in range(1, model.nbody):
        body_prim(stage, f"{GRIP_ROOT}/{name(b)}", data.xpos[b], data.xquat[b], model.body_mass[b], model.body_ipos[b],
                  model.body_inertia[b], model.body_iquat[b])
    pad_mat = material("/World/MatPad", float(model.geom_friction[model.geom("right_pad1").id, 0]))
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX and model.geom_contype[g]:
            add_mj_geom(stage, f"{GRIP_ROOT}/{name(model.geom_bodyid[g])}/{model.geom(g).name}", model, g, pad_mat)

    def frames(joint: object, parent: int, child: int, pos0: np.ndarray, quat0: np.ndarray, pos1: np.ndarray) -> None:
        if parent > 0:
            joint.CreateBody0Rel().SetTargets([f"{GRIP_ROOT}/{name(parent)}"])
        joint.CreateBody1Rel().SetTargets([f"{GRIP_ROOT}/{name(child)}"])
        joint.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, pos0)))
        joint.CreateLocalRot0Attr().Set(Gf.Quatf(float(quat0[0]), *map(float, quat0[1:])))
        joint.CreateLocalPos1Attr().Set(Gf.Vec3f(*map(float, pos1)))
        joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, 0.0, 0.0, 0.0))

    tendon_damp = np.zeros(model.nv)
    for t in range(model.ntendon):
        for w in range(model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t]):
            assert model.wrap_type[w] == mujoco.mjtWrap.mjWRAP_JOINT, "only fixed tendons are converted"
            tendon_damp[model.jnt_dofadr[model.wrap_objid[w]]] += abs(model.wrap_prm[w]) * model.tendon_damping[t] * abs(
                sum(model.wrap_prm[model.tendon_adr[t]:model.tendon_adr[t] + model.tendon_num[t]]))
    for b in range(1, model.nbody):
        parent = int(model.body_parentid[b])
        if model.body_jntnum[b] == 0:
            frames(UsdPhysics.FixedJoint.Define(stage, f"{GRIP_ROOT}/joints/weld_{name(b)}"), parent, b,
                   model.body_pos[b], model.body_quat[b], np.zeros(3))
            continue
        j = int(model.body_jntadr[b])
        assert model.body_jntnum[b] == 1 and model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
        assert np.allclose(model.jnt_axis[j], [1.0, 0.0, 0.0]), "hinge axes are expected along the body x axis"
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{GRIP_ROOT}/joints/{model.joint(j).name}")
        joint.CreateAxisAttr("X")
        frames(joint, parent, b, model.body_pos[b] + quat_to_mat(model.body_quat[b]) @ model.jnt_pos[j], model.body_quat[b],
               model.jnt_pos[j])
        joint.CreateLowerLimitAttr(math.degrees(model.jnt_range[j, 0]))
        joint.CreateUpperLimitAttr(math.degrees(model.jnt_range[j, 1]))
        dof = int(model.jnt_dofadr[j])
        PhysxSchema.PhysxJointAPI.Apply(joint.GetPrim()).CreateArmatureAttr(float(model.dof_armature[dof]))
        # Passive spring and damper as an unclamped drive around 0 (USD angular drives are per degree); the
        # spring's constant torque stiffness x springref is added to the joint efforts in gripper_isaac_raw.
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(math.radians(float(model.jnt_stiffness[j])))
        drive.CreateDampingAttr(math.radians(float(model.dof_damping[dof] + tendon_damp[dof])))
        drive.CreateTargetPositionAttr(0.0)
    for e in range(model.neq):
        d = model.eq_data[e]
        if model.eq_type[e] == mujoco.mjtEq.mjEQ_CONNECT:
            b1, b2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
            loop = UsdPhysics.SphericalJoint.Define(stage, f"{GRIP_ROOT}/joints/connect_{name(b1)}")
            loop.CreateBody0Rel().SetTargets([f"{GRIP_ROOT}/{name(b1)}"])
            loop.CreateBody1Rel().SetTargets([f"{GRIP_ROOT}/{name(b2)}"])
            loop.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, d[0:3])))
            loop.CreateLocalPos1Attr().Set(Gf.Vec3f(*map(float, d[3:6])))
            loop.CreateExcludeFromArticulationAttr(True)
        elif model.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            # MuJoCo: q1 = c0 + c1 q2; PhysX mimic joint: q1 + gearing q2 + offset = 0 (angles in degrees)
            assert np.allclose(d[2:5], 0.0), "only linear joint couplings are converted"
            j1, j2 = model.joint(int(model.eq_obj1id[e])).name, model.joint(int(model.eq_obj2id[e])).name
            mimic = PhysxSchema.PhysxMimicJointAPI.Apply(stage.GetPrimAtPath(f"{GRIP_ROOT}/joints/{j1}"), "rotX")
            mimic.CreateReferenceJointRel().SetTargets([f"{GRIP_ROOT}/joints/{j2}"])
            mimic.CreateReferenceJointAxisAttr("rotX")
            mimic.CreateGearingAttr(float(-d[1]))
            mimic.CreateOffsetAttr(math.degrees(float(-d[0])))
        else:
            raise ValueError(f"equality type {model.eq_type[e]} is not converted")


def gripper_isaac_raw(eps: list[dict], f: dict) -> tuple[list[np.ndarray], list[float]]:
    """Unclamped openings per episode (the part stop is applied afterwards, so one simulation scores every stop)."""
    s = f["settings"]
    dt = s["timestep"]
    model = mujoco.MjModel.from_xml_path(str(uc.gripper_xml_path()))
    assert model.nu == 1 and model.ntendon == 1, "one tendon actuator expected"
    world, stage = new_world(s, gravity=False)  # every link has gravcomp = 1 in the MJCF
    build_gripper(stage, model)
    art = world.scene.add(SingleArticulation(prim_path=GRIP_ROOT, name="gripper"))
    apply_settings(stage, s)
    world.reset()
    wraps = range(model.tendon_adr[0], model.tendon_adr[0] + model.tendon_num[0])
    dofs = [art.get_dof_index(model.joint(int(model.wrap_objid[w])).name) for w in wraps]
    coef = np.array([model.wrap_prm[w] for w in wraps])
    gain, bias, frange = model.actuator_gainprm[0, 0], model.actuator_biasprm[0, 1], model.actuator_forcerange[0]
    ctrl_max = model.actuator_ctrlrange[0, 1]
    closed = ctrl_max * gain / -bias  # tendon length at full close (0.8)
    spring = np.zeros(art.num_dof)  # constant part of each joint spring: stiffness x springref
    for j in range(model.njnt):
        spring[art.get_dof_index(model.joint(j).name)] = model.jnt_stiffness[j] * model.qpos_spring[model.jnt_qposadr[j]]

    def advance(ctrl: float, n: int) -> float:
        for _ in range(n):
            length = float(coef @ np.asarray(art.get_joint_positions(), dtype=float)[dofs])
            efforts = spring.copy()
            efforts[dofs] += coef * float(np.clip(gain * ctrl + bias * length, frange[0], frange[1]))
            art.set_joint_efforts(efforts)
            physx_step(dt)
        return float(coef @ np.asarray(art.get_joint_positions(), dtype=float)[dofs])

    ctrl_of = lambda opening: ctrl_max * min(1.0, max(0.0, 1.0 - float(opening)))
    preds, trial_ms = [], []
    for ep in eps:
        sub = max(1, round(ep["dt"] / dt))
        art.set_joint_positions(np.zeros(art.num_dof))
        art.set_joint_velocities(np.zeros(art.num_dof))
        advance(ctrl_of(ep["meas"][0]), round(GRIP_SETTLE_S / dt))
        t0 = time.perf_counter()
        pr = np.empty(len(ep["cmds"]))
        for k, c in enumerate(ep["cmds"]):
            pr[k] = min(1.0, 1.0 - advance(ctrl_of(c), sub) / closed)
        trial_ms.append((time.perf_counter() - t0) * 1e3)
        preds.append(pr)
    world.clear_instance()
    return preds, trial_ms


def gripper_score(eps: list[dict], raw: tuple[list[np.ndarray], list[float]], stop: float) -> dict:
    return uc.grip_scores(eps, [np.maximum(stop, pr) for pr in raw[0]], raw[1])


# ----------------------------------------------------------------------------------------------------------
# silicone_biaxial (Warp, not PhysX)
# ----------------------------------------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------------------------------------
# peg_hex_real
# ----------------------------------------------------------------------------------------------------------
def cross_mat(r: np.ndarray) -> np.ndarray:
    return np.array([[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]])


def peg_isaac(items: list[dict], meta: dict, f: dict) -> dict:
    s, mu = f["settings"], f["params"]["mu"]
    dt, damp = s["timestep"], meta["damping"]
    c_lin, c_ang = damp["c_lin"], damp["c_ang"]
    sub = max(1, round(damp["record_dt"] / dt))
    rows: list[dict] = []
    for split in sorted({it["split"] for it in items}):
        xml, assets = uc.peg_xml(meta["models"][split], damp, uc.MJ_DEFAULT, mu)  # geometry and inertia only
        model = mujoco.MjModel.from_xml_string(xml, assets)
        m, r = float(model.body_mass[1]), model.body_ipos[1].copy()
        assert np.allclose(model.body_iquat[1], [1.0, 0.0, 0.0, 0.0]), "tool inertia frame is expected axis-aligned"
        inertia_o = np.diag(model.body_inertia[1]) + m * (r @ r * np.eye(3) - np.outer(r, r))  # about the tool origin
        # PhysX body = effective inertia M + dt D about the tool origin: mass, centre of mass and inertia below
        m_p = m + c_lin * dt
        r_p = m * r / m_p
        inertia_p = inertia_o + c_ang * dt * np.eye(3) - m_p * (r_p @ r_p * np.eye(3) - np.outer(r_p, r_p))
        assert np.allclose(inertia_p, np.diag(np.diag(inertia_p)), atol=1e-12), "effective inertia is expected diagonal"
        world, stage = new_world(s, gravity=False)
        mat = material("/World/MatPeg", mu)
        UsdGeom.Xform.Define(stage, "/World/Static")
        for g in range(model.ngeom):
            if not model.geom_contype[g] or model.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE:
                continue  # the floor plane is 0.8 m under the socket
            if model.geom_bodyid[g] == 0:
                add_mj_geom(stage, f"/World/Static/g{g}", model, g, mat)
        body_prim(stage, "/World/Peg", model.body_pos[1], np.array([1.0, 0.0, 0.0, 0.0]), m_p, r_p, np.diag(inertia_p),
                  np.array([1.0, 0.0, 0.0, 0.0]))
        for g in range(model.ngeom):
            if model.geom_contype[g] and model.geom_bodyid[g] == 1:
                add_mj_geom(stage, f"/World/Peg/g{g}", model, g, mat)
        PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath("/World/Peg")).CreateSleepThresholdAttr(0.0)  # driven
        peg = rigid(world, "/World/Peg", "peg")
        apply_settings(stage, s)
        world.reset()
        for e in (it for it in items if it["split"] == split):
            for t0 in uc.peg_windows(e):
                t_start = time.perf_counter()
                quat = e["qpos"][t0, 3:7]
                v_o, w = e["qvel"][t0, :3].copy(), e["qvel"][t0, 3:6].copy()
                peg.set_world_pose(position=e["qpos"][t0, :3], orientation=quat)
                f_sim = np.zeros((uc.PEG_H, 3))
                for k in range(uc.PEG_H):
                    wrench = e["ft"][t0 + k + uc.PEG_FT_OFFSET]
                    acc = np.zeros(3)
                    for _ in range(sub):
                        rot = quat_to_mat(quat)
                        rw, rpw = rot @ r, rot @ r_p
                        cx = cross_mat(rw)
                        mass = np.block([[m * np.eye(3), -m * cx], [m * cx, rot @ inertia_o @ rot.T]])
                        q_ext = np.concatenate([wrench[:3], wrench[3:] + np.cross(rw, wrench[:3])])
                        u = np.linalg.solve(mass + dt * np.diag([c_lin] * 3 + [c_ang] * 3),
                                            mass @ np.concatenate([v_o, w]) + dt * q_ext)
                        v_set = u[:3] + np.cross(u[3:], rpw)  # PhysX linear velocity is the centre of mass's
                        peg.set_linear_velocity(v_set)
                        peg.set_angular_velocity(u[3:])
                        physx_step(dt)
                        v_cp = np.asarray(peg.get_linear_velocity(), dtype=float)
                        w = np.asarray(peg.get_angular_velocity(), dtype=float)
                        pos, quat = (np.asarray(a, dtype=float) for a in peg.get_world_pose())
                        v_o = v_cp - np.cross(w, quat_to_mat(quat) @ r_p)
                        acc += m_p * (v_cp - v_set) / dt
                    f_sim[k] = acc / sub
                wall_ms = (time.perf_counter() - t_start) * 1e3
                rows.append({"pos_err_mm": float(np.linalg.norm(pos - e["qpos"][t0 + uc.PEG_H, :3])) * 1e3,
                             "rot_err_deg": uc.quat_angle_deg(quat, e["qpos"][t0 + uc.PEG_H, 3:7]), "f_sim": f_sim,
                             "f_meas": e["wrench"][t0 + 1:t0 + uc.PEG_H + 1], "skipped": False, "key": (e["id"], t0),
                             "wall_ms": wall_ms})
        world.clear_instance()
    return uc.peg_metrics(rows, [])


# ----------------------------------------------------------------------------------------------------------
# leaning_bolt
# ----------------------------------------------------------------------------------------------------------
def bolt_isaac_one(s: dict, b: dict, lean_over_deg: float) -> dict:
    dt = s["timestep"]
    origin, rot = uc.bolt_pose(b, lean_over_deg)
    model = mujoco.MjModel.from_xml_string(uc.bolt_xml(uc.MJ_DEFAULT, b, origin, rot))  # geometry only
    world, stage = new_world(s)
    mat = material("/World/MatBolt", uc.BOLT_MU)
    world.scene.add(FixedCuboid(prim_path="/World/Table", name="table", position=np.array([0.0, 0.0, -0.05]),
                                scale=np.array([2.0, 2.0, 0.1]), physics_material=mat))
    UsdGeom.Xform.Define(stage, "/World/Static")
    add_mj_geom(stage, "/World/Static/wall", model, model.geom("wall").id, mat)
    I = b["inertia"]
    evals, evecs = np.linalg.eigh(np.array([[I[0], I[3], I[4]], [I[3], I[1], I[5]], [I[4], I[5], I[2]]]))
    if np.linalg.det(evecs) < 0:
        evecs[:, 0] = -evecs[:, 0]
    body_prim(stage, "/World/Bolt", origin, mat_to_quat(rot), b["mass"], b["com"], evals, mat_to_quat(evecs))
    for gname in ("head", "shank"):
        add_mj_geom(stage, f"/World/Bolt/{gname}", model, model.geom(gname).id, mat)
    bolt = rigid(world, "/World/Bolt", "bolt")
    apply_settings(stage, s)
    world.reset()
    pts = uc.bolt_samples(b)
    tip = np.array([b["shank"]["pos"][0] - b["shank"]["half_height"], 0.0, 0.0])

    def state() -> tuple[np.ndarray, np.ndarray]:
        pos, quat = bolt.get_world_pose()
        return np.asarray(pos, dtype=float), quat_to_mat(np.asarray(quat, dtype=float))

    t0 = time.perf_counter()
    for _ in range(round(uc.BOLT_SETTLE_S / dt)):
        physx_step(dt)
    p0, r0 = state()
    min_gap = float("inf")
    for _ in range(round(uc.BOLT_IDLE_S / dt)):
        physx_step(dt)
        p1, r1 = state()
        w = p1 + pts @ r1.T
        min_gap = min(min_gap, float(w[:, 2].min()), float(w[:, 0].min()))
    wall_ms = (time.perf_counter() - t0) * 1e3
    world.clear_instance()
    return {"drift_deg": abs(uc.bolt_tilt_deg(r1) - uc.bolt_tilt_deg(r0)),
            "tip_slide_mm": float(np.linalg.norm((p1 + r1 @ tip) - (p0 + r0 @ tip))) * 1e3,
            "min_gap_mm": min_gap * 1e3, "rest_gap_table_mm": float(w[:, 2].min()) * 1e3,
            "rest_gap_wall_mm": float(w[:, 0].min()) * 1e3, "wall_ms": wall_ms}


def bolt_isaac(items: list[dict], meta: dict, f: dict) -> dict:
    return uc.bolt_aggregate([bolt_isaac_one(f["settings"], meta["bolt"], it["lean_deg"]) for it in items])


EVAL = {"mit_push": push_isaac, "copper_rings": ring_isaac, "silicone_biaxial": biaxial_warp, "peg_hex_real": peg_isaac,
        "leaning_bolt": bolt_isaac}


def bench_batched_physx_gpu(n_envs: int = 1024, n_steps: int = 200) -> dict:
    """PhysX 5 GPU: n_envs free boxes resting on a plane (a different scene from the CPU push batch)."""
    _settings.set("/persistent/physics/numThreads", 8)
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


def leaning_batch(n_envs: int, steps: int, device: str) -> dict:
    """Leaning-bolt speed pass. Per environment (0.5 m apart): a fixed wall box and a 35 g cylinder (radius 18 mm,
    length 70 mm, the bolt's head radius and length) leaning on it 8 +- 3 deg past tip-over, friction 0.55 static
    / 0.40 dynamic, 5 ms physics steps, 10 per 50 ms control step, as benchmarks/mujoco_batch_physics.py. Poses
    are read through one RigidPrim view; on cuda:0 it returns CUDA tensors, copied to the host before numpy."""
    length, r = 0.070, 0.018
    t1 = time.perf_counter()
    world = World(stage_units_in_meters=1.0, physics_dt=0.005, rendering_dt=0.05, device=device,
                  backend="torch" if device.startswith("cuda") else "numpy")
    world.scene.add_default_ground_plane(static_friction=0.55, dynamic_friction=0.40)
    mat = PhysicsMaterial("/World/bolt_mat", static_friction=0.55, dynamic_friction=0.40, restitution=0.0)
    rng = np.random.default_rng(1000)
    side = math.ceil(math.sqrt(n_envs))
    for i in range(n_envs):
        ox, oy = 0.5 * (i % side), 0.5 * (i // side)
        th = math.radians(math.degrees(math.atan(r / (0.5 * length))) + 8.0 + 3.0 * rng.uniform(-1, 1))
        x0 = 0.5 * length * math.sin(th) + r * math.cos(th) + 0.0002
        z0 = 0.5 * length * math.cos(th) + r * math.sin(th) + 0.0002
        FixedCuboid(prim_path=f"/World/env{i}/wall", name=f"wall{i}", position=np.array([ox - 0.02, oy, 0.05]),
                    scale=np.array([0.04, 0.4, 0.1]), physics_material=mat)
        DynamicCylinder(prim_path=f"/World/env{i}/bolt", name=f"bolt{i}", position=np.array([ox + x0, oy, z0]),
                        orientation=np.array([math.cos(-th / 2), 0.0, math.sin(-th / 2), 0.0]), radius=r, height=length,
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
    return {"simulator": "isaac_sim_physx", "device": device, "n_envs": n_envs, "control_steps": steps,
            "kit_boot_s": KIT_BOOT_S, "scene_build_and_reset_s": scene_s, "first_5_control_steps_s": first_s,
            "wall_s_after_step_5": wall, "env_steps_per_s": n_envs * (steps - 5) / wall,
            "mean_tilt_deg_at_step_5": float(np.mean(tilt5)),
            "mean_abs_tilt_change_deg": float(np.mean(np.abs(tilts() - tilt5)))}


def serve(address: str, pack_path: str, subset: int) -> None:
    pack = load_pack(Path(pack_path), subset or None)
    conn = Client(address, family="AF_UNIX")
    conn.send({"kit_boot_s": KIT_BOOT_S, "pid": os.getpid()})
    while True:
        job = conn.recv()
        if job["cmd"] == "exit":
            return
        if job["cmd"] == "pin":
            pin_all_threads(set(job["cores"]))
            conn.send(sorted(os.sched_getaffinity(0)))
        elif job["cmd"] == "batched_gpu":
            conn.send(bench_batched_physx_gpu())
        else:
            data = pack[job["case"]]
            items = [it for it in data["items"][job["part"]] if job["ids"] is None or it["id"] in job["ids"]]
            if job["cmd"] == "grip_raw":
                conn.send(gripper_isaac_raw(items, job["fitted"]))
            else:
                assert job["cmd"] == "eval", job["cmd"]
                conn.send(EVAL[job["case"]](items, data["meta"], job["fitted"]))


if __name__ == "__main__":
    if LEANING:
        print("ISAAC_JSON:" + json.dumps(leaning_batch(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])), flush=True)
    else:
        serve(sys.argv[1], sys.argv[2], int(sys.argv[3]))
    sim_app.close()
