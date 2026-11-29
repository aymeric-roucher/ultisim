"""Bake the organisers' rc_engine MuJoCo scene into a triangle scene for ultisim-render, with the appearance measured
on the real cell.

MuJoCo is the source of geometry and poses. photoreal (/Users/aymeric/Documents/Code/DAVE/photoreal, another
session's project, READ ONLY) is the one source of truth for what was measured on the real cell; its files are read at
every export, never copied: measured/cameras.json (calibrated cameras), measured/camera_model.json (the camera
response); both are refused at any format_version but 1. benchmarks/real_fit.json holds what
benchmarks/real_fidelity.py fits on train frames: light weights, room emission and exposure gains.

Writes into <out>/:
  scene.json   geoms (body, local pose, triangle range, specular, shininess, emission), cameras, lighting,
               camera_model, body names and parents, arm, frames (per frame every body's world pose, pos + quat
               wxyz), qpos, frame_source
  tris.bin     float32 per vertex: position (3), normal (3), rgb (3) = material rgba times the 2D texture sampled
               at the vertex uv; 3 vertices per triangle, geom-local frame
  real_<k>_<camera>.png   the real camera frames of --picks (ffmpeg), kept between exports

`off` names the measured parts to leave at the organisers' setting, for the ablation (PARTS below).

    env -u PYTHONPATH .venv/bin/python benchmarks/export_render_scene.py tmp/render_scene --demo 64 \\
        --real /Users/aymeric/Documents/Code/DAVE/capture/rc_dataset --picks 0:40,0:120,10:60,30:100
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ENGINE = Path("/Users/aymeric/Documents/Code/DAVE/reality-check-contestant-pack/reality-check-practice/engine")
sys.path.insert(0, str(ENGINE))

from rc_engine.embodiment import ARM_JOINTS, GRIPPER_JOINT, HOME_Q  # noqa: E402
from rc_engine.tasks import builtin_catalog  # noqa: E402
from rc_engine.tasks.tabletop import PUBLIC_IDS  # noqa: E402

ROOM = "real_cell"
PHOTOREAL = Path("/Users/aymeric/Documents/Code/DAVE/photoreal")
MEASURED = PHOTOREAL / "measured"
REAL_FIT = Path(__file__).resolve().parent / "real_fit.json"
# The measured parts: calibrated cameras, settled gripper linkage, emissive room scans, fitted light weights,
# photoreal's camera model, and its auto exposure and white balance.
PARTS = ("cameras", "gripper", "room", "lights", "camera", "auto")
# Rigid arm bodies that ultisim poses from its own kinematics (src/arm.rs ARM_BODIES, same order).
ARM_BODIES = ("base_link_inertia", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link",
              "wrist_3_link", "flange", "tool0", "gripper/base_mount", "gripper/base")
CAMERAS = ("wrist", "left", "right")
G = mujoco.mjtGeom


def make_env(task_id: str = PUBLIC_IDS[0], seed: int = 0):
    env = builtin_catalog().make(task_id)
    env.reset(seed, {"room": ROOM})
    return env


def visible_geoms(m: mujoco.MjModel) -> list[int]:
    """Geoms MuJoCo's renderer draws: groups 0-2 (rc_engine hides rooms in group 5), non-transparent."""
    out = []
    for g in range(m.ngeom):
        rgba = m.mat_rgba[m.geom_matid[g]] if m.geom_matid[g] >= 0 else m.geom_rgba[g]
        if int(m.geom_group[g]) <= 2 and rgba[3] > 0.0:
            out.append(g)
    return out


def _sphere_grid(nu: int, nv: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit sphere grid triangles: positions (T*3, 3), normals."""
    tris = []
    for i in range(nv):
        for j in range(nu):
            pts = []
            for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                th = np.pi * (i + di) / nv
                ph = 2 * np.pi * (j + dj) / nu
                pts.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
            tris += [pts[0], pts[1], pts[2], pts[0], pts[2], pts[3]]
    p = np.array(tris)
    return p, p.copy()


def _box(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos, nrm = [], []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = sign
            u, v = np.zeros(3), np.zeros(3)
            u[(axis + 1) % 3] = 1.0
            v[(axis + 2) % 3] = 1.0
            if sign < 0:
                u, v = v, u
            c = [n + a * u + b * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            for k in (0, 1, 2, 0, 2, 3):
                pos.append(c[k] * h)
                nrm.append(n)
    return np.array(pos), np.array(nrm)


def _cylinder(r: float, hz: float, seg: int = 32, caps: str = "flat") -> tuple[np.ndarray, np.ndarray]:
    pos, nrm = [], []
    for j in range(seg):
        a0, a1 = 2 * np.pi * j / seg, 2 * np.pi * (j + 1) / seg
        c0, c1 = np.array([np.cos(a0), np.sin(a0), 0]), np.array([np.cos(a1), np.sin(a1), 0])
        quad = [c0 * r + [0, 0, -hz], c1 * r + [0, 0, -hz], c1 * r + [0, 0, hz], c0 * r + [0, 0, hz]]
        qn = [c0, c1, c1, c0]
        for k in (0, 1, 2, 0, 2, 3):
            pos.append(quad[k])
            nrm.append(qn[k])
        if caps == "flat":
            for z, s in ((hz, 1.0), (-hz, -1.0)):
                tri = [[0, 0, z], c0 * r + [0, 0, z], c1 * r + [0, 0, z]]
                if s < 0:
                    tri = [tri[0], tri[2], tri[1]]
                pos += tri
                nrm += [[0, 0, s]] * 3
    p, n = np.array(pos), np.array(nrm)
    if caps == "round":
        sp, sn = _sphere_grid(seg, seg // 2)
        top, bot = sp[:, 2] >= 0, sp[:, 2] <= 0
        tri_top = top.reshape(-1, 3).all(1).repeat(3)
        tri_bot = bot.reshape(-1, 3).all(1).repeat(3)
        p = np.concatenate([p, sp[tri_top] * r + [0, 0, hz], sp[tri_bot] * r - [0, 0, hz]])
        n = np.concatenate([n, sn[tri_top], sn[tri_bot]])
    return p, n


def vertex_colors(m: mujoco.MjModel, g: int, uv: np.ndarray | None) -> np.ndarray:
    mat = int(m.geom_matid[g])
    rgba = m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]
    n = 1 if uv is None else len(uv)
    col = np.tile(rgba[:3], (n, 1))
    tex = int(m.mat_texid[mat, mujoco.mjtTextureRole.mjTEXROLE_RGB]) if mat >= 0 else -1
    if tex >= 0 and m.tex_type[tex] == mujoco.mjtTexture.mjTEXTURE_2D:
        w, h, c = int(m.tex_width[tex]), int(m.tex_height[tex]), int(m.tex_nchannel[tex])
        img = m.tex_data[int(m.tex_adr[tex]):int(m.tex_adr[tex]) + w * h * c].reshape(h, w, c)
        if uv is None:  # primitives (the table): the texture's mean colour
            col = col * img[..., :3].reshape(-1, 3).mean(0) / 255.0
        else:
            x = np.clip((uv[:, 0] % 1.0) * w, 0, w - 1).astype(int)
            y = np.clip((uv[:, 1] % 1.0) * h, 0, h - 1).astype(int)
            col = col * img[y, x, :3] / 255.0
    return col


def geom_triangles(m: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t, s = int(m.geom_type[g]), m.geom_size[g]
    if t == G.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        face = m.mesh_face[fa:fa + fn]
        pos = m.mesh_vert[int(m.mesh_vertadr[mid]) + face].reshape(-1, 3)
        nrm = m.mesh_normal[int(m.mesh_normaladr[mid]) + m.mesh_facenormal[fa:fa + fn]].reshape(-1, 3)
        uv = None
        if m.mesh_texcoordnum[mid] > 0:
            uv = m.mesh_texcoord[int(m.mesh_texcoordadr[mid]) + m.mesh_facetexcoord[fa:fa + fn]].reshape(-1, 2)
        col = vertex_colors(m, g, uv)
        return pos, nrm, np.broadcast_to(col, pos.shape)
    pos, nrm = primitive_triangles(m, g)
    return pos, nrm, np.broadcast_to(vertex_colors(m, g, None), pos.shape)


def primitive_triangles(m: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray]:
    t, s = int(m.geom_type[g]), m.geom_size[g]
    if t == G.mjGEOM_BOX:
        return _box(s)
    if t == G.mjGEOM_PLANE:
        h = np.array([s[0] if s[0] > 0 else 50.0, s[1] if s[1] > 0 else 50.0, 0.0])
        p, n = _box(h)
        top = n[:, 2] > 0.5
        return p[top], n[top]
    if t == G.mjGEOM_CYLINDER:
        return _cylinder(s[0], s[1])
    if t == G.mjGEOM_CAPSULE:
        return _cylinder(s[0], s[1], caps="round")
    if t == G.mjGEOM_SPHERE:
        p, n = _sphere_grid(32, 16)
        return p * s[0], n
    if t == G.mjGEOM_ELLIPSOID:
        p, n = _sphere_grid(32, 16)
        nn = n / s
        return p * s, nn / np.linalg.norm(nn, axis=1, keepdims=True)
    raise ValueError(f"geom {m.geom(g).name}: unsupported type {t}")


QPOS: list[list[float]] = []  # qpos of every exported frame, in order (MuJoCo replays frames with mj_kinematics)


def body_poses(m: mujoco.MjModel, d: mujoco.MjData) -> list[float]:
    QPOS.append(d.qpos.tolist())
    return [round(float(v), 7) for b in range(m.nbody) for v in (*d.xpos[b], *d.xquat[b])]


def demo_frames(env, k: int) -> list[list[float]]:
    m, d = env.model, env.data
    qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
    gadr = int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id])
    glo, ghi = m.jnt_range[m.joint(GRIPPER_JOINT).id]
    q0 = d.qpos.copy()
    frames = []
    for t in range(k):
        phase = 2 * np.pi * t / k
        d.qpos[:] = q0
        d.qpos[qadr] = np.array(HOME_Q) + 0.35 * np.sin(phase + np.arange(6))
        d.qpos[gadr] = glo + (ghi - glo) * 0.5 * (1 + np.sin(2 * phase))
        mujoco.mj_kinematics(m, d)
        frames.append(body_poses(m, d))
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    return frames


def gripper_linkage(m: mujoco.MjModel, d0: mujoco.MjData) -> tuple[list[int], np.ndarray]:
    """2F-140 joint table, the method of photoreal/replay_real.py: kinematics moves only the driver joint, while the
    couplers, spring links and followers follow it through equality constraints. Settle them with physics over the
    command range (arm held). Returns the gripper qpos addresses and one settled row per command, sorted by the
    driver joint."""
    d = mujoco.MjData(m)
    adr = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.joint(j).name.startswith("gripper/")]
    ga = m.actuator("gripper/fingers_actuator").id
    rows = []
    for c in np.linspace(*m.actuator_ctrlrange[ga], 26):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = d0.qpos
        d.qpos[adr] = 0
        for a in range(m.nu):
            if a != ga and m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT:
                d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
        d.ctrl[ga] = c
        for _ in range(600):
            mujoco.mj_step(m, d)
        rows.append(d.qpos[adr].copy())
    rows = np.array(rows)
    return adr, rows[np.argsort(rows[:, adr.index(int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id]))])]


def real_frames(env, dataset: Path, picks: list[tuple[int, int]], out: Path | None, settled: bool) -> tuple[list[list[float]], list[dict]]:
    """out None: poses only, no camera frames."""
    import pyarrow.parquet as pq

    m, d = env.model, env.data
    qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
    gadr = int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id])
    grip_adr, grip_rows = gripper_linkage(m, d) if settled else ([gadr], None)
    episodes = {e["episode_index"]: e for e in pq.read_table(dataset / "meta/episodes/chunk-000/file-000.parquet").to_pylist()}
    tables: dict[int, object] = {}
    frames, info = [], []
    q0 = d.qpos.copy()
    for k, (ep, f) in enumerate(picks):
        e = episodes[ep]
        fi = e["data/file_index"]
        if fi not in tables:
            tbl = pq.read_table(dataset / f"data/chunk-000/file-{fi:03d}.parquet",
                                columns=["observation.state", "episode_index", "frame_index"]).to_pydict()
            tables[fi] = {(e_, f_): s_ for e_, f_, s_ in zip(tbl["episode_index"], tbl["frame_index"],
                                                             tbl["observation.state"])}
        state = np.asarray(tables[fi][(ep, f)], float)
        d.qpos[:] = q0
        d.qpos[qadr] = state[:6]
        q = env.grip_closed_q + (env.grip_open_q - env.grip_closed_q) * state[6]
        d.qpos[grip_adr] = q if not settled else [np.interp(q, grip_rows[:, grip_adr.index(gadr)], col) for col in grip_rows.T]
        mujoco.mj_kinematics(m, d)
        frames.append(body_poses(m, d))
        for cam in CAMERAS if out is not None else ():
            if (out / f"real_{k}_{cam}.png").exists():
                continue
            key = f"videos/observation.images.{cam}"
            video = dataset / f"{key}/chunk-{e[key + '/chunk_index']:03d}/file-{e[key + '/file_index']:03d}.mp4"
            ts = e[key + "/from_timestamp"] + f / 20.0
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{ts:.4f}", "-i", str(video), "-frames:v", "1",
                            str(out / f"real_{k}_{cam}.png")], check=True)
        info.append({"episode": ep, "frame": f, "state": state.tolist(), "task": e["tasks"][0], "simulator": "ultisim"})
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    return frames, info


def read_versioned(path: Path) -> dict:
    d = json.loads(path.read_text())
    if int(d["format_version"]) != 1:
        raise ValueError(f"{path}: format_version {d['format_version']}, this reader knows 1")
    return d


def xyaxes_quat(ax: list[float]) -> list[float]:
    x, y = np.asarray(ax[:3], float), np.asarray(ax[3:], float)
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    m = np.stack([x, y, np.cross(x, y)], 1)
    w = np.sqrt(max(1e-12, 1 + m.trace())) / 2
    q = np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
    return (q / np.linalg.norm(q)).tolist()


def measured_cameras(body_names: list[str]) -> dict:
    """photoreal/measured/cameras.json in our camera format: world-fixed side cameras, wrist on its mount body."""
    cams = read_versioned(MEASURED / "cameras.json")["cameras"]
    out = {n: {"body": 0, "pos": cams[n]["pos"], "quat": xyaxes_quat(cams[n]["xyaxes"]), "fovy": cams[n]["fovy"]}
           for n in ("left", "right")}
    w = cams["wrist"]
    out["wrist"] = {"body": body_names.index(w["mount_body"].split()[0]), "pos": w["pos"], "quat": w["quat_wxyz"],
                    "fovy": w["fovy"]}
    return out


def export(out: Path, demo: int, dataset: Path | None, picks: list[tuple[int, int]], fit: dict,
           off: tuple[str, ...] = (), images: bool = True) -> dict:
    """fit: benchmarks/real_fit.json (light_weights, emission, exposure_rgb)."""
    assert set(off) <= set(PARTS), off
    out.mkdir(parents=True, exist_ok=True)
    QPOS.clear()
    env = make_env()
    m, d = env.model, env.data
    body_names = [m.body(b).name for b in range(m.nbody)]
    geoms, tri_offset = [], 0
    with open(out / "tris.bin", "wb") as f:
        for g in visible_geoms(m):
            tris, mat, name = geom_triangles(m, g), int(m.geom_matid[g]), m.geom(g).name
            f.write(np.hstack(tris).astype("<f4").tobytes())
            geoms.append({"name": name, "body": int(m.geom_bodyid[g]), "pos": m.geom_pos[g].tolist(),
                          "quat": m.geom_quat[g].tolist(), "tri_offset": tri_offset, "n_tri": len(tris[0]) // 3,
                          "specular": float(m.mat_specular[mat]) if mat >= 0 else 0.5,
                          "shininess": float(m.mat_shininess[mat]) if mat >= 0 else 0.5,
                          "emission": fit["emission"] if name.startswith("room_") and "room" not in off else 0.0})
            tri_offset += len(tris[0]) // 3
    cams = {}
    for name in CAMERAS:
        c = m.camera(name).id
        cams[name] = {"body": int(m.cam_bodyid[c]), "pos": m.cam_pos[c].tolist(), "quat": m.cam_quat[c].tolist(),
                      "fovy": float(m.cam_fovy[c])}
    if "cameras" not in off:
        cams = measured_cameras(body_names)
    frames = demo_frames(env, demo)
    source = [{"demo": t} for t in range(demo)]
    if dataset is not None:
        rf, info = real_frames(env, dataset, picks, out if images else None, "gripper" not in off)
        frames += rf
        source += info
    base = m.body("base_link").id
    arm = {"base_body": base, "base_world": [*d.xpos[base].tolist(), *d.xquat[base].tolist()],
           "bodies": [m.body(b).id for b in ARM_BODIES],
           "qpos_adr": [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS],
           "gripper_base": m.body("gripper/base").id}
    # Active lights as rc_engine leaves them for this room (world-fixed, directional in this model) and the headlight.
    lights = []
    for i in range(m.nlight):
        if not m.light_active[i]:
            continue
        assert m.light_bodyid[i] == 0 and int(m.light_type[i]) == int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL), \
            f"light {i}: only world-fixed directional lights are exported"
        lights.append({"dir": d.light_xdir[i].tolist(), "ambient": m.light_ambient[i].tolist(),
                       "diffuse": m.light_diffuse[i].tolist(), "specular": m.light_specular[i].tolist()})
    hl = m.vis.headlight
    lighting = {"lights": lights, "headlight": {"ambient": hl.ambient.tolist(), "diffuse": hl.diffuse.tolist(),
                                                "specular": hl.specular.tolist(), "active": bool(hl.active)}}
    scene = {
        "task": PUBLIC_IDS[0], "lighting": lighting, "seed": 0, "room": ROOM, "n_bodies": int(m.nbody), "geoms": geoms, "cameras": cams,
        "body_names": body_names,
        "body_parent": [int(m.body_parentid[b]) for b in range(m.nbody)], "arm": arm,
        "znear": float(m.vis.map.znear * m.stat.extent), "zfar": float(m.vis.map.zfar * m.stat.extent),
        "frames": frames, "qpos": QPOS, "frame_source": source,
    }
    # Fitted light weights: w[0] scales every ambient term, w[1 + i] the direct term of light i (headlight first).
    direct = ([lighting["headlight"]] if hl.active else []) + lights
    w = fit["light_weights"] if "lights" not in off else [1.0] * (1 + len(direct))
    assert len(w) == 1 + len(direct), "light weights do not match the scene's lights"
    for l in [lighting["headlight"]] + lights:
        l["ambient"] = [v * w[0] for v in l["ambient"]]
    for l, wi in zip(direct, w[1:]):
        l["diffuse"], l["specular"] = [v * wi for v in l["diffuse"]], [v * wi for v in l["specular"]]
    if "camera" not in off:
        # photoreal's camera model per camera, verbatim, with the exposure gains its file asks each renderer to refit.
        scene["camera_model"] = {"exposure_rgb": fit["exposure_rgb"], "cameras": read_versioned(MEASURED / "camera_model.json")["cameras"]}
        for c in scene["camera_model"]["cameras"].values() if "auto" in off else ():
            c["auto"].update(alpha=0.0, beta_r=0.0, beta_b=0.0)
    (out / "scene.json").write_text(json.dumps(scene))
    print(f"{len(geoms)} geoms, {tri_offset} triangles, {len(frames)} frames -> {out}", file=sys.stderr)
    return scene


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--demo", type=int, default=64)
    ap.add_argument("--real", type=Path, default=None)
    ap.add_argument("--picks", default="0:40,0:120,10:60,30:100")
    ap.add_argument("--episode", type=int, default=None, help="every frame of this real episode, poses only")
    ap.add_argument("--mujoco-look", action="store_true", help="the organisers' cameras, lights and linear output")
    a = ap.parse_args()
    picks = [tuple(int(x) for x in p.split(":")) for p in a.picks.split(",")]
    if a.episode is not None:
        import pyarrow.parquet as pq
        length = next(e["length"] for e in pq.read_table(a.real / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
                      if e["episode_index"] == a.episode)
        picks = [(a.episode, f) for f in range(length)]
    export(a.out, a.demo, a.real, picks, json.loads(REAL_FIT.read_text()), PARTS if a.mujoco_look else (), a.episode is None)
