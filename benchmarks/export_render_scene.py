"""Bake the organisers' rc_engine MuJoCo scene into a triangle scene for ultisim-render.

MuJoCo stays the source of geometry and poses: meshes come from the compiled model (which loaded them from
rc_engine/assets: fastener OBJ, fixture STL, UR12e and 2F-140 visual meshes), primitives are tessellated here.
Writes into <out>/:
  scene.json   geoms (body, local pose, rgba, triangle range), cameras (body, local pose, fovy), clip planes,
               body names and parents, arm (base_link world pose, arm body ids, arm joint qpos addresses),
               frames: per frame, every body's world pose (pos + quat wxyz)
  tris.bin     float32 per vertex: position (3), normal (3), linear-ish rgb (3) = material rgba times the 2D
               texture sampled at the vertex uv (textures baked per vertex; no texture sampling at render);
               3 vertices per triangle, geom-local frame

Frames: --demo K frames of arm + gripper motion around home (as photoreal/export_scene.py), then optional
real frames (--real dataset_dir --picks ep:frame,...) posed with the real joint states, whose camera frames are
written next to them as real_<k>_<camera>.png (ffmpeg), as photoreal/replay_real.py does.

    env -u PYTHONPATH .venv/bin/python benchmarks/export_render_scene.py tmp/render_scene --demo 64 \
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


def real_frames(env, dataset: Path, picks: list[tuple[int, int]], out: Path) -> tuple[list[list[float]], list[dict]]:
    import pyarrow.parquet as pq

    m, d = env.model, env.data
    qadr = [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS]
    gadr = int(m.jnt_qposadr[m.joint(GRIPPER_JOINT).id])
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
        d.qpos[gadr] = env.grip_closed_q + (env.grip_open_q - env.grip_closed_q) * state[6]
        mujoco.mj_kinematics(m, d)
        frames.append(body_poses(m, d))
        for cam in CAMERAS:
            key = f"videos/observation.images.{cam}"
            video = dataset / f"{key}/chunk-{e[key + '/chunk_index']:03d}/file-{e[key + '/file_index']:03d}.mp4"
            ts = e[key + "/from_timestamp"] + f / 20.0
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{ts:.4f}", "-i", str(video), "-frames:v", "1",
                            str(out / f"real_{k}_{cam}.png")], check=True)
        info.append({"episode": ep, "frame": f, "state": state.tolist()})
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    return frames, info


def table_from_photoreal(photoreal_scene: Path, base_rgb: np.ndarray, cell_m: float = 0.005) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The real tabletop as a grid of quads on z = 0.3 mm, coloured from photoreal's back-projected real views
    (table_left.png / table_right.png, mean where both saw a point) with its tape decal (table_decal.png) on top.
    Pixel (row r, column c) of those images is world x = x0 + (c + 0.5) * 2 mm, y = y1 - (r + 0.5) * 2 mm
    (project_table.py writes rows north up), bounds from table_decal.json. The colours are camera display values,
    so they are sRGB-decoded and scaled to the luminance of the organisers' table colour `base_rgb`: they carry
    the pattern (wood, tape, marks), the lighting and camera response stay the renderer's. Points no camera saw
    get no quad (the organisers' table shows there), nor do cyan fixture pixels projected onto the plane."""
    from PIL import Image

    x0, y0, x1, y1 = json.loads((photoreal_scene / "table_decal.json").read_text())["bounds_xy"]
    rgba = [np.asarray(Image.open(photoreal_scene / f"table_{n}.png"), np.float64) for n in ("left", "right", "decal")]
    seen = [im[..., 3] > 0 for im in rgba[:2]]
    n_seen = (seen[0].astype(float) + seen[1])[..., None]
    col = (rgba[0][..., :3] * seen[0][..., None] + rgba[1][..., :3] * seen[1][..., None]) / np.maximum(n_seen, 1)
    dec = rgba[2][..., 3:4] / 255.0
    col = col * (1 - dec) + rgba[2][..., :3] * dec
    # The fixture (cyan, standing on the table) projects onto the table plane in the median views: not table.
    # The wood is red >= blue everywhere; bluer texels are fixture (or sky reflections), dropped.
    cyan = col[..., 2] > col[..., 0] + 8
    ok = ((n_seen[..., 0] > 0) & ~cyan) | (dec[..., 0] > 0)
    v = col / 255.0
    lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    lum = lambda c: c @ np.array([0.2126, 0.7152, 0.0722])
    lin *= lum(base_rgb) / np.median(lum(lin[ok]))
    h, w = ok.shape
    step = max(1, int(round(cell_m / 0.002)))
    rows, cols = np.arange(0, h - step, step), np.arange(0, w - step, step)
    pos, nrm, rgb = [], [], []
    for r in rows:
        for c in cols:
            if not ok[r:r + step + 1, c:c + step + 1].all():
                continue
            corners = [(r, c), (r, c + step), (r + step, c + step), (r + step, c)]
            P = [[x0 + (cc + 0.5) * 0.002, y1 - (rr + 0.5) * 0.002, 0.0003] for rr, cc in corners]
            for k in (0, 2, 1, 0, 3, 2):  # counter-clockwise seen from +z
                pos.append(P[k]); nrm.append([0.0, 0.0, 1.0]); rgb.append(lin[corners[k]])
    return np.array(pos), np.array(nrm), np.array(rgb)


def export(out: Path, demo: int, dataset: Path | None, picks: list[tuple[int, int]],
           photoreal_scene: Path | None = None, real_fit: Path | None = None) -> None:
    """real_fit: benchmarks/real_fit.json (appearance fitted on real frames): calibrated side cameras, fitted light
    intensities and camera response, and the real tabletop when its `table` lever is on."""
    fit = json.loads(real_fit.read_text()) if real_fit is not None else None
    if fit is not None and fit["levers"]["table"]:
        assert photoreal_scene is not None, "real_fit wants the real tabletop: pass --photoreal-table"
    elif fit is not None:
        photoreal_scene = None
    out.mkdir(parents=True, exist_ok=True)
    env = make_env()
    m, d = env.model, env.data
    blob, geoms = [], []
    tri_offset = 0
    for g in visible_geoms(m):
        pos, nrm, col = geom_triangles(m, g)
        mat = int(m.geom_matid[g])
        rgba = (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()
        blob.append(np.hstack([pos, nrm, col]).astype("<f4"))
        n_tri = len(pos) // 3
        geoms.append({"name": m.geom(g).name, "body": int(m.geom_bodyid[g]), "pos": m.geom_pos[g].tolist(),
                      "quat": m.geom_quat[g].tolist(), "rgba": rgba, "tri_offset": tri_offset, "n_tri": n_tri,
                      "specular": float(m.mat_specular[mat]) if mat >= 0 else 0.5,
                      "shininess": float(m.mat_shininess[mat]) if mat >= 0 else 0.5})
        tri_offset += n_tri
    if photoreal_scene is not None:
        table = next(g for g in visible_geoms(m) if m.geom(g).name == "table")
        pos, nrm, col = table_from_photoreal(photoreal_scene, vertex_colors(m, table, None)[0])
        blob.append(np.hstack([pos, nrm, col]).astype("<f4"))
        geoms.append({"name": "table_top_real", "body": 0, "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0],
                      "rgba": [1.0, 1.0, 1.0, 1.0], "tri_offset": tri_offset, "n_tri": len(pos) // 3,
                      "specular": float(m.mat_specular[m.geom_matid[table]]), "shininess": float(m.mat_shininess[m.geom_matid[table]])})
        tri_offset += len(pos) // 3
    (out / "tris.bin").write_bytes(np.concatenate(blob).tobytes())
    cams = {}
    for name in CAMERAS:
        c = m.camera(name).id
        cams[name] = {"body": int(m.cam_bodyid[c]), "pos": m.cam_pos[c].tolist(), "quat": m.cam_quat[c].tolist(),
                      "fovy": float(m.cam_fovy[c])}
    frames = demo_frames(env, demo)
    source = [{"demo": t} for t in range(demo)]
    if dataset is not None:
        rf, info = real_frames(env, dataset, picks, out)
        frames += rf
        source += [{"real": k, **i} for k, i in enumerate(info)]
    base = m.body("base_link").id
    arm = {"base_body": base, "base_world": [*d.xpos[base].tolist(), *d.xquat[base].tolist()],
           "bodies": [m.body(b).id for b in ARM_BODIES],
           "qpos_adr": [int(m.jnt_qposadr[m.joint(j).id]) for j in ARM_JOINTS],
           "gripper_base": m.body("gripper/base").id}
    # Active lights as rc_engine leaves them for this room (world-fixed, directional in this model), the
    # headlight, and MuJoCo's shadow settings.
    lights = []
    for i in range(m.nlight):
        if not m.light_active[i]:
            continue
        assert m.light_bodyid[i] == 0 and int(m.light_type[i]) == int(mujoco.mjtLightType.mjLIGHT_DIRECTIONAL), \
            f"light {i}: only world-fixed directional lights are exported"
        lights.append({"dir": d.light_xdir[i].tolist(), "pos": d.light_xpos[i].tolist(),
                       "ambient": m.light_ambient[i].tolist(), "diffuse": m.light_diffuse[i].tolist(),
                       "specular": m.light_specular[i].tolist(), "castshadow": bool(m.light_castshadow[i])})
    hl = m.vis.headlight
    lighting = {"lights": lights, "headlight": {"ambient": hl.ambient.tolist(), "diffuse": hl.diffuse.tolist(),
                                                "specular": hl.specular.tolist(), "active": bool(hl.active)},
                "center": m.stat.center.tolist(), "extent": float(m.stat.extent),
                "shadowclip": float(m.vis.map.shadowclip), "shadowsize": int(m.vis.quality.shadowsize)}
    scene = {
        "task": PUBLIC_IDS[0], "lighting": lighting, "real_fit": str(real_fit) if real_fit else None, "seed": 0, "room": ROOM, "n_bodies": int(m.nbody), "geoms": geoms, "cameras": cams,
        "body_names": [m.body(b).name for b in range(m.nbody)],
        "body_parent": [int(m.body_parentid[b]) for b in range(m.nbody)], "arm": arm,
        "znear": float(m.vis.map.znear * m.stat.extent), "zfar": float(m.vis.map.zfar * m.stat.extent),
        "frames": frames, "qpos": QPOS, "frame_source": source,
    }
    if fit is not None:
        from real_fidelity import apply_fit, calibrate_cameras
        if fit["levers"]["cameras"] == "calibrated":
            calibrate_cameras(scene)
        apply_fit(scene, fit["light_weights"] if fit["levers"]["fit_lights"] else [1.0] * len(fit["light_weights"]),
                  fit["camera_response"] if fit["levers"]["response"] else None)
    (out / "scene.json").write_text(json.dumps(scene))
    print(f"{len(geoms)} geoms, {tri_offset} triangles, {len(frames)} frames -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--demo", type=int, default=64)
    ap.add_argument("--real", type=Path, default=None)
    ap.add_argument("--picks", default="0:40,0:120,10:60,30:100")
    ap.add_argument("--photoreal-table", type=Path, default=None,
                    help="photoreal web/assets/scene: add the real tabletop texture (read only)")
    ap.add_argument("--real-fit", type=Path, default=Path(__file__).resolve().parent / "real_fit.json",
                    help="appearance fitted on real frames (default benchmarks/real_fit.json)")
    ap.add_argument("--no-real-fit", action="store_true", help="MuJoCo's cameras, lights and linear output")
    a = ap.parse_args()
    export(a.out, a.demo, a.real, [tuple(int(x) for x in p.split(":")) for p in a.picks.split(",")], a.photoreal_table,
           None if a.no_real_fit else a.real_fit)
