"""Bake a triangle scene for ultisim-render: geometry and surface colours from photoreal's scene files or from the
organisers' rc_engine MuJoCo model, body poses from MuJoCo kinematics, appearance from benchmarks/real_fit.json.

photoreal (/Users/aymeric/Documents/Code/DAVE/photoreal, another session's project, READ ONLY) is the one source
of truth for everything measured on the real cell. Its files are read at every export, never copied:
  web/assets/scene/scene.json + meshes.bin + tex_*.png   geoms, meshes (positions, normals, uvs), materials
  web/assets/venue/real/surfaces/table_top.jpg           de-lit bake of the real table top (albedo up to a gain)
  measured/cameras.json                                  calibrated left, right and wrist cameras
  measured/camera_model.json                             the camera response as data (apply_camera.py is its reference)
  measured/table_tape.json                               tape strips on the table (`layout`)
cameras.json and camera_model.json carry format_version 1 and are refused at any other version; scene.json,
states*.json and table_tape.json carry no version yet (28 Nov), so they are checked by their keys.

Writes into <out>/:
  scene.json    geoms (body, local pose, triangle range, specular, shininess, texture layer, emissive), cameras,
                lighting, camera_model, textures, body names and parents, arm, frames (per frame every body's world
                pose, pos + quat wxyz), qpos, frame_source
  tris.bin      float32 per vertex: position (3), normal (3), albedo rgb (3), uv (2); 3 vertices per triangle,
                geom-local frame. The albedo multiplies the geom's texture layer when it has one.
  textures.bin  RGBA8 texture array with mips (every layer resized to TEXTURE_SIZE)
  real_<k>_<camera>.png   the real camera frames of --picks (ffmpeg), kept between exports

Levers (LEVERS below; the defaults are the `levers` of benchmarks/real_fit.json, selected on held-out frames by
benchmarks/real_fidelity.py).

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
from PIL import Image, ImageDraw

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


PHOTOREAL = Path("/Users/aymeric/Documents/Code/DAVE/photoreal")
PHOTOREAL_SCENE = PHOTOREAL / "web/assets/scene"
MEASURED = PHOTOREAL / "measured"
REAL_FIT = Path(__file__).resolve().parent / "real_fit.json"
TEXTURE_SIZE = 2048
# The plane of photoreal's table_top.jpg (web/assets/venue/real/surfaces/README.md: origin (0.07, -1.04, 0),
# u = +x over 1.00 m, v = +y over 2.33 m, top image row = far v edge) and the board thickness cellTable.js draws.
# photoreal has these as text and code only, not as data.
TABLE_TOP = {"x0": 0.07, "y0": -1.04, "size_x": 1.00, "size_y": 2.33, "thickness": 0.05}
# Each lever: the organisers' / MuJoCo setting first, then the setting that follows photoreal's measured data.
LEVERS = {
    "geometry": ("mujoco", "photoreal"),    # our bake of the rc_engine model (textures sampled per vertex), or
                                            # photoreal's scene.json + meshes.bin + textures (sampled per pixel)
    "albedo": ("linear", "srgb"),           # material colours and textures used as they are (MuJoCo), or sRGB-decoded
                                            # (what photoreal's renderers do)
    "room": ("lit", "emissive"),            # the organisers' room scans lit like any surface, or shown as emission
                                            # (they carry their own baked light; photoreal's roomMaterial)
    "table": ("organisers", "photoreal"),   # the organisers' table, or the real top at its LiDAR size with
                                            # photoreal's de-lit bake and the measured tape strips
    "cameras": ("organisers", "measured"),  # rc_engine camera poses, or photoreal/measured/cameras.json
    "gripper": ("kinematic", "settled"),    # only the finger driver joint posed, or the whole 2F-140 linkage settled
                                            # by physics over the command range (as photoreal/replay_real.py)
    "fit_lights": (False, True),            # MuJoCo's light intensities, or fitted on train frames
    "response": ("linear", "camera_model"), # linear output as MuJoCo, or photoreal's camera model
    "auto": (False, True),                  # camera model: per-frame auto exposure and white balance
    "optics": (False, True),                # camera model: PSF and sharpening
    "residual": (False, True),              # camera model: our per-camera gain residual (left, wrist) on train frames
    "shadows": (False, True),               # 2048 px shadow maps (renderer flag ULTISIM_SHADOW)
    "ss": (1, 2),                           # samples per pixel side (renderer flag ULTISIM_SUPERSAMPLE)
}


def srgb_decode(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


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


def camera_model(exposure_rgb: list[float], residual_gain: dict[str, list[float]], auto: bool, optics: bool) -> dict:
    """photoreal/measured/camera_model.json per camera, verbatim, with the renderer-dependent exposure gains (which
    that file asks every renderer to refit) and our per-camera gain residual."""
    cams = read_versioned(MEASURED / "camera_model.json")["cameras"]
    return {"exposure_rgb": exposure_rgb, "auto": auto, "optics": optics,
            "cameras": {c: {**cams[c], "residual_gain": residual_gain[c]} for c in CAMERAS}}


def neutral_fit(levers: dict) -> dict:
    """The fit before any fitting: MuJoCo's light intensities (no weights), photoreal's exposure gains, no residual."""
    exposure = read_versioned(MEASURED / "camera_model.json")["renderer_calibration"]["exposure_rgb"]
    return {"levers": levers, "light_weights": None, "emission": [1.0, 1.0, 1.0],
            "exposure_rgb": exposure, "residual_gain": {c: [1.0, 1.0, 1.0] for c in CAMERAS},
            "table_gain": [1.0, 1.0, 1.0]}


def apply_fit(sc: dict, fit: dict) -> None:
    """Scale the scene's lights by the fitted weights (w[0]: every ambient term; w[1 + i]: the direct term of
    light i, headlight first when active), set the emission and the camera model."""
    lt = sc["lighting"]
    hl = lt["headlight"]
    direct = ([hl] if hl["active"] else []) + lt["lights"]
    w = fit["light_weights"] or [1.0] * (1 + len(direct))
    hl["ambient"] = [v * w[0] for v in hl["ambient"]]
    for l in lt["lights"]:
        l["ambient"] = [v * w[0] for v in l["ambient"]]
    if len(w) != 1 + len(direct):
        raise ValueError(f"{len(w)} light weights for {len(direct)} lights")
    for i, l in enumerate(direct):
        l["diffuse"] = [v * w[1 + i] for v in l["diffuse"]]
        l["specular"] = [v * w[1 + i] for v in l["specular"]]
    lt["emission"] = fit["emission"]
    lv = fit["levers"]
    if lv["response"] == "camera_model":
        sc["camera_model"] = camera_model(fit["exposure_rgb"], fit["residual_gain"], lv["auto"], lv["optics"])


# ---------- geometry ----------

def box_uniform_uv(pos: np.ndarray, nrm: np.ndarray, repeat: list[float]) -> np.ndarray:
    """MuJoCo's texuniform box mapping as photoreal draws it (sim.js uniformBoxUV): the two coordinates across the
    face, times the repeat per metre."""
    ax, ay = np.abs(nrm[:, 0]) > 0.5, np.abs(nrm[:, 1]) > 0.5
    u = np.where(ax, pos[:, 1], pos[:, 0])
    v = np.where(ax | ay, pos[:, 2], pos[:, 1])
    return np.stack([u * repeat[0], v * repeat[1]], 1)


def tape_texture() -> Image.Image:
    """The tape pattern photoreal draws (sim.js buildTape: black with sparse slanted yellow blocks, 4 tape widths
    long). photoreal has it as code only, not as data."""
    im = Image.new("RGB", (256, 64), "#100f07")
    d = ImageDraw.Draw(im)
    for i in range(-64, 256 + 64, 64):
        d.polygon([(i, 64), (i + 22, 64), (i + 86, 0), (i + 64, 0)], fill="#f8e633")
    return im


def real_table(table_gain: list[float], layers: dict) -> list[dict]:
    """The real table top as a box at its LiDAR size, textured with photoreal's de-lit bake (albedo up to
    `table_gain`, fitted on train frames), and the tape strips of measured/table_tape.json `layout` 0.3 mm above."""
    t = TABLE_TOP
    half = np.array([t["size_x"] / 2, t["size_y"] / 2, t["thickness"] / 2])
    centre = [t["x0"] + half[0], t["y0"] + half[1], -half[2]]
    pos, nrm = _box(half)
    # Image columns along +x, rows from the far y edge down; the side faces take the edge texels.
    uv = np.stack([pos[:, 0] / t["size_x"] + 0.5, 0.5 - pos[:, 1] / t["size_y"]], 1)
    top = {"name": "table_top_real", "body": 0, "pos": centre, "quat": [1.0, 0.0, 0.0, 0.0], "specular": 0.5,
           "shininess": 0.8, "texture": layers.setdefault(PHOTOREAL / "web/assets/venue/real/surfaces/table_top.jpg", len(layers)),
           "emissive": False, "tris": (pos, nrm, np.broadcast_to(table_gain, pos.shape), uv)}
    out = [top]
    tape = layers.setdefault("tape", len(layers))
    for k, st in enumerate(json.loads((MEASURED / "table_tape.json").read_text())["layout"]):
        a, b, wd = np.array(st["a"]), np.array(st["b"]), st["width"]
        along = (b - a) / np.linalg.norm(b - a)
        across = np.array([-along[1], along[0]])
        corners = [a - across * wd / 2, b - across * wd / 2, b + across * wd / 2, a + across * wd / 2]
        reps = np.linalg.norm(b - a) / (4 * wd)
        cuv = [[0, 1], [reps, 1], [reps, 0], [0, 0]]
        idx = [0, 1, 2, 0, 2, 3]
        p = np.array([[*corners[i], 0.0003] for i in idx])
        out.append({"name": f"table_tape{k}", "body": 0, "pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0],
                    "specular": 0.5, "shininess": 0.5, "texture": tape, "emissive": False,
                    "tris": (p, np.tile([0.0, 0.0, 1.0], (6, 1)), np.ones((6, 3)), np.array([cuv[i] for i in idx], float))})
    return out


def photoreal_geoms(lv: dict, layers: dict) -> list[dict]:
    """The geoms of photoreal's scene export: meshes from meshes.bin (per mesh, at its byte offset: float32
    positions, normals, uvs of `count` vertices), primitives tessellated from shape and size, materials and
    texture names from scene.json. Body ids are the MuJoCo ids of the same rc_engine model we pose."""
    sc = json.loads((PHOTOREAL_SCENE / "scene.json").read_text())
    blob = (PHOTOREAL_SCENE / "meshes.bin").read_bytes()
    out = []
    for g in sc["geoms"]:
        if g["shape"] == "mesh":
            me = sc["meshes"][str(g["mesh"])]
            n = me["count"]
            arr = lambda k, width: np.frombuffer(blob, "<f4", n * width, me["offset"] + k * n * 4).reshape(n, width).astype(float)
            pos, nrm, uv = arr(0, 3), arr(3, 3), arr(6, 2)
        elif g["shape"] == "box":
            pos, nrm = _box(np.array(g["size"]))
            uv = box_uniform_uv(pos, nrm, g["texrepeat"]) if g.get("texuniform") else np.zeros((len(pos), 2))
        elif g["shape"] == "cylinder":
            pos, nrm = _cylinder(g["size"][0], g["size"][1])
            uv = np.zeros((len(pos), 2))
        else:
            raise ValueError(f"photoreal geom {g['name']}: unsupported shape {g['shape']}")
        out.append({"name": g["name"], "body": g["body"], "pos": g["pos"], "quat": g["quat"],
                    "specular": g.get("specular", 0.5), "shininess": g.get("shininess", 0.5),
                    "texture": layers.setdefault(PHOTOREAL_SCENE / g["texture"], len(layers)) if "texture" in g else -1,
                    "emissive": False, "tris": (pos, nrm, np.broadcast_to(g["rgba"][:3], pos.shape), uv)})
    return out


def mujoco_geoms(m: mujoco.MjModel) -> list[dict]:
    """Our own bake of the rc_engine model: textures sampled once per vertex, no texture layers."""
    out = []
    for g in visible_geoms(m):
        pos, nrm, col = geom_triangles(m, g)
        mat = int(m.geom_matid[g])
        out.append({"name": m.geom(g).name, "body": int(m.geom_bodyid[g]), "pos": m.geom_pos[g].tolist(),
                    "quat": m.geom_quat[g].tolist(), "specular": float(m.mat_specular[mat]) if mat >= 0 else 0.5,
                    "shininess": float(m.mat_shininess[mat]) if mat >= 0 else 0.5, "texture": -1, "emissive": False,
                    "tris": (pos, nrm, col, np.zeros((len(pos), 2)))})
    return out


def scene_geoms(m: mujoco.MjModel, lv: dict, table_gain: list[float]) -> tuple[list[dict], dict]:
    """Geoms for the levers `geometry`, `table`, `room` and `albedo`, and the texture layers they use
    (source -> layer)."""
    layers: dict = {}
    geoms = photoreal_geoms(lv, layers) if lv["geometry"] == "photoreal" else mujoco_geoms(m)
    if lv["albedo"] == "srgb":
        for g in geoms:
            pos, nrm, col, uv = g["tris"]
            g["tris"] = (pos, nrm, srgb_decode(np.asarray(col, float)), uv)
    if lv["table"] == "photoreal":
        # The organisers' table (2.55 m x 1.06 m) and its legs make way for the real top (2.33 m x 1.00 m).
        geoms = [g for g in geoms if g["name"] != "table" and not g["name"].startswith("table_leg")]
        geoms += real_table(table_gain, layers)
    for g in geoms:
        g["emissive"] = lv["room"] == "emissive" and g["name"].startswith("room_")
    used = sorted({g["texture"] for g in geoms if g["texture"] >= 0})
    remap = {old: new for new, old in enumerate(used)}
    for g in geoms:
        g["texture"] = remap.get(g["texture"], -1)
    return geoms, {src: remap[k] for src, k in layers.items() if k in remap}


def bake_textures(layers: dict, out: Path) -> dict | None:
    """textures.bin: every layer resized to TEXTURE_SIZE squared (uvs are normalised, so the aspect does not
    matter), then box-filtered mips down to 1 px; mip-major, layer-major RGBA8."""
    if not layers:
        return None
    imgs = [None] * len(layers)
    for src, k in layers.items():
        im = tape_texture() if src == "tape" else Image.open(src)
        imgs[k] = im.convert("RGBA").resize((TEXTURE_SIZE, TEXTURE_SIZE), Image.LANCZOS)
    mips = TEXTURE_SIZE.bit_length()
    with open(out / "textures.bin", "wb") as f:
        for mip in range(mips):
            for k, im in enumerate(imgs):
                f.write(im.tobytes())
                imgs[k] = im.resize((max(1, im.width // 2),) * 2, Image.BOX)
    return {"size": TEXTURE_SIZE, "layers": len(imgs), "mips": mips}


# ---------- frames ----------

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


def real_frames(env, dataset: Path, picks: list[tuple[int, int]], out: Path, settled: bool, images: bool) -> tuple[list[list[float]], list[dict]]:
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
        if settled:
            drv = grip_rows[:, grip_adr.index(gadr)]
            d.qpos[grip_adr] = [np.interp(q, drv, grip_rows[:, j]) for j in range(len(grip_adr))]
        else:
            d.qpos[gadr] = q
        mujoco.mj_kinematics(m, d)
        frames.append(body_poses(m, d))
        for cam in CAMERAS if images else ():
            png = out / f"real_{k}_{cam}.png"
            if png.exists():
                continue
            key = f"videos/observation.images.{cam}"
            video = dataset / f"{key}/chunk-{e[key + '/chunk_index']:03d}/file-{e[key + '/file_index']:03d}.mp4"
            ts = e[key + "/from_timestamp"] + f / 20.0
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{ts:.4f}", "-i", str(video), "-frames:v", "1",
                            str(png)], check=True)
        info.append({"episode": ep, "frame": f, "state": state.tolist(), "task": e["tasks"][0]})
    d.qpos[:] = q0
    mujoco.mj_kinematics(m, d)
    return frames, info


# ---------- export ----------

def export(out: Path, demo: int, dataset: Path | None, picks: list[tuple[int, int]], fit: dict, images: bool = True) -> dict:
    """fit: benchmarks/real_fit.json, or `neutral_fit(levers)` for a scene before fitting. An existing
    real_<k>_<camera>.png in `out` is kept, so `out` must not hold frames of other picks."""
    lv = fit["levers"]
    for k, v in lv.items():
        if v not in LEVERS[k]:
            raise ValueError(f"lever {k}: {v!r} is not one of {LEVERS[k]}")
    out.mkdir(parents=True, exist_ok=True)
    QPOS.clear()
    env = make_env()
    m, d = env.model, env.data
    body_names = [m.body(b).name for b in range(m.nbody)]
    geoms, layers = scene_geoms(m, lv, fit["table_gain"])
    tri_offset = 0
    with open(out / "tris.bin", "wb") as f:
        for g in geoms:
            pos, nrm, col, uv = g.pop("tris")
            f.write(np.hstack([pos, nrm, col, uv]).astype("<f4").tobytes())
            g["tri_offset"], g["n_tri"] = tri_offset, len(pos) // 3
            tri_offset += g["n_tri"]
    textures = bake_textures(layers, out)
    if textures is not None:
        textures["srgb"] = lv["albedo"] == "srgb"
    cams = {}
    for name in CAMERAS:
        c = m.camera(name).id
        cams[name] = {"body": int(m.cam_bodyid[c]), "pos": m.cam_pos[c].tolist(), "quat": m.cam_quat[c].tolist(),
                      "fovy": float(m.cam_fovy[c])}
    if lv["cameras"] == "measured":
        cams = measured_cameras(body_names)
    frames = demo_frames(env, demo)
    source = [{"demo": t} for t in range(demo)]
    if dataset is not None:
        rf, info = real_frames(env, dataset, picks, out, lv["gripper"] == "settled", images)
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
        "task": PUBLIC_IDS[0], "lighting": lighting, "levers": lv, "seed": 0, "room": ROOM, "n_bodies": int(m.nbody),
        "geoms": geoms, "textures": textures, "texture_sources": {str(s): k for s, k in layers.items()},
        "cameras": cams, "body_names": body_names,
        "body_parent": [int(m.body_parentid[b]) for b in range(m.nbody)], "arm": arm,
        "znear": float(m.vis.map.znear * m.stat.extent), "zfar": float(m.vis.map.zfar * m.stat.extent),
        "frames": frames, "qpos": list(QPOS), "frame_source": source,
    }
    apply_fit(scene, fit)
    (out / "scene.json").write_text(json.dumps(scene))
    print(f"{len(geoms)} geoms, {tri_offset} triangles, {len(layers)} textures, {len(frames)} frames -> {out}", file=sys.stderr)
    return scene


def selftest() -> None:
    """The readers of photoreal's files against known facts of those files."""
    cams = measured_cameras([f"b{i}" for i in range(10)] + ["tool0"])
    assert cams["wrist"]["body"] == 10 and cams["left"]["body"] == 0
    # A camera looks along -z of its frame: both side cameras look down at the table from x > 0.9.
    for name in ("left", "right"):
        w, x, y, z = cams[name]["quat"]
        forward = -np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        assert cams[name]["pos"][0] > 0.9 and forward[0] < -0.4, (name, forward)
    cm = camera_model([1.0, 1.0, 1.0], {c: [1.0, 1.0, 1.0] for c in CAMERAS}, True, True)
    assert all(0.5 < cm["cameras"][c]["saturation"] < 1.5 and "auto" in cm["cameras"][c] for c in CAMERAS)
    layers: dict = {}
    geoms = photoreal_geoms({}, layers)
    by_name = {g["name"]: g for g in geoms if g["name"]}
    assert len(geoms) == 54 and len(layers) == 6
    pos, nrm, col, uv = by_name["fixture_body_visual"]["tris"]
    assert len(pos) == 13566 and np.allclose(np.linalg.norm(nrm, axis=1), 1, atol=1e-3)
    assert np.abs(pos).max() < 0.2, "the fixture mesh is a few centimetres across"
    pos, nrm, col, uv = by_name["room_real_cell_scan"]["tris"]
    assert 0 <= uv.min() and uv.max() <= 1 and uv.std() > 0.1, "the room scan carries real uvs"
    top, *tape = real_table([0.5, 0.5, 0.5], {})
    pos, nrm, col, uv = top["tris"]
    up = nrm[:, 2] > 0.5
    world = pos + top["pos"]
    assert np.allclose(world[up, 2], 0) and np.isclose(world[:, 0].min(), 0.07) and np.isclose(world[:, 1].max(), 1.29)
    # Top image row = far y edge, columns along +x.
    assert np.allclose(uv[up][np.argmax(world[up, 1] + world[up, 0])], [1, 0])
    assert len(tape) == 2 and all(np.allclose(t["tris"][0][:, 2], 0.0003) for t in tape)
    assert np.allclose(srgb_decode(np.array([0.0, 0.5, 1.0])), [0.0, 0.21404, 1.0], atol=1e-4)


if __name__ == "__main__":
    selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--demo", type=int, default=64)
    ap.add_argument("--real", type=Path, default=None)
    ap.add_argument("--picks", default="0:40,0:120,10:60,30:100")
    ap.add_argument("--episode", type=int, default=None, help="every frame of this real episode instead of --picks")
    ap.add_argument("--no-images", action="store_true", help="do not extract the real camera frames")
    ap.add_argument("--real-fit", type=Path, default=REAL_FIT,
                    help="appearance fitted on real frames (default benchmarks/real_fit.json)")
    ap.add_argument("--mujoco-look", action="store_true",
                    help="every lever at the organisers' / MuJoCo setting: its geometry bake, cameras, lights, linear output")
    a = ap.parse_args()
    fit = neutral_fit({k: v[0] for k, v in LEVERS.items()}) if a.mujoco_look else json.loads(a.real_fit.read_text())
    picks = [tuple(int(x) for x in p.split(":")) for p in a.picks.split(",")]
    if a.episode is not None:
        import pyarrow.parquet as pq
        length = next(e["length"] for e in pq.read_table(a.real / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
                      if e["episode_index"] == a.episode)
        picks = [(a.episode, f) for f in range(length)]
    export(a.out, a.demo, a.real, picks, fit, not a.no_images)
