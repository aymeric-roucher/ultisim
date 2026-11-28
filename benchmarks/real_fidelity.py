"""Image fidelity of ultisim-render against REAL camera frames, held-out by episode (capture/eval_frames rule).

    env -u PYTHONPATH MUJOCO_GL=cgl .venv/bin/python benchmarks/real_fidelity.py tmp/fid > benchmarks/results_real_fidelity.json

Frames: the shared split /Users/aymeric/Documents/Code/DAVE/capture/eval_frames/manifest.json. Tuning uses the middle
frame of every train episode (75 frames), scores are on all 45 held-out frames, 3 cameras each, 640x360.

Levers: `LEVERS` in export_render_scene.py, each with the organisers' / MuJoCo setting and the setting that follows
photoreal's measured data. The benchmark renders every lever at the second setting ("all levers"), then each lever
switched back alone, plus every lever at the first setting ("MuJoCo look"). What is fitted, on train frames only,
by Levenberg-Marquardt with a Huber loss (people and hands in the real frames are outliers):
- light weights (`fit_lights`): one weight for all ambient terms, one per direct light, one for the emission of the
  room scans. Radiance is linear in them, so the fit uses one render per term (ULTISIM_LIGHT_SOLO);
- the table gain (`table` = photoreal): photoreal's bake is de-lit but holds the phone's exposure, so the albedo is
  the bake times three gains. The fit separates table pixels by rendering every term with the table black too;
- the camera model's three exposure gains (`response` = camera_model), the numbers photoreal's file asks every
  renderer to refit. Green stays at photoreal's value while light weights are fitted (same degree of freedom);
- our per-camera gain residual for the left and wrist cameras (`residual`); the right camera is photoreal's
  reference. Saturation, black level, auto exposure, white balance, PSF and sharpening stay photoreal's.
The fit model is photoreal's camera formula in numpy (`camera`, checked in `selftest`); the reported numbers come
from the renderer itself with the fitted values written into the scene.

Selection, on TRAIN only: a lever keeps its second setting unless switching it back does not worsen any of the
three train metrics by more than its margin (`MARGINS`). When the selected config beats the current default
(the `held_out` numbers recorded in benchmarks/real_fit.json) on held-out MAE, SSIM and edge error, it is written
to benchmarks/real_fit.json, which the exporter applies by default.

Metrics: mean absolute error (grey levels), SSIM on luma (Gaussian window sigma 1.5) and the blurred-gradient
("edge") error (luma blurred sigma 2, mean |gradient| difference), robust to small misalignment. MuJoCo
(rc_engine cameras and lighting, as the organisers render) is scored on the same frames. Images per second: the
second render of the 120-frame batch (360 images, readback included, no file writing) in one `dump` process.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import export_render_scene as ex  # noqa: E402

RENDER = str(ROOT / "render/target/release/ultisim_render")
MANIFEST = Path("/Users/aymeric/Documents/Code/DAVE/capture/eval_frames/manifest.json")
CAMS = ex.CAMERAS
W, H = 640, 360
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
LUMA = np.array([0.2126, 0.7152, 0.0722])
# Levers decided when the scene is exported; the others only change the fit or the renderer flags.
EXPORT_LEVERS = ("geometry", "albedo", "room", "table", "cameras", "gripper")
# A lever is switched back when that does not worsen train MAE, SSIM or edge error by more than these.
MARGINS = {"mae": 0.1, "ssim": 0.002, "grad_err": 0.01}
N_PX = 1000  # pixels sampled per image for the fit


def srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


# ---------- scenes and renders ----------

def variant(src: Path, dst: Path, sc: dict, table_rgb: list[float] | None) -> None:
    """A scene directory sharing `src`'s textures and frames, with scene.json `sc` and, when `table_rgb` is given,
    the real table top's vertex colour set to it."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    if (src / "textures.bin").exists():
        os.symlink((src / "textures.bin").resolve(), dst / "textures.bin")
    if table_rgb is None:
        os.symlink((src / "tris.bin").resolve(), dst / "tris.bin")
    else:
        tris = np.fromfile(src / "tris.bin", "<f4").reshape(-1, 11)
        g = next(g for g in sc["geoms"] if g["name"] == "table_top_real")
        tris[g["tri_offset"] * 3:(g["tri_offset"] + g["n_tri"]) * 3, 6:9] = table_rgb
        tris.tofile(dst / "tris.bin")
    (dst / "scene.json").write_text(json.dumps(sc))


def dump(scene: Path, out: Path, frames: list[int], cfg: dict, solo: str | None = None) -> dict:
    env = {**ENV, "ULTISIM_SHADOW": "2048" if cfg["shadows"] else "0", "ULTISIM_SUPERSAMPLE": str(cfg["ss"]),
           "ULTISIM_DUMP_DEPTH": "0"}
    if solo is not None:
        env["ULTISIM_LIGHT_SOLO"] = solo
    r = subprocess.run([RENDER, "dump", str(scene), str(out), str(W), str(H), ",".join(map(str, frames)), "viewport"],
                       check=True, env=env, capture_output=True, text=True)
    return json.loads(r.stdout)


def image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), np.float32) / 255


def load(d: Path, prefix: str, frames: list[int]) -> np.ndarray:
    """(frames, cams, H, W, 3) float in [0, 1]."""
    return np.stack([np.stack([image(d / f"{prefix}_{f}_{c}.png") for c in CAMS]) for f in frames])


def grid_index() -> np.ndarray:
    """Flat pixel indices of the 12 x 7 grid the camera model's auto gains read (apply_camera.py auto_gains)."""
    ys = ((np.arange(7) + 0.5) / 7 * H).astype(int)
    xs = ((np.arange(12) + 0.5) / 12 * W).astype(int)
    return (ys[:, None] * W + xs[None, :]).ravel()


# ---------- model and fit ----------

def camera(lin: np.ndarray, grid: np.ndarray, cam: np.ndarray, img: np.ndarray, cam_of_img: np.ndarray, model: dict,
           exposure: np.ndarray, residual: np.ndarray) -> np.ndarray:
    """photoreal's camera formula (camera/apply_camera.py stages 1 to 3) on sampled pixels. lin: (N, 3) radiance;
    grid: (n_img, 84, 3) radiance at each image's auto-exposure grid; cam, img: (N,) camera and image index of each
    sample; residual: (3 cameras, 3) our gain residual. Returns display values in [0, 1]."""
    c = [model["cameras"][n] for n in CAMS]
    gain = exposure * np.array([x["relative_gain"] for x in c]) * residual  # (3, 3)
    g = gain[cam]
    if model["auto"]:
        a = [x["auto"] for x in c]
        k = lambda key: np.array([x[key] for x in a])[cam_of_img]
        m = grid.mean(1)
        lum = np.maximum(m @ LUMA, 1e-6)
        rg = np.maximum(m[:, 0] / np.maximum(m[:, 1], 1e-6), 1e-6)
        bg = np.maximum(m[:, 2] / np.maximum(m[:, 1], 1e-6), 1e-6)
        ae = (k("ref_luma") / lum) ** k("alpha")
        auto = ae[:, None] * np.stack([(k("ref_rg") / rg) ** k("beta_r"), np.ones_like(rg), (k("ref_bg") / bg) ** k("beta_b")], 1)
        g = g * auto[img]
    black = np.array([x["black"] for x in c])[cam][:, None]
    sat = np.array([x["saturation"] for x in c])[cam][:, None]
    l = black + (1 - black) * np.clip(lin * g, 0, 1)
    y = (l @ LUMA)[:, None]
    return srgb(y + sat * (l - y))


class Data:
    """Sampled pixels of the train frames: per light term, the radiance without the table and of the table alone."""

    def __init__(self, rest: np.ndarray, table: np.ndarray, grid_rest: np.ndarray, grid_table: np.ndarray,
                 real: np.ndarray, cam: np.ndarray, img: np.ndarray, cam_of_img: np.ndarray):
        self.rest, self.table, self.grid_rest, self.grid_table = rest, table, grid_rest, grid_table
        self.real, self.cam, self.img, self.cam_of_img = real, cam, img, cam_of_img


def model_image(p: np.ndarray, d: Data, model: dict | None) -> np.ndarray:
    """p: light weights (n terms), table gain (3), exposure (3), residual left (3), residual wrist (3)."""
    nb = d.rest.shape[0]
    w, tg, exposure = p[:nb], p[nb:nb + 3], p[nb + 3:nb + 6]
    lin = np.tensordot(w, d.rest, 1) + np.tensordot(w, d.table, 1) * tg
    if model is None:
        return np.clip(lin, 0, 1)
    grid = np.tensordot(w, d.grid_rest, 1) + np.tensordot(w, d.grid_table, 1) * tg
    residual = np.ones((3, 3))
    residual[CAMS.index("left")], residual[CAMS.index("wrist")] = p[nb + 6:nb + 9], p[nb + 9:nb + 12]
    return camera(lin, grid, d.cam, d.img, d.cam_of_img, model, exposure, residual)


def fit(p: np.ndarray, free: np.ndarray, d: Data, model: dict | None) -> np.ndarray:
    """Levenberg-Marquardt on the Huber loss (threshold 20 grey levels), parameters kept positive."""
    p = p.astype(np.float64).copy()
    idx = np.flatnonzero(free)
    if idx.size == 0:
        return p
    delta = 20 / 255
    resid = lambda q: (model_image(q, d, model) - d.real).ravel()
    huber = lambda r: np.minimum(r ** 2, delta * (2 * np.abs(r) - delta)).sum()
    lam, r = 1e-2, resid(p)
    for _ in range(60):
        wgt = delta / np.maximum(np.abs(r), delta)  # IRLS Huber weights
        J = np.empty((r.size, idx.size), np.float32)
        for j, k in enumerate(idx):
            h = 1e-3 * max(1.0, abs(p[k]))
            q = p.copy()
            q[k] += h
            J[:, j] = (resid(q) - r) / h
        Jw = J * wgt[:, None]
        A, g = J.T @ Jw, Jw.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -g)
            q = p.copy()
            q[idx] = np.clip(q[idx] + step, 0.0, 1e3)
            rq = resid(q)
            if huber(rq) < huber(r):
                p, r, lam = q, rq, lam / 3
                break
            lam *= 4
            if lam > 1e6:
                return p
        if np.abs(step).max() < 1e-4:
            break
    return p


def selftest() -> None:
    """The vectorised camera formula equals a line-by-line transcription of photoreal's reference
    (camera/apply_camera.py: auto_gains and stages 1 to 3) on a random image; the fit recovers known weights, table gain, exposure and residuals from synthetic data; the metrics
    score an image against itself as perfect."""
    ex.selftest()
    rng = np.random.default_rng(1)
    model = ex.camera_model([0.9, 1.4, 1.7], {c: [1.0, 1.0, 1.0] for c in CAMS}, True, False)
    lin_img = rng.uniform(0, 0.5, (H, W, 3))
    for ci, name in enumerate(CAMS):
        c = model["cameras"][name]
        flat = lin_img.reshape(-1, 3)
        got = camera(flat, flat[grid_index()][None], np.full(len(flat), ci), np.zeros(len(flat), int), np.array([ci]),
                     model, np.array(model["exposure_rgb"]), np.ones((3, 3)))
        m = flat[grid_index()].mean(0)
        a = c["auto"]
        gain = np.array(model["exposure_rgb"]) * c["relative_gain"] * (a["ref_luma"] / (m @ LUMA)) ** a["alpha"] * np.array(
            [(a["ref_rg"] / (m[0] / m[1])) ** a["beta_r"], 1.0, (a["ref_bg"] / (m[2] / m[1])) ** a["beta_b"]])
        l = c["black"] + (1 - c["black"]) * np.clip(flat * gain, 0, 1)
        y = (l @ LUMA)[:, None]
        assert np.abs(got - srgb(y + c["saturation"] * (l - y))).max() < 1e-9, name
    n_img, n = 6, 6 * 1500
    img = np.repeat(np.arange(n_img), n // n_img)
    cam_of_img = np.arange(n_img) % 3
    d = Data(rng.uniform(0, 0.2, (3, n, 3)), rng.uniform(0, 0.1, (3, n, 3)) * (rng.uniform(size=(n, 1)) < 0.3),
             rng.uniform(0, 0.2, (3, n_img, 84, 3)), rng.uniform(0, 0.1, (3, n_img, 84, 3)), None, cam_of_img[img], img, cam_of_img)
    truth = np.array([1.3, 0.7, 0.9, 0.3, 0.4, 0.5, 0.8, 1.394, 1.9, 1.1, 0.9, 1.2, 0.8, 1.0, 1.1])
    d.real = model_image(truth, d, model)
    start = np.array([1.0] * 3 + [1.0] * 3 + [0.924, 1.394, 1.724] + [1.0] * 6)
    free = np.ones(15, bool)
    free[7] = False
    got = fit(start, free, d, model)
    assert np.abs(model_image(got, d, model) - d.real).max() < 2e-3, "fit does not reproduce"
    assert np.abs(got - truth).max() < 0.02, f"fit does not recover the parameters: {got}"
    pic = rng.uniform(0, 1, (40, 50, 3)).astype(np.float32)
    m = metrics(pic, pic)
    assert m["mae"] == 0 and abs(m["ssim"] - 1) < 1e-6 and m["grad_err"] == 0, m


# ---------- metrics ----------

def gauss_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur of a 2D image, edges repeated."""
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    for axis in (1, 0):
        pad = np.pad(x, [(r, r) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        n = x.shape[axis]
        x = sum(k[i] * np.take(pad, np.arange(i, i + n), axis) for i in range(2 * r + 1))
    return x


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: (H, W, 3) in [0, 1]. MAE in grey levels, SSIM on luma, blurred-gradient error in grey levels."""
    la, lb = a @ LUMA.astype(np.float32), b @ LUMA.astype(np.float32)
    mu_a, mu_b = gauss_blur(la, 1.5), gauss_blur(lb, 1.5)
    va = gauss_blur(la * la, 1.5) - mu_a ** 2
    vb = gauss_blur(lb * lb, 1.5) - mu_b ** 2
    cov = gauss_blur(la * lb, 1.5) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    ga, gb = gauss_blur(la, 2.0), gauss_blur(lb, 2.0)
    grad = lambda g: np.hypot(np.gradient(g, axis=0), np.gradient(g, axis=1))
    return {"mae": float(np.abs(a - b).mean() * 255), "ssim": float(ssim.mean()),
            "grad_err": float(np.abs(grad(ga) - grad(gb)).mean() * 255)}


def score(imgs: np.ndarray, real: np.ndarray) -> dict:
    per = [metrics(imgs[i, c], real[i, c]) for i in range(len(imgs)) for c in range(3)]
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    for c, name in enumerate(CAMS):
        out[f"mae_{name}"] = float(np.mean([per[i * 3 + c]["mae"] for i in range(len(imgs))]))
    return out


# ---------- main ----------

class Bench:
    def __init__(self, work: Path):
        self.work = work
        frames = json.loads(MANIFEST.read_text())
        self.dataset = Path(frames["dataset_root"])
        train = [f for f in frames["frames"] if f["split"] == "train"]
        mid = [sorted((f for f in train if f["episode"] == e), key=lambda f: f["frame"])[1]
               for e in sorted({f["episode"] for f in train})]
        held = [f for f in frames["frames"] if f["split"] == "held_out"]
        self.picks = [(f["episode"], f["frame"]) for f in mid + held]
        # Scene frame 0 is one demo frame; real pick k is scene frame 1 + k.
        self.train = list(range(1, 1 + len(mid)))
        self.test = list(range(1 + len(mid), 1 + len(mid) + len(held)))
        self.frames_dir: Path | None = None
        self.real_tr = self.real_te = None

    def scene(self, cfg: dict) -> Path:
        """The exported scene of `cfg`'s export levers, before any fitting (cached by those levers)."""
        d = self.work / ("scene_" + "_".join(str(cfg[k]) for k in EXPORT_LEVERS))
        if not (d / "scene.json").exists():
            d.mkdir(parents=True, exist_ok=True)
            if self.frames_dir is not None:  # the real frames are extracted once
                for f in self.frames_dir.glob("real_*.png"):
                    if not (d / f.name).exists():
                        os.symlink(f.resolve(), d / f.name)
            with contextlib.redirect_stdout(sys.stderr):
                ex.export(d, 1, self.dataset, self.picks, ex.neutral_fit({k: cfg[k] for k in ex.LEVERS}))
        if self.frames_dir is None:
            self.frames_dir = d
            real = lambda ks: np.stack([np.stack([image(d / f"real_{k - 1}_{c}.png") for c in CAMS]) for k in ks])
            self.real_tr, self.real_te = real(self.train), real(self.test)
        return d

    def fit_config(self, name: str, cfg: dict, src: Path, sc: dict) -> dict:
        """Fit `cfg`'s free parameters on the train frames; returns the fit in real_fit.json's form."""
        real_table = cfg["table"] == "photoreal"
        direct = int(sc["lighting"]["headlight"]["active"]) + len(sc["lighting"]["lights"])
        solos = ["ambient"] + [str(i) for i in range(direct)] + (["emission"] if cfg["room"] == "emissive" else [])
        neutral = {k: v for k, v in sc.items() if k != "camera_model"}
        rng = np.random.default_rng(0)
        sel = rng.integers(0, H * W, size=(len(self.train), 3, N_PX))
        grid = grid_index()

        def sample(table_rgb: list[float] | None, tag: str) -> tuple[np.ndarray, np.ndarray]:
            px, gr = [], []
            for s in solos:
                sdir, ddir = self.work / f"fit_{name}_{tag}", self.work / f"basis_{name}_{tag}_{s}"
                variant(src, sdir, neutral, table_rgb)
                dump(sdir, ddir, self.train, cfg, s)
                flat = [image(ddir / f"us_{f}_{c}.png").reshape(-1, 3) for f in self.train for c in CAMS]
                px.append(np.concatenate([im[sel[i // 3, i % 3]] for i, im in enumerate(flat)]))
                gr.append(np.stack([im[grid] for im in flat]))
                shutil.rmtree(ddir)
            return np.stack(px).astype(np.float64), np.stack(gr).astype(np.float64)

        full, grid_full = sample(None, "full")
        rest, grid_rest = sample([0.0, 0.0, 0.0], "notable") if real_table else (full, grid_full)
        n_img = len(self.train) * 3
        img = np.repeat(np.arange(n_img), N_PX)
        cam_of_img = np.arange(n_img) % 3
        real = np.concatenate([self.real_tr[i, c].reshape(-1, 3)[sel[i, c]] for i in range(len(self.train)) for c in range(3)])
        d = Data(rest, full - rest, grid_rest, grid_full - grid_rest, real.astype(np.float64), cam_of_img[img], img, cam_of_img)
        nb = len(solos)
        model = sc.get("camera_model")
        start = ex.neutral_fit(cfg)
        p = np.array([1.0] * nb + [1.0] * 3 + start["exposure_rgb"] + [1.0] * 6)
        free = np.zeros(len(p), bool)
        free[:nb] = cfg["fit_lights"]
        free[nb:nb + 3] = real_table
        if model is not None:
            free[nb + 3:nb + 6] = [True, not cfg["fit_lights"], True]
            free[nb + 6:] = cfg["residual"]
        p = fit(p, free, d, model)
        emission = float(p[nb - 1]) if cfg["room"] == "emissive" else 1.0
        return {"levers": {k: cfg[k] for k in ex.LEVERS}, "light_weights": p[:1 + direct].tolist(),
                "emission": [emission] * 3, "exposure_rgb": p[nb + 3:nb + 6].tolist(),
                "residual_gain": {"wrist": p[nb + 9:nb + 12].tolist(), "left": p[nb + 6:nb + 9].tolist(), "right": [1.0, 1.0, 1.0]},
                "table_gain": p[nb:nb + 3].tolist()}

    def run(self, name: str, cfg: dict) -> dict:
        src = self.scene(cfg)
        sc = json.loads((src / "scene.json").read_text())
        fitted = self.fit_config(name, cfg, src, sc)
        final = {k: v for k, v in sc.items() if k != "camera_model"}
        ex.apply_fit(final, fitted)
        sdir, ddir = self.work / f"final_scene_{name}", self.work / f"final_{name}"
        variant(src, sdir, final, fitted["table_gain"] if cfg["table"] == "photoreal" else None)
        timing = dump(sdir, ddir, self.train + self.test, cfg)
        res = {"name": name, **cfg, "held_out": score(load(ddir, "us", self.test), self.real_te),
               "train": score(load(ddir, "us", self.train), self.real_tr), "images_per_s": timing["images_per_s"],
               "loadavg_after_render": list(os.getloadavg()), "fitted": fitted}
        print(f"[fid] {name}: held-out {res['held_out']} train {res['train']}", file=sys.stderr, flush=True)
        return res


def contact_sheet(work: Path, names: list[str], frames: list[int], out: Path, scale: int = 2) -> None:
    """One block per frame: a row of the three real camera frames, then one row per config in `names`
    (`mujoco`, `before` for a directory of the previous default's renders, or a config name)."""
    real_dir = next(work.glob("scene_*"))
    w, h = W // scale, H // scale
    rows = []
    for f in frames:
        rows.append([real_dir / f"real_{f - 1}_{c}.png" for c in CAMS])
        for n in names:
            prefix, d = ("mj", work / "mujoco") if n == "mujoco" else ("us", work / n if (work / n).exists() else work / f"final_{n}")
            rows.append([d / f"{prefix}_{f}_{c}.png" for c in CAMS])
    sheet = Image.new("RGB", (3 * w, len(rows) * h))
    for i, row in enumerate(rows):
        for j, p in enumerate(row):
            sheet.paste(Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS), (j * w, i * h))
    sheet.save(out)


def main() -> None:
    selftest()
    work = Path(sys.argv[1])
    work.mkdir(parents=True, exist_ok=True)
    b = Bench(work)
    all_on = {k: v[1] for k, v in ex.LEVERS.items()}
    all_off = {k: v[0] for k, v in ex.LEVERS.items()}
    rows = [b.run("all_levers", all_on), b.run("mujoco_look", all_off)]
    for k in ex.LEVERS:
        rows.append(b.run(f"all_levers_minus_{k}", {**all_on, k: all_off[k]}))

    # MuJoCo as the organisers render it (rc_engine cameras, lights and shadows), same frames.
    import render_mujoco_bench as rmb
    rmb.SCENE = b.scene(all_off) / "scene.json"
    mj_dir = work / "mujoco"
    with contextlib.redirect_stdout(sys.stderr):
        rmb.dump(mj_dir, W, H, b.train + b.test)
    for f in mj_dir.glob("*.depth.f32"):
        f.unlink()
    mujoco_scores = {"held_out": score(load(mj_dir, "mj", b.test), b.real_te), "train": score(load(mj_dir, "mj", b.train), b.real_tr)}
    print(f"[fid] mujoco: held-out {mujoco_scores['held_out']}", file=sys.stderr, flush=True)

    # Selection on TRAIN only.
    full = rows[0]["train"]
    selected = dict(all_on)
    for k in ex.LEVERS:
        back = next(r for r in rows if r["name"] == f"all_levers_minus_{k}")["train"]
        worse = {"mae": back["mae"] - full["mae"], "ssim": full["ssim"] - back["ssim"], "grad_err": back["grad_err"] - full["grad_err"]}
        if all(worse[m] <= MARGINS[m] for m in MARGINS):
            selected[k] = all_off[k]
    sel = b.run("selected_on_train", selected)
    rows.append(sel)
    current = json.loads(ex.REAL_FIT.read_text())
    cur = current["held_out"]
    wins = sel["held_out"]["mae"] < cur["mae"] and sel["held_out"]["ssim"] > cur["ssim"] and sel["held_out"]["grad_err"] < cur["grad_err"]
    if wins:
        ex.REAL_FIT.write_text(json.dumps({
            "format_version": 2, "what": "renderer appearance fitted on train real frames (benchmarks/real_fidelity.py); "
            "export_render_scene.py applies it by default", **sel["fitted"], "held_out": sel["held_out"],
            "previous_default_held_out": cur}, indent=1))
    print(json.dumps({"hardware": hardware(), "split": "capture/eval_frames manifest (held out: episode < 59 and % 4 == 1)",
                      "n_train_frames": len(b.train), "n_held_out_frames": len(b.test), "cameras": CAMS,
                      "mujoco_rc_engine": mujoco_scores, "previous_default_held_out": cur,
                      "selected_becomes_default": wins, "configs": rows}, indent=1))


def hardware() -> dict:
    q = lambda k: subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, check=True).stdout.strip()
    return {"label": "laptop (Apple M4), shared with other sessions", "cpu": q("machdep.cpu.brand_string"),
            "logical_cpus": int(q("hw.ncpu")), "loadavg_at_end": list(os.getloadavg())}


if __name__ == "__main__":
    main()
