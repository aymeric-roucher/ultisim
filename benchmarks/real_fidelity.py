"""Image fidelity of ultisim-render against REAL camera frames, held out by episode.

    env -u PYTHONPATH MUJOCO_GL=cgl .venv/bin/python benchmarks/real_fidelity.py tmp/fid > benchmarks/results_real_fidelity.json

Frames: the shared split /Users/aymeric/Documents/Code/DAVE/capture/eval_frames/manifest.json. Tuning uses the middle
frame of every train episode (75 frames); scores are on all 45 held-out frames, 3 cameras each, 640x360.

Configs: the default (every measured part of export_render_scene.PARTS), each part left out alone, and all left out. Each config is fitted on the train frames by Levenberg-Marquardt with a Huber
loss (people and hands in the real frames are outliers): one weight for all ambient terms, one per direct light, one
for the room emission (radiance is linear in them: one render per term, ULTISIM_LIGHT_SOLO); and the red and blue exposure gains
of photoreal's camera model (green too when the lights are not fitted). The fit model is photoreal's camera formula
in numpy (`camera`); the reported numbers come from the renderer with the fitted values exported.
The default's fit is written to benchmarks/real_fit.json when it beats the held-out MAE, SSIM and edge error recorded there.

Metrics: mean absolute error (grey levels), SSIM on luma (Gaussian window sigma 1.5) and the edge error (luma blurred
sigma 2, mean |gradient| difference). MuJoCo as rc_engine renders it is scored on the same frames. Images per
second: the second render of the 120-frame batch (360 images, readback included) in one `dump` process.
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
LUMA = np.array([0.2126, 0.7152, 0.0722])
N_PX = 1000  # pixels sampled per image for the fit
# The 12 x 7 grid the camera model's auto gains read (photoreal camera/apply_camera.py auto_gains), flat indices.
GRID = (((np.arange(7) + 0.5) / 7 * H).astype(int)[:, None] * W + ((np.arange(12) + 0.5) / 12 * W).astype(int)).ravel()


def srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def dump(scene: Path, out: Path, frames: list[int], solo: str | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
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


# ---------- model and fit ----------

def camera(lin: np.ndarray, grid: np.ndarray, cam_of_img: np.ndarray, model: dict, exposure: np.ndarray) -> np.ndarray:
    """photoreal's camera formula (camera/apply_camera.py stages 1 to 3). lin: (n_img, N, 3) radiance samples;
    grid: (n_img, 84, 3) radiance at each image's auto-exposure grid. Returns display values in [0, 1]."""
    c = [model["cameras"][CAMS[k]] for k in cam_of_img]
    k = lambda key: np.array([x["auto"][key] for x in c])
    m = grid.mean(1)
    rg, bg = m[:, 0] / m[:, 1], m[:, 2] / m[:, 1]
    auto = ((k("ref_luma") / (m @ LUMA)) ** k("alpha"))[:, None] * np.stack(
        [(k("ref_rg") / rg) ** k("beta_r"), np.ones_like(rg), (k("ref_bg") / bg) ** k("beta_b")], 1)
    gain = exposure * np.array([x["relative_gain"] for x in c]) * auto
    black, sat = (np.array([x[key] for x in c])[:, None, None] for key in ("black", "saturation"))
    l = black + (1 - black) * np.clip(lin * gain[:, None], 0, 1)
    y = (l @ LUMA)[..., None]
    return srgb(y + sat * (l - y))


def model_image(p: np.ndarray, d: dict, model: dict | None) -> np.ndarray:
    """p: weights of the light terms, then exposure (3). d: `lin` (terms, n_img, N, 3) radiance samples and `grid`
    likewise on GRID."""
    nb = d["lin"].shape[0]
    lin = np.tensordot(p[:nb], d["lin"], 1)
    if model is None:
        return np.clip(lin, 0, 1)
    return camera(lin, np.tensordot(p[:nb], d["grid"], 1), d["cam_of_img"], model, p[nb:])


def fit(p: np.ndarray, free: np.ndarray, d: dict, model: dict | None) -> np.ndarray:
    """Levenberg-Marquardt on the Huber loss (threshold 20 grey levels), parameters kept positive."""
    p = p.astype(np.float64).copy()
    idx = np.flatnonzero(free)
    delta = 20 / 255
    resid = lambda q: (model_image(q, d, model) - d["real"]).ravel()
    huber = lambda r: np.minimum(r ** 2, delta * (2 * np.abs(r) - delta)).sum()
    lam, r = 1e-2, resid(p)
    for _ in range(60 if idx.size else 0):
        wgt = delta / np.maximum(np.abs(r), delta)  # IRLS Huber weights
        J = np.empty((r.size, idx.size), np.float32)
        for j, k in enumerate(idx):
            q = p.copy()
            q[k] += 1e-3
            J[:, j] = (resid(q) - r) / 1e-3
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
    """The fit recovers known light weights and exposure from synthetic data through the camera
    formula; photoreal's cameras.json reads as expected; the metrics score an image against itself as perfect."""
    rng = np.random.default_rng(1)
    model = {"cameras": ex.read_versioned(ex.MEASURED / "camera_model.json")["cameras"]}
    u = lambda hi, *shape: rng.uniform(0, hi, shape)
    d = {"lin": u(0.2, 3, 6, 1500, 3), "grid": u(0.2, 3, 6, 84, 3), "cam_of_img": np.arange(6) % 3}
    truth = np.array([1.3, 0.7, 0.9, 0.8, 1.394, 1.9])
    d["real"] = model_image(truth, d, model)
    got = fit(np.array([1.0] * 3 + [0.924, 1.394, 1.724]), np.arange(6) != 4, d, model)
    assert np.abs(got - truth).max() < 0.02, f"fit does not recover the parameters: {got}"
    cams = ex.measured_cameras([f"b{i}" for i in range(10)] + ["tool0"])  # photoreal's file: wrist on tool0, sides fixed
    assert cams["wrist"]["body"] == 10 and all(cams[n]["body"] == 0 and cams[n]["pos"][0] > 0.9 for n in ("left", "right"))
    pic = u(1, 40, 50, 3).astype(np.float32)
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

def run(work: Path, name: str, off: tuple[str, ...], picks: list, train: list[int], test: list[int], real: dict) -> dict:
    """Fit the config on the train frames, export it with the fit, render and score it."""
    scene = work / "scene"
    exposure = ex.read_versioned(ex.MEASURED / "camera_model.json")["renderer_calibration"]["exposure_rgb"]
    export = lambda fit, off: ex.export(scene, 1, Path(real["dataset"]), picks, fit, off)
    sc = export({"emission": 1.0, "exposure_rgb": exposure}, (*off, "lights"))
    solos = ["ambient"] + [str(i) for i in range(int(sc["lighting"]["headlight"]["active"]) + len(sc["lighting"]["lights"]))]
    sel = np.random.default_rng(0).integers(0, H * W, size=(len(train) * 3, N_PX))
    px, grid = [], []
    for s in solos + ["emission"]:
        dump(scene, work / "basis", train, s)
        flat = [image(work / "basis" / f"us_{f}_{c}.png").reshape(-1, 3) for f in train for c in CAMS]
        px.append(np.stack([im[sel[i]] for i, im in enumerate(flat)]))
        grid.append(np.stack([im[GRID] for im in flat]))
        shutil.rmtree(work / "basis")
    d = {"lin": np.stack(px).astype(np.float64), "grid": np.stack(grid).astype(np.float64), "cam_of_img": np.arange(len(sel)) % 3,
         "real": np.stack([real["train"][i // 3, i % 3].reshape(-1, 3)[sel[i]] for i in range(len(sel))]).astype(np.float64)}
    nb = len(solos) + 1
    lights, model = "lights" not in off, sc.get("camera_model")
    free = np.array([lights] * nb + [model is not None, model is not None and not lights, model is not None])
    p = fit(np.array([1.0] * nb + exposure), free, d, model)
    fitted = {"light_weights": p[:nb - 1].tolist(), "emission": float(p[nb - 1]), "exposure_rgb": p[nb:].tolist()}
    export(fitted, off)
    out = work / f"final_{name}"
    timing = dump(scene, out, train + test)
    for f in out.glob("*.f32"):
        f.unlink()
    res = {"name": name, "off": off, "held_out": score(load(out, "us", test), real["test"]),
           "train": score(load(out, "us", train), real["train"]), "images_per_s": timing["images_per_s"],
           "loadavg_after_render": os.getloadavg()[0], "fitted": fitted}
    print(f"[fid] {name}: {res['held_out']}", file=sys.stderr, flush=True)
    return res


def main() -> None:
    selftest()
    work = Path(sys.argv[1])
    manifest = json.loads(MANIFEST.read_text())
    by_split = lambda s: [f for f in manifest["frames"] if f["split"] == s]
    mid = [sorted((f for f in by_split("train") if f["episode"] == e), key=lambda f: f["frame"])[1]
           for e in sorted({f["episode"] for f in by_split("train")})]
    picks = [(f["episode"], f["frame"]) for f in mid + by_split("held_out")]
    # Scene frame 0 is one demo frame; real pick k is scene frame 1 + k.
    train, test = list(range(1, 1 + len(mid))), list(range(1 + len(mid), 1 + len(picks)))
    current = json.loads(ex.REAL_FIT.read_text())
    with contextlib.redirect_stdout(sys.stderr):
        ex.export(work / "scene", 1, Path(manifest["dataset_root"]), picks, current, ex.PARTS)  # extracts the real frames
        import render_mujoco_bench as rmb  # MuJoCo as the organisers render it, same frames
        rmb.SCENE = work / "scene/scene.json"
        rmb.dump(work / "mujoco", W, H, train + test)
    real = {"dataset": manifest["dataset_root"], "train": load(work / "scene", "real", [k - 1 for k in train]),
            "test": load(work / "scene", "real", [k - 1 for k in test])}
    mujoco = score(load(work / "mujoco", "mj", test), real["test"])
    configs = [("default", ()), *((f"without_{p}", (p,)) for p in ex.PARTS), ("mujoco_look", ex.PARTS)]
    rows = [run(work, name, off, picks, train, test, real) for name, off in configs]
    best = rows[0]
    if all(best["held_out"][k] * s < current["held_out"][k] * s for k, s in (("mae", 1), ("ssim", -1), ("grad_err", 1))):
        ex.REAL_FIT.write_text(json.dumps({"format_version": 2, "what": "appearance fitted on train real frames by "
                                           "benchmarks/real_fidelity.py; export_render_scene.py applies it", **best["fitted"],
                                           "held_out": best["held_out"], "previous_held_out": current["held_out"]}, indent=1))
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True).stdout.strip()
    print(json.dumps({"hardware": f"laptop ({cpu}, {os.cpu_count()} logical CPUs), shared with other sessions",
                      "n_train_frames": len(train), "n_held_out_frames": len(test), "mujoco_rc_engine_held_out": mujoco,
                      "previous_default_held_out": current["held_out"], "configs": rows}, indent=1))


if __name__ == "__main__":
    main()
