"""Image fidelity of ultisim-render against REAL camera frames, held-out by episode (capture/eval_frames rule).

    env -u PYTHONPATH .venv/bin/python benchmarks/real_fidelity.py tmp/fid_scene tmp/fid > benchmarks/results_real_fidelity.json

<scene> is benchmarks/export_render_scene.py output with --demo 1 --no-real-fit, real picks from the shared split
and --photoreal-table (the real tabletop is the last geom). When the train-selected config beats the current
default on held-out MAE and SSIM, it is written to benchmarks/real_fit.json, which the exporter then applies. Levers, each switched on and off against the best config:
- cameras: the organisers' side cameras, or photoreal's calibrated ones (photoreal/corrections.json, read only;
  base frame + base_z 0.187; the wrist mount stays the organisers', as photoreal recommends);
- table: the organisers' flat table colour, or the real tabletop (photoreal's back-projected views and tape);
- lights: MuJoCo's light intensities, or intensities fitted on train frames (ambient, headlight, key, fill);
- response: linear output as MuJoCo, or a per-camera response fitted on train frames, started from photoreal's
  camera_model.js colour stage (gain, saturation, black): c = gain (Y + s (lin - Y)) + black, then sRGB;
- shadows: off, or 2048 px shadow maps;
- supersampling: 1 or 2 x 2 samples per pixel.
The selected config keeps a lever only if removing it raises the TRAIN error by more than 0.1 grey levels.
Light intensities and response are fitted together by Levenberg-Marquardt with a Huber loss (people and hands in
the real frames are outliers) on the train frames; images are linear in light intensities, so the fit uses one
render per light term (ULTISIM_LIGHT_SOLO) and the final numbers come from the renderer itself with the fitted
values written into the scene. Metrics on held-out frames: mean absolute error (grey levels), SSIM on luma
(Gaussian window sigma 1.5) and the blurred-gradient error (luma blurred sigma 2, mean |grad| difference),
robust to small misalignment. MuJoCo (rc_engine cameras and lighting, as the organisers render) is scored on the
same frames.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from eval_frames import held_out  # noqa: E402

RENDER = str(ROOT / "render/target/release/ultisim_render")
PHOTOREAL = Path("/Users/aymeric/Documents/Code/DAVE/photoreal")
CAMS = ("wrist", "left", "right")
W, H = 640, 360
BASE_Z = 0.187
# photoreal web/src/camera_model.js colour stage (28 Nov), the starting point of the response fit.
PHOTOREAL_COLOUR = {"left": ([0.598, 0.571, 0.700], 0.949, 0.0046), "right": ([0.649, 0.788, 0.921], 0.927, 0.0054),
                    "wrist": ([0.847, 0.809, 0.945], 1.345, 0.0071)}
ENV = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def xyaxes_quat(ax: list[float]) -> list[float]:
    x, y = np.asarray(ax[:3], float), np.asarray(ax[3:], float)
    x /= np.linalg.norm(x)
    y -= x * (x @ y)
    y /= np.linalg.norm(y)
    m = np.stack([x, y, np.cross(x, y)], 1)
    w = np.sqrt(max(1e-12, 1 + m.trace())) / 2
    q = np.array([w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)])
    return (q / np.linalg.norm(q)).tolist()


def apply_fit(sc: dict, light_weights: list[float], camera_response: dict | None) -> None:
    """Scale the scene's lights by fitted weights (w[0]: every ambient term; w[1 + i]: the direct term of light i,
    headlight first when active) and set the fitted camera response."""
    lt = sc["lighting"]
    hl = lt["headlight"]
    w = light_weights
    hl["ambient"] = [v * w[0] for v in hl["ambient"]]
    for l in lt["lights"]:
        l["ambient"] = [v * w[0] for v in l["ambient"]]
    direct = ([hl] if hl["active"] else []) + lt["lights"]
    assert len(w) == 1 + len(direct), "light weights do not match the scene's lights"
    for i, l in enumerate(direct):
        l["diffuse"] = [v * w[1 + i] for v in l["diffuse"]]
        l["specular"] = [v * w[1 + i] for v in l["specular"]]
    if camera_response is not None:
        sc["camera_response"] = camera_response


def calibrate_cameras(sc: dict) -> None:
    """Side cameras from photoreal's calibration (corrections.json, base frame + base_z), wrist unchanged."""
    corr = json.loads((PHOTOREAL / "corrections.json").read_text())["side_cameras"]
    for name in ("left", "right"):
        c = corr[name]
        p = c["pos_base_frame"]
        sc["cameras"][name].update({"body": 0, "pos": [p[0], p[1], p[2] + BASE_Z], "quat": xyaxes_quat(c["xyaxes"]),
                                    "fovy": c["fovy"]})


def make_scene(src: Path, dst: Path, table: bool, calibrated: bool) -> dict:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    sc = json.loads((src / "scene.json").read_text())
    tris = (src / "tris.bin").read_bytes()
    assert sc["geoms"][-1]["name"] == "table_top_real", "export with --photoreal-table"
    if not table:
        g = sc["geoms"].pop()
        tris = tris[:g["tri_offset"] * 3 * 9 * 4]
    if calibrated:
        calibrate_cameras(sc)
    (dst / "tris.bin").write_bytes(tris)
    for f in src.glob("real_*.png"):
        os.symlink(f.resolve(), dst / f.name)
    (dst / "scene.json").write_text(json.dumps(sc))
    return sc


def dump(scene: Path, out: Path, frames: list[int], shadow: int, ss: int, solo: str | None = None) -> float:
    env = {**ENV, "ULTISIM_SHADOW": str(shadow), "ULTISIM_SUPERSAMPLE": str(ss)}
    if solo is not None:
        env["ULTISIM_LIGHT_SOLO"] = solo
    t = time.perf_counter()
    subprocess.run([RENDER, "dump", str(scene), str(out), str(W), str(H), ",".join(map(str, frames)), "viewport"],
                   check=True, env=env, capture_output=True)
    return time.perf_counter() - t


def load(d: Path, prefix: str, frames: list[int]) -> np.ndarray:
    """(frames, cams, H, W, 3) float in [0, 1]."""
    return np.stack([np.stack([np.asarray(Image.open(d / f"{prefix}_{f}_{c}.png").convert("RGB"), np.float32) / 255
                               for c in CAMS]) for f in frames])


def load_real(scene: Path, ks: list[int]) -> np.ndarray:
    return np.stack([np.stack([np.asarray(Image.open(scene / f"real_{k}_{c}.png").convert("RGB").resize((W, H), Image.BILINEAR),
                                          np.float32) / 255 for c in CAMS]) for k in ks])


# ---------- model and fit ----------

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)


def apply(params: np.ndarray, bases: np.ndarray, cam: np.ndarray, fit_lights: bool, response: bool) -> np.ndarray:
    """bases: (n_basis, N, 3) linear; cam: (N,) camera index. Returns display values in [0, 1]."""
    nb = bases.shape[0]
    w = params[:nb] if fit_lights else np.ones(nb, np.float32)
    lin = np.tensordot(w, bases, 1)
    if not response:
        return np.clip(lin, 0, 1)
    p = params[nb:].reshape(3, 7)[cam]  # gain3, sat, black3
    y = lin @ LUMA
    c = p[:, :3] * (y[:, None] + p[:, 3:4] * (lin - y[:, None])) + p[:, 4:7]
    return srgb(c)


def fit(bases: np.ndarray, real: np.ndarray, cam: np.ndarray, fit_lights: bool, response: bool) -> np.ndarray:
    nb = bases.shape[0]
    p = [1.0] * nb
    for c in CAMS:
        g, s, b = PHOTOREAL_COLOUR[c]
        p += [*g, s, b, b, b]
    p = np.array(p, np.float64)
    free = np.array([fit_lights] * nb + [response] * 21)
    # Physical bounds, enforced by projection after each step: light intensities >= 0, saturation 0.5..1.6
    # (photoreal's measured range is 0.93..1.35), black level 0..0.08, gains 0.05..3.
    lo = np.array([0.0] * nb + [0.05, 0.05, 0.05, 0.5, 0.0, 0.0, 0.0] * 3)
    hi = np.array([20.0] * nb + [3.0, 3.0, 3.0, 1.6, 0.08, 0.08, 0.08] * 3)
    if not free.any():
        return p
    delta = 20 / 255  # Huber threshold: 20 grey levels

    def resid(q: np.ndarray) -> np.ndarray:
        return (apply(q.astype(np.float32), bases, cam, fit_lights, response) - real).ravel()

    lam = 1e-2
    r = resid(p)
    for it in range(40):
        a = np.abs(r)
        wgt = delta / np.maximum(a, delta)  # IRLS Huber weights
        idx = np.flatnonzero(free)
        J = np.empty((r.size, idx.size), np.float32)
        for j, k in enumerate(idx):
            h = 1e-3 * max(1.0, abs(p[k]))
            q = p.copy()
            q[k] += h
            J[:, j] = (resid(q) - r) / h
        Jw = J * wgt[:, None]
        A = J.T @ Jw
        gvec = Jw.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-9), -gvec)
            q = p.copy()
            q[idx] += step
            q = np.clip(q, lo, hi)
            rq = resid(q)
            if (np.minimum(rq ** 2, delta * (2 * np.abs(rq) - delta)) * 1).sum() < (np.minimum(r ** 2, delta * (2 * a - delta))).sum():
                p, r, lam = q, rq, lam / 3
                break
            lam *= 4
            if lam > 1e6:
                return p
        if np.abs(step).max() < 1e-4:
            break
    return p


def selftest() -> None:
    """The fit recovers known light weights and responses from synthetic data, and the metrics score an image
    against itself as perfect."""
    rng = np.random.default_rng(1)
    bases = rng.uniform(0, 0.4, (3, 6000, 3)).astype(np.float32)
    cam = np.repeat(np.arange(3), 2000)
    truth = np.array([1.3, 0.7, 0.9] + [0.8, 0.7, 0.9, 1.1, 0.01, 0.02, 0.0] * 3)
    real = apply(truth.astype(np.float32), bases, cam, True, True)
    got = fit(bases, real, cam, True, True)
    assert np.abs(apply(got.astype(np.float32), bases, cam, True, True) - real).max() < 2e-3, "fit does not reproduce"
    img = rng.uniform(0, 1, (40, 50, 3)).astype(np.float32)
    m = metrics(img, img)
    assert m["mae"] == 0 and abs(m["ssim"] - 1) < 1e-6 and m["grad_err"] == 0, m


# ---------- metrics ----------

def gauss_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    x = np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, "valid"), -1, x)
    return np.apply_along_axis(lambda v: np.convolve(np.pad(v, r, mode="edge"), k, "valid"), -2, x)


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: (H, W, 3) in [0, 1]. MAE in grey levels, SSIM on luma, blurred-gradient error in grey levels."""
    la, lb = a @ LUMA, b @ LUMA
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

def run_config(src: Path, work: Path, cfg: dict, train: list[int], test: list[int], ks: dict, real_tr: np.ndarray,
               real_te: np.ndarray) -> dict:
    name = cfg["name"]
    sdir = work / f"scene_{name}"
    sc = make_scene(src, sdir, cfg["table"], cfg["cameras"] == "calibrated")
    shadow, ss = (2048 if cfg["shadows"] else 0), cfg["ss"]
    n_lights = int(sc["lighting"]["headlight"]["active"]) + len(sc["lighting"]["lights"])
    fit_lights, response = cfg["fit_lights"], cfg["response"]
    params = None
    if fit_lights or response:
        solos = ["ambient"] + [str(i) for i in range(n_lights)]
        bases = []
        for s in solos:
            d = work / f"basis_{name}_{s}"
            dump(sdir, d, train, shadow, ss, s)
            bases.append(load(d, "us", train))
        rng = np.random.default_rng(0)
        n_px = 4000
        sel = rng.integers(0, H * W, size=(len(train), 3, n_px))
        B = np.stack([np.concatenate([b[i, c].reshape(-1, 3)[sel[i, c]] for i in range(len(train)) for c in range(3)])
                      for b in bases])
        R = np.concatenate([real_tr[i, c].reshape(-1, 3)[sel[i, c]] for i in range(len(train)) for c in range(3)])
        camidx = np.concatenate([np.full(n_px, c) for i in range(len(train)) for c in range(3)])
        params = fit(B, R, camidx, fit_lights, response)
        nb = len(solos)
        pr = params[nb:].reshape(3, 7)
        apply_fit(sc, (params[:nb] if fit_lights else np.ones(nb)).tolist(),
                  {c: {"gain": pr[j, :3].tolist(), "saturation": float(pr[j, 3]), "black": pr[j, 4:7].tolist()}
                   for j, c in enumerate(CAMS)} if response else None)
        (sdir / "scene.json").write_text(json.dumps(sc))
    d = work / f"final_{name}"
    secs = dump(sdir, d, train + test, shadow, ss)
    imgs_te = load(d, "us", test)
    imgs_tr = load(d, "us", train)
    res = {**cfg, "held_out": score(imgs_te, real_te), "train": score(imgs_tr, real_tr),
           "dump_s_for_all_frames": secs, "images_per_s_dump_incl_startup": 3 * (len(train) + len(test)) / secs}
    if params is not None:
        res["fitted"] = {"light_weights": (params[:len(solos)] if fit_lights else np.ones(len(solos))).tolist(),
                         "camera_response": sc.get("camera_response")}
    print(f"[fid] {name}: held-out {res['held_out']}", file=sys.stderr, flush=True)
    return res


def main() -> None:
    selftest()
    src, work = Path(sys.argv[1]), Path(sys.argv[2])
    work.mkdir(parents=True, exist_ok=True)
    sc = json.loads((src / "scene.json").read_text())
    n_demo = sum(1 for s in sc["frame_source"] if "demo" in s)
    real = [(i, s) for i, s in enumerate(sc["frame_source"]) if "real" in s]
    train = [i for i, s in real if not held_out(s["episode"])]
    test = [i for i, s in real if held_out(s["episode"])]
    ks = {i: i - n_demo for i, _ in real}
    real_tr, real_te = load_real(src, [ks[i] for i in train]), load_real(src, [ks[i] for i in test])

    # MuJoCo as the organisers render it (rc_engine cameras, lights and shadows), same frames.
    import render_mujoco_bench as rmb
    rmb.SCENE = src / "scene.json"
    mj_dir = work / "mujoco"
    if not (mj_dir / f"mj_{test[-1]}_right.png").exists():
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):
            rmb.dump(mj_dir, W, H, train + test)
    mujoco = {"held_out": score(load(mj_dir, "mj", test), real_te), "train": score(load(mj_dir, "mj", train), real_tr)}
    print(f"[fid] mujoco: held-out {mujoco['held_out']}", file=sys.stderr, flush=True)

    best = {"cameras": "calibrated", "table": True, "fit_lights": True, "response": True, "shadows": True, "ss": 2}
    default = {"cameras": "organisers", "table": False, "fit_lights": False, "response": False, "shadows": True, "ss": 1}
    configs = [{"name": "current_default", **default}, {"name": "all_levers", **best}]
    flips = {"cameras": "organisers", "table": False, "fit_lights": False, "response": False, "shadows": False, "ss": 1}
    for k, v in flips.items():
        configs.append({"name": f"all_levers_minus_{k}", **{**best, k: v}})
    rows = [run_config(src, work, c, train, test, ks, real_tr, real_te) for c in configs]
    # Selection on TRAIN only: keep a lever on when switching it off raises the train error by more than 0.1 grey
    # levels; otherwise take the cheaper setting (off). Then score the selected config on held-out.
    full = rows[1]["train"]["mae"]
    selected = dict(best)
    for k, v in flips.items():
        loo = next(r for r in rows if r["name"] == f"all_levers_minus_{k}")["train"]["mae"]
        if loo <= full + 0.1:
            selected[k] = v
    rows.append(run_config(src, work, {"name": "selected_on_train", **selected}, train, test, ks, real_tr, real_te))
    sel, cur = rows[-1], rows[0]
    if sel["held_out"]["mae"] < cur["held_out"]["mae"] and sel["held_out"]["ssim"] > cur["held_out"]["ssim"]:
        fit_out = {"format_version": 1, "what": "renderer appearance fitted on train real frames "
                   "(benchmarks/real_fidelity.py); export_render_scene.py applies it by default",
                   "levers": {k: sel[k] for k in ("cameras", "table", "fit_lights", "response", "shadows", "ss")},
                   "light_weights": sel["fitted"]["light_weights"], "camera_response": sel["fitted"]["camera_response"],
                   "held_out": sel["held_out"], "current_default_held_out": cur["held_out"]}
        (ROOT / "benchmarks/real_fit.json").write_text(json.dumps(fit_out, indent=1))
    print(json.dumps({"hardware": hardware(), "split": "capture/eval_frames rule (held out: episode < 59 and % 4 == 1)",
                      "n_train_frames": len(train), "n_held_out_frames": len(test), "cameras": CAMS,
                      "mujoco_rc_engine": mujoco, "configs": rows}, indent=1))


def hardware() -> dict:
    q = lambda k: subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, check=True).stdout.strip()
    return {"label": "laptop (Apple M4), shared", "cpu": q("machdep.cpu.brand_string"), "logical_cpus": int(q("hw.ncpu")),
            "loadavg_at_end": list(os.getloadavg())}


if __name__ == "__main__":
    main()
