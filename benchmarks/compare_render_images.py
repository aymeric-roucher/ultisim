"""Image accuracy of ultisim-render against MuJoCo (same scene, frames, cameras) and against real camera frames.

Inputs (written by the dump commands): <us_dir>/us_<f>_<cam>.png|.depth.f32, <mj_dir>/mj_<f>_<cam>.png|.depth.f32,
<scene_dir>/real_<k>_<cam>.png for exported frame f = n_demo + k. Prints JSON; writes a contact sheet.

    env -u PYTHONPATH .venv/bin/python benchmarks/compare_render_images.py tmp/render_scene tmp/us_dump tmp/mj_dump \
        640 360 0,16,64,65,66,67 tmp/sheet.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

CAMERAS = ("wrist", "left", "right")


def load_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)


def mae_psnr(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    mse = float(((a - b) ** 2).mean())
    return float(np.abs(a - b).mean()), 10 * np.log10(255.0 ** 2 / mse)


def main() -> None:
    scene_dir, us_dir, mj_dir = (Path(a) for a in sys.argv[1:4])
    w, h = int(sys.argv[4]), int(sys.argv[5])
    frames = [int(x) for x in sys.argv[6].split(",")]
    sheet_path = Path(sys.argv[7])
    scene = json.loads((scene_dir / "scene.json").read_text())
    n_demo = sum(1 for s in scene["frame_source"] if "demo" in s)
    rows, sheet = [], []
    for f in frames:
        for cam in CAMERAS:
            us, mj = load_rgb(us_dir / f"us_{f}_{cam}.png"), load_rgb(mj_dir / f"mj_{f}_{cam}.png")
            dus = np.fromfile(us_dir / f"us_{f}_{cam}.depth.f32", "<f4").reshape(h, w)
            dmj = np.fromfile(mj_dir / f"mj_{f}_{cam}.depth.f32", "<f4").reshape(h, w)
            # MuJoCo returns the far plane where nothing is hit (skybox); ultisim clears to 0.
            hit_us, hit_mj = dus > 0, dmj < 0.99 * scene["zfar"]
            both = hit_us & hit_mj & (dus < 5.0) & (dmj < 5.0)
            row = {"frame": f, "camera": cam,
                   "us_vs_mj_rgb_mae": mae_psnr(us, mj)[0], "us_vs_mj_rgb_psnr_db": mae_psnr(us, mj)[1],
                   "depth_hit_mask_iou": float((hit_us & hit_mj).sum() / max(1, (hit_us | hit_mj).sum())),
                   "depth_median_abs_diff_mm_within_5m": float(np.median(np.abs(dus[both] - dmj[both])) * 1e3),
                   "depth_p95_abs_diff_mm_within_5m": float(np.percentile(np.abs(dus[both] - dmj[both]), 95) * 1e3)}
            tiles = [np.zeros_like(us), mj, us]
            if f >= n_demo:
                k = f - n_demo
                real = np.asarray(Image.open(scene_dir / f"real_{k}_{cam}.png").convert("RGB").resize((w, h), Image.BILINEAR),
                                  dtype=np.float64)
                row["us_vs_real_rgb_mae"], row["us_vs_real_rgb_psnr_db"] = mae_psnr(us, real)
                row["mj_vs_real_rgb_mae"], row["mj_vs_real_rgb_psnr_db"] = mae_psnr(mj, real)
                tiles[0] = real
            rows.append(row)
            if f >= n_demo or f == frames[0]:
                sheet.append(np.concatenate(tiles, axis=1))
    Image.fromarray(np.concatenate(sheet, axis=0).astype(np.uint8)).resize(
        (3 * w // 2, len(sheet) * h // 2)).save(sheet_path)

    def mean(key: str, real_only: bool = False) -> float:
        vals = [r[key] for r in rows if key in r and (not real_only or "us_vs_real_rgb_mae" in r)]
        return float(np.mean(vals))

    summary = {"resolution": [w, h], "n_images": len(rows),
               "mean_us_vs_mj_rgb_mae_levels": mean("us_vs_mj_rgb_mae"),
               "mean_us_vs_mj_rgb_psnr_db": mean("us_vs_mj_rgb_psnr_db"),
               "mean_depth_hit_mask_iou": mean("depth_hit_mask_iou"),
               "mean_depth_median_abs_diff_mm_within_5m": mean("depth_median_abs_diff_mm_within_5m"),
               "n_real_images": sum("us_vs_real_rgb_mae" in r for r in rows)}
    if summary["n_real_images"]:
        for k in ("us_vs_real_rgb_mae", "us_vs_real_rgb_psnr_db", "mj_vs_real_rgb_mae", "mj_vs_real_rgb_psnr_db"):
            summary[f"mean_{k}"] = mean(k)
    print(json.dumps({"summary": summary, "per_image": rows}))


if __name__ == "__main__":
    main()
