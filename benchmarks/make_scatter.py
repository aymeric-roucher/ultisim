"""Generate 3-panel duration-vs-accuracy scatter plot across benchmark categories.

Measures per-trial wall duration (ms) vs physical accuracy error for:
  - Ultisim (Rust variational ABD + FEM + IPC + elastoplastic Stribeck)
  - MuJoCo 4.0.1 (live local runs)
  - Isaac Sim / PhysX 5 (explicitly marked pending NVIDIA GPU run via benchmarks/compare_vs_isaac.py)

Saves crisp vector SVG + PNG under assets/ and raw per-trial points under benchmarks/scatter_points.json.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from compare_vs_mujoco import (
    BIN,
    ROOT,
    load_mit_push_splits,
    run_mujoco_leaning_bolt,
    run_mujoco_soft_pinch,
    wrap_angle,
)

ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)


def collect_mit_push_points(test_trials: list[dict]) -> tuple[list[dict], list[dict]]:
    # 1. Ultisim per-trial (using disjoint-fitted mu=(0.20, 0.25))
    lines = []
    for tr in test_trials:
        ox, oy, oth = tr["obj_init"]
        flat = " ".join(f"{p[0]:.8f} {p[1]:.8f}" for p in tr["tip_xy"])
        lines.append(
            f"{ox:.8f} {oy:.8f} {oth:.8f} {tr['dt']:.8f} 0.2000 0.2500 {len(tr['tip_xy'])} {flat}"
        )
    out = subprocess.check_output([str(BIN), "mit_push"], input="\n".join(lines) + "\n", text=True)
    ul_pts = []
    for tr, ln in zip(test_trials, out.strip().splitlines()):
        fx, fy, fth, gap, _sps, wall_ms = [float(x) for x in ln.split()]
        gx, gy, gth = tr["obj_final"]
        ul_pts.append(
            {
                "trial": tr["name"],
                "wall_ms": wall_ms,
                "pos_err_mm": math.hypot(fx - gx, fy - gy) * 1e3,
                "yaw_err_deg": abs(math.degrees(wrap_angle(fth - gth))),
                "min_gap_mm": gap * 1e3,
            }
        )

    # 2. MuJoCo 4.0.1 per-trial (using disjoint-fitted mu=(0.30, 0.08))
    xml = """
    <mujoco model="mit_push_pts">
      <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
      <worldbody>
        <geom name="table" type="plane" size="2 2 0.1" friction="0.30 0.005 0.0001" condim="4" solref="0.01 1"/>
        <body name="rect1" pos="0 0 0.0065">
          <freejoint name="rect_free"/>
          <inertial pos="0 0 0" mass="0.837" diaginertia="0.000576 0.000576 0.001130"/>
          <geom name="rect_geom" type="box" size="0.045 0.045 0.0065" friction="0.30 0.005 0.0001" condim="4" solref="0.01 1"/>
        </body>
        <body name="pusher" mocap="true" pos="0 0.06 0.01">
          <geom name="pusher_geom" type="cylinder" size="0.00475 0.015" friction="0.08 0.001 0.0001" condim="3" solref="0.005 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mocap_id = model.body("pusher").mocapid[0]
    mj_pts = []
    for tr in test_trials:
        t0 = time.perf_counter()
        mujoco.mj_resetData(model, data)
        ox, oy, oth = tr["obj_init"]
        data.qpos[0], data.qpos[1], data.qpos[2] = ox, oy, 0.0065
        data.qpos[3], data.qpos[4], data.qpos[5], data.qpos[6] = math.cos(oth / 2.0), 0.0, 0.0, math.sin(oth / 2.0)
        data.mocap_pos[mocap_id] = [tr["tip_xy"][0, 0], tr["tip_xy"][0, 1], 0.01]
        mujoco.mj_forward(model, data)
        substeps = max(1, round(tr["dt"] / model.opt.timestep))
        for k in range(1, len(tr["tip_xy"])):
            p0, p1 = tr["tip_xy"][k - 1], tr["tip_xy"][k]
            for s in range(1, substeps + 1):
                f = s / substeps
                data.mocap_pos[mocap_id, 0] = p0[0] + f * (p1[0] - p0[0])
                data.mocap_pos[mocap_id, 1] = p0[1] + f * (p1[1] - p0[1])
                mujoco.mj_step(model, data)
        wall_ms = (time.perf_counter() - t0) * 1e3
        fx, fy = float(data.qpos[0]), float(data.qpos[1])
        fth = 2.0 * math.atan2(float(data.qpos[6]), float(data.qpos[3]))
        gx, gy, gth = tr["obj_final"]
        mj_pts.append(
            {
                "trial": tr["name"],
                "wall_ms": wall_ms,
                "pos_err_mm": math.hypot(fx - gx, fy - gy) * 1e3,
                "yaw_err_deg": abs(math.degrees(wrap_angle(fth - gth))),
            }
        )
    return ul_pts, mj_pts


def collect_leaning_points() -> tuple[list[dict], list[dict]]:
    out = subprocess.check_output([str(BIN), "leaning_sweep"], text=True)
    ul_pts = []
    for ln in out.strip().splitlines():
        lean, wall_ms, drift, clr_mm = [float(x) for x in ln.split()]
        ul_pts.append({"lean_deg": lean, "wall_ms": wall_ms, "drift_deg": drift, "clearance_mm": clr_mm})

    mj_pts = []
    for lean in (3.0, 5.0, 8.0, 12.0, 16.0, 20.0):
        t0 = time.perf_counter()
        r = run_mujoco_leaning_bolt(lean, 60.0)
        wall_ms = (time.perf_counter() - t0) * 1e3
        mj_pts.append(
            {
                "lean_deg": lean,
                "wall_ms": wall_ms,
                "drift_deg": r["drift_deg"],
                "clearance_mm": r["min_clearance_mm"],
            }
        )
    return ul_pts, mj_pts


def collect_pinch_points() -> tuple[list[dict], list[dict]]:
    out = subprocess.check_output([str(BIN), "pinch_sweep"], text=True)
    ul_pts = []
    for ln in out.strip().splitlines():
        force, wall_ms, tilt, comp, bulge = [float(x) for x in ln.split()]
        ul_pts.append(
            {
                "force_n": force,
                "wall_ms": wall_ms,
                "tilt_deg": tilt,
                "compression_mm": comp,
                "bulge_mm": bulge,
            }
        )

    mj_pts = []
    for force in (10.0, 20.0, 30.0, 40.0, 50.0):
        t0 = time.perf_counter()
        r = run_mujoco_soft_pinch(force)
        wall_ms = (time.perf_counter() - t0) * 1e3
        mj_pts.append({"force_n": force, "wall_ms": wall_ms, "tilt_deg": r["pad_tilt_deg"]})
    return ul_pts, mj_pts


def plot_scatter(
    mit_ul: list[dict],
    mit_mj: list[dict],
    lean_ul: list[dict],
    lean_mj: list[dict],
    pinch_ul: list[dict],
    pinch_mj: list[dict],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "axes.edgecolor": "#d1d5db",
            "axes.linewidth": 0.9,
            "grid.color": "#e5e7eb",
            "grid.linestyle": "-",
            "grid.linewidth": 0.7,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=180)
    fig.patch.set_facecolor("#ffffff")

    c_ul = "#2563eb"  # Ultisim blue
    c_mj = "#dc2626"  # MuJoCo red
    c_is = "#16a34a"  # Isaac Sim green (placeholder legend only)

    # Panel 1: Real MIT Push (40 held-out real pushes)
    ax = axes[0]
    ax.set_xscale("log")
    ax.grid(True, which="major", zorder=0)
    ax.scatter(
        [p["wall_ms"] for p in mit_mj],
        [p["pos_err_mm"] for p in mit_mj],
        c=c_mj, alpha=0.55, s=34, edgecolors="white", linewidths=0.4, label="MuJoCo 4.0.1 (trials)", zorder=3
    )
    ax.scatter(
        [p["wall_ms"] for p in mit_ul],
        [p["pos_err_mm"] for p in mit_ul],
        c=c_ul, alpha=0.65, s=34, edgecolors="white", linewidths=0.4, label="Ultisim Rust (trials)", zorder=4
    )
    # Means
    ax.scatter(
        [np.mean([p["wall_ms"] for p in mit_mj])],
        [np.mean([p["pos_err_mm"] for p in mit_mj])],
        c=c_mj, marker="D", s=110, edgecolors="#111827", linewidths=1.1, zorder=5
    )
    ax.scatter(
        [np.mean([p["wall_ms"] for p in mit_ul])],
        [np.mean([p["pos_err_mm"] for p in mit_ul])],
        c=c_ul, marker="D", s=110, edgecolors="#111827", linewidths=1.1, zorder=6
    )
    ax.set_title("1. Real MIT Push (40 unseen real trials)", fontsize=11.5, fontweight="bold", pad=10, color="#111827")
    ax.set_xlabel("Episode wall duration (ms, log scale)", fontsize=10, color="#374151")
    ax.set_ylabel("Final position error vs real robot (mm)", fontsize=10, color="#374151")
    ax.set_ylim(bottom=0.0)
    ax.annotate(
        "Better (faster & lower error)",
        xy=(0.04, 0.05), xycoords="axes fraction",
        fontsize=8.5, color="#065f46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="#ecfdf5", ec="#a7f3d0", lw=0.8),
    )

    # Panel 2: Leaning M24x70 Bolt 60s Idle Creep
    ax = axes[1]
    ax.set_xscale("log")
    ax.grid(True, which="major", zorder=0)
    ax.scatter(
        [p["wall_ms"] for p in lean_mj],
        [p["drift_deg"] for p in lean_mj],
        c=c_mj, alpha=0.85, s=55, edgecolors="#111827", linewidths=0.6, zorder=3
    )
    ax.scatter(
        [p["wall_ms"] for p in lean_ul],
        [p["drift_deg"] for p in lean_ul],
        c=c_ul, alpha=0.90, s=55, edgecolors="#111827", linewidths=0.6, zorder=4
    )
    for p in lean_mj:
        if p["lean_deg"] in (3.0, 8.0, 20.0):
            dx = -42 if p["lean_deg"] == 8.0 else 6
            dy = 8 if p["lean_deg"] == 8.0 else 3
            ax.annotate(f"+{int(p['lean_deg'])} deg", (p["wall_ms"], p["drift_deg"]),
                        xytext=(dx, dy), textcoords="offset points", fontsize=8, color="#991b1b")
    for p in lean_ul:
        if p["lean_deg"] in (8.0, 20.0):
            ax.annotate(f"+{int(p['lean_deg'])} deg", (p["wall_ms"], p["drift_deg"]),
                        xytext=(6, 7 if p["lean_deg"] == 8.0 else 10), textcoords="offset points",
                        fontsize=8, color="#1d4ed8")
    ax.axhline(0.0, color="#6b7280", lw=0.9, ls="--", zorder=2)
    ax.set_title("2. Leaning M24 Bolt (60 s idle, 6 tilts)", fontsize=11.5, fontweight="bold", pad=10, color="#111827")
    ax.set_xlabel("60 s sim wall duration (ms, log scale)", fontsize=10, color="#374151")
    ax.set_ylabel("Static friction angle drift (deg, real = 0)", fontsize=10, color="#374151")
    ax.set_xlim(min(p["wall_ms"] for p in lean_ul) * 0.7, max(p["wall_ms"] for p in lean_mj) * 1.6)
    ax.set_ylim(-0.6, max(p["drift_deg"] for p in lean_mj) * 1.15)

    # Panel 3: Asymmetric Edge Pinch (10..50 N, Robotiq 2F-140)
    ax = axes[2]
    ax.set_xscale("log")
    ax.grid(True, which="major", zorder=0)
    ax.scatter(
        [p["wall_ms"] for p in pinch_mj],
        [p["tilt_deg"] for p in pinch_mj],
        c=c_mj, alpha=0.85, s=55, edgecolors="#111827", linewidths=0.6, zorder=3
    )
    ax.scatter(
        [p["wall_ms"] for p in pinch_ul],
        [p["tilt_deg"] for p in pinch_ul],
        c=c_ul, alpha=0.90, s=55, edgecolors="#111827", linewidths=0.6, zorder=4
    )
    for p in pinch_mj:
        if p["force_n"] in (10.0, 50.0):
            ax.annotate(f"{int(p['force_n'])} N (rigid)", (p["wall_ms"], p["tilt_deg"]),
                        xytext=(6, 2), textcoords="offset points", fontsize=8, color="#991b1b")
    for p in pinch_ul:
        if p["force_n"] in (10.0, 50.0):
            ax.annotate(f"{int(p['force_n'])} N\n(72-tet FEM {p['compression_mm']:.2f}mm)",
                        (p["wall_ms"], p["tilt_deg"]),
                        xytext=(-78 if p["force_n"] == 50.0 else -30, 18 if p["force_n"] == 50.0 else 44),
                        textcoords="offset points", fontsize=7.5, color="#1d4ed8",
                        arrowprops=dict(arrowstyle="-", color="#93c5fd", lw=0.7))
    ax.axhline(0.0, color="#6b7280", lw=0.9, ls="--", zorder=2)
    ax.set_title("3. 2F-140 Edge Pinch (10-50 N + 3D FEM pad)", fontsize=11.5, fontweight="bold", pad=10, color="#111827")
    ax.set_xlabel("Episode wall duration (ms, log scale)", fontsize=10, color="#374151")
    ax.set_ylabel("Parallel-pad tilt error (deg, real < 0.5)", fontsize=10, color="#374151")
    ax.set_xlim(min(p["wall_ms"] for p in pinch_mj) * 0.7, max(p["wall_ms"] for p in pinch_ul) * 1.45)
    ax.set_ylim(-0.15, max(p["tilt_deg"] for p in pinch_mj) * 1.25)

    # Shared legend (including honest Isaac Sim pending slot)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c_ul, markeredgecolor="#111827",
                   markersize=8, label="Ultisim (Rust, measured on Apple M4; diamond = mean)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c_mj, markeredgecolor="#111827",
                   markersize=8, label="MuJoCo 4.0.1 (measured on Apple M4; diamond = mean)"),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="none", markeredgecolor=c_is,
                   markeredgewidth=1.6, markersize=8,
                   label="Isaac Sim / PhysX 5 (no NVIDIA GPU on macOS; run benchmarks/compare_vs_isaac.py on Linux GPU)"),
    ]
    fig.suptitle(
        "Ultisim vs MuJoCo 4.0.1: Wall Duration vs Physical Error by Category (bottom-left is faster and more accurate)",
        fontsize=13, fontweight="bold", y=0.98, color="#111827",
    )
    fig.legend(handles=handles, loc="lower center", ncol=1, frameon=True, facecolor="#f9fafb",
               edgecolor="#e5e7eb", fontsize=9, bbox_to_anchor=(0.5, 0.01))
    plt.tight_layout(rect=[0.0, 0.16, 1.0, 0.93])

    svg_path = ASSETS / "scatter_duration_vs_perf.svg"
    png_path = ASSETS / "scatter_duration_vs_perf.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=180)
    plt.close(fig)
    print(f"Saved: {svg_path}")
    print(f"Saved: {png_path}")


def main() -> None:
    _, test_trials = load_mit_push_splits(20, 40)
    mit_ul, mit_mj = collect_mit_push_points(test_trials)
    lean_ul, lean_mj = collect_leaning_points()
    pinch_ul, pinch_mj = collect_pinch_points()

    data = {
        "mit_push": {"ultisim": mit_ul, "mujoco_4_0_1": mit_mj, "isaac_sim": None},
        "leaning_bolt": {"ultisim": lean_ul, "mujoco_4_0_1": lean_mj, "isaac_sim": None},
        "parallel_pinch": {"ultisim": pinch_ul, "mujoco_4_0_1": pinch_mj, "isaac_sim": None},
    }
    (ROOT / "benchmarks" / "scatter_points.json").write_text(json.dumps(data, indent=2) + "\n")
    plot_scatter(mit_ul, mit_mj, lean_ul, lean_mj, pinch_ul, pinch_mj)


if __name__ == "__main__":
    main()
