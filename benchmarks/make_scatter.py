"""Generate 3-panel duration-vs-accuracy scatter plot across benchmark categories.

Measures per-trial wall duration (ms) vs physical accuracy error for:
  - Ultisim (Rust variational ABD + FEM + IPC + elastoplastic Stribeck)
  - MuJoCo 4.0.1 (live local runs)
  - Isaac Sim / PhysX 5 (explicitly marked pending NVIDIA GPU run via benchmarks/compare_vs_isaac.py)

Saves SVG + PNG under assets/ (theme: chart_theme.py) and raw per-trial points under benchmarks/scatter_points.json.
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mujoco
import numpy as np

from chart_theme import ANNOT_SIZE, INK, ISAAC, LABEL_SIZE, MUJOCO, ULTISIM, add_title, clean_axis, footnote, save, style_axes

from compare_vs_mujoco import (
    BIN,
    ROOT,
    load_mit_push_splits,
    run_mujoco_leaning_bolt,
    run_mujoco_soft_pinch,
    wrap_angle,
)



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
    fig, axes = plt.subplots(1, 3, figsize=(13, 6.8), gridspec_kw={"wspace": 0.34})

    def panel(ax: plt.Axes, ul: list[dict], mj: list[dict], key: str, title: str, ylabel: str) -> None:
        style_axes(ax)
        for pts, color, marker, z in ((mj, MUJOCO, "s", 3), (ul, ULTISIM, "o", 4)):
            ax.scatter([p["wall_ms"] for p in pts], [p[key] for p in pts], c=color, marker=marker,
                       alpha=0.65, s=70, edgecolors="white", linewidths=0.6, zorder=z + 8, clip_on=False)
            ax.scatter([np.mean([p["wall_ms"] for p in pts])], [np.mean([p[key] for p in pts])], c=color,
                       marker="D", s=170, edgecolors=INK, linewidths=1.5, zorder=14, clip_on=False)
        clean_axis(ax, "x", [p["wall_ms"] for p in ul + mj], scale="log", unit=" ms")
        clean_axis(ax, "y", [0.0] + [p[key] for p in ul + mj], max_intervals=6)
        if all(p[key] == 0.0 for p in ul):
            ax.annotate(f"all {len(ul)} Ultisim points at 0", (float(np.median([p["wall_ms"] for p in ul])), 0.0),
                        xytext=(0, 22), textcoords="offset points", ha="center", fontsize=ANNOT_SIZE,
                        color="#9E3B26", fontweight="bold")
        ax.set_title(title, fontsize=LABEL_SIZE + 0.5, color=INK, loc="left", pad=12)
        ax.set_xlabel("Wall time per trial (log; left is faster)")
        ax.set_ylabel(ylabel)

    panel(axes[0], mit_ul, mit_mj, "pos_err_mm", f"Real MIT push ({len(mit_ul)} trials)",
          "Final position error (mm)\n(lower is better)")
    panel(axes[1], lean_ul, lean_mj, "drift_deg", f"Leaning bolt 60 s creep ({len(lean_ul)} tilts)",
          "Friction angle drift (deg)\n(lower is better)")
    panel(axes[2], pinch_ul, pinch_mj, "tilt_deg", f"2F-140 FEM pad pinch ({len(pinch_ul)} forces)",
          "Pad tilt error (deg)\n(lower is better)")

    top = add_title(
        fig,
        "Ultisim has lower error than MuJoCo 4.0.1 in all 3 regimes; it is faster on push and bolt, "
        f"about {np.mean([p['wall_ms'] for p in pinch_ul]) / np.mean([p['wall_ms'] for p in pinch_mj]):.0f}x slower "
        "on pad pinch",
        "Error: lower is better. Earlier 3-regime subset (40 push trials, "
        "6 tilts, 5 pinch forces from 10 to 50 N), not the 379-test suite. Each point is one trial; diamonds are means. Apple M4.",
        x=0.015,
    )
    fig.legend(
        handles=[
            plt.Line2D([0], [0], marker="o", ls="", markerfacecolor=ULTISIM, markeredgecolor="white", markersize=11,
                       label="Ultisim"),
            plt.Line2D([0], [0], marker="s", ls="", markerfacecolor=MUJOCO, markeredgecolor="white", markersize=10,
                       label="MuJoCo 4.0.1"),
            plt.Line2D([0], [0], marker="D", ls="", markerfacecolor="white", markeredgecolor=INK, markeredgewidth=1.5,
                       markersize=11, label="Mean (outlined diamond)"),
        ],
        loc="upper left", bbox_to_anchor=(0.015, top), ncol=3, frameon=False, fontsize=ANNOT_SIZE,
        borderaxespad=0, handletextpad=0.3, columnspacing=1.6,
    )
    fig.text(0.5, top - 0.012, "\u2199 Better in every panel: down and left", ha="left", va="top", fontsize=ANNOT_SIZE,
             color=ISAAC, fontweight="bold")
    bottom = footnote(fig, "Real bolt drift is 0 deg; real pad tilt is below 0.5 deg. Isaac Sim (PhysX 5) pending a Linux NVIDIA "
             "GPU run.", x=0.015)
    fig.subplots_adjust(left=0.07, right=0.95, top=top - 0.15, bottom=bottom)
    save(fig, "scatter_duration_vs_perf")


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
