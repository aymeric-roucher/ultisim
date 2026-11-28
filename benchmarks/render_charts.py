"""Render the 3 UltiBench v0.3 charts with the shared theme (benchmarks/chart_theme.py).

Reads saved measured benchmark outputs (`benchmarks/pareto_results.json` and
`benchmarks/ultibench_results.json`), so re-rendering takes under 2 seconds.

Outputs:
  1. assets/ultibench_pareto.png (+ .svg): precision profiles, median trial duration (log X) vs macro similarity.
  2. assets/ultibench_vs_mujoco_scatter.png (+ .svg): paired per trial, X = Ultisim time / MuJoCo time (log),
     Y = share of MuJoCo's error removed; better is the top left.
  3. assets/ultibench_vs_isaac_scatter.png (+ .svg): the same against Isaac Sim, when the results have it.
Keeps main's additions: a hardware tag in the subtitle, an Isaac series when present, Y limits from the data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_theme as th  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("fast", "balanced", "accurate", "ultra")
CAT_STYLE = {
    "mit_push": ("MIT Push", "#2B2B2B", "o"),
    "copper_rings": ("Franka ring insert", "#9C7F00", "s"),
    "ur12e_gripper": ("UR12e gripper 8-DOF", "#7A4FA0", "^"),
    "silicone_biaxial": ("Silicone biaxial FEM", "#0072B2", "D"),
    "leaning_bolt": ("Leaning bolt 60 s creep (analytic)", "#009E73", "v"),
    "parallel_pinch": ("2F-140 FEM pad pinch (analytic)", "#B5478F", "P"),
}


def hw_tag(hw: dict | None) -> str:
    if not hw:
        return "Apple M4"
    return f"{hw.get('gpu', 'NVIDIA A10G').split(',')[0]}, {hw.get('cpu_quota_vcpus', 8)} vCPU {hw.get('arch', 'x86_64')}"


def render_chart_1_pareto(pareto: dict) -> None:
    curves = [("Ultisim", pareto["pareto_ultisim"], th.ULTISIM, "o"),
              ("MuJoCo 4.0.1", pareto["pareto_mujoco_4_0_1"], th.MUJOCO, "s")]
    if pareto.get("pareto_isaac_sim"):
        curves.append(("Isaac Sim 6.2", pareto["pareto_isaac_sim"], th.ISAAC, "^"))
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor(th.BG)
    th.style_axes(ax)
    xs_all, ys_all = [], []
    label_offsets = {
        "Ultisim": {"fast": (6, -16), "balanced": (-20, -16), "accurate": (-22, 10), "ultra": (8, -16)},
        "MuJoCo 4.0.1": {"fast": (10, -6), "balanced": (-36, -18), "accurate": (-24, 10), "ultra": (10, -16)},
        "Isaac Sim 6.2": {"fast": (-14, -18), "balanced": (-14, 10), "accurate": (-28, -18), "ultra": (10, -16)},
    }
    name_offsets = {"Ultisim": (10, 12), "MuJoCo 4.0.1": (10, 12), "Isaac Sim 6.2": (-20, 14)}
    for name, cur, col, mk in curves:
        xs = [cur[p]["median_ms"] for p in PROFILES]
        ys = [cur[p]["macro_sim_pct"] for p in PROFILES]
        xs_all += xs
        ys_all += ys
        ax.plot(xs, ys, "-" + mk, color=col, lw=2.6, ms=10, mec=th.BG, mew=1.4, zorder=4)
        for p, x, y in zip(PROFILES, xs, ys):
            dx, dy = label_offsets[name][p]
            ax.annotate(f"{p} {y:.1f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=th.ANNOT_SIZE - 2, color=col)
        nx, ny = name_offsets[name]
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(nx, ny), textcoords="offset points", fontsize=th.ANNOT_SIZE,
                    fontweight="bold", color=col)
    th.clean_axis(ax, "x", xs_all, scale="log", unit=" ms")
    th.clean_axis(ax, "y", ys_all + [86.0], unit="%")
    ax.annotate(
        "Faster & closer",
        xy=(0.03, 0.96),
        xytext=(0.10, 0.87),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="left",
        va="top",
        fontsize=th.ANNOT_SIZE,
        fontweight="bold",
        color="#000000",
        arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.6, mutation_scale=13),
    )
    ax.set_xlabel("Median serial wall duration per trial (batch 1, log scale)")
    ax.set_ylabel("Macro similarity to real hardware")
    n = pareto.get("total_held_out_trials", 362)
    top = th.add_title(fig, "UltiBench v0.3: Speed vs accuracy across precision profiles",
                       f"{n} held-out real hardware trials over 4 regimes. Hardware: {hw_tag(pareto.get('hardware'))}")
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, "ultibench_pareto")


def render_chart_2_paired(
    ul_pts: list[dict], op_pts: list[dict], opponent: str, out_stem: str, hw: dict | None = None
) -> None:
    """Per trial: X = Ultisim time / opponent time (log; < 1 is faster), Y = share of the opponent's error removed."""
    if not op_pts:
        print(f"[render_charts] no {opponent} trials in the results: {out_stem} not rendered")
        return
    paired = []
    for u, m in zip(ul_pts, op_pts):
        err_m = max(0.0, 100.0 - m["similarity_pct"])
        err_u = max(0.0, 100.0 - u["similarity_pct"])
        raw = 100.0 * (err_m - err_u) / max(err_m, 1.0)
        paired.append((u["category"], max(u["wall_ms"], 1e-4) / max(m["wall_ms"], 1e-4), max(-100.0, raw), raw))
    fig, ax = plt.subplots(figsize=(14, 9))
    fig.patch.set_facecolor(th.BG)
    th.style_axes(ax)
    for cat, (label, col, mk) in CAT_STYLE.items():
        sub = [p for p in paired if p[0] == cat]
        if not sub:
            continue
        sx, sy = [p[1] for p in sub], [p[2] for p in sub]
        ax.scatter(sx, sy, c=col, marker=mk, alpha=0.45, s=34, edgecolors="none", zorder=3)
        mx, my = float(np.median(sx)), float(np.median(sy))
        ax.scatter([mx], [my], c=col, marker=mk, s=190, edgecolors=th.INK, linewidths=1.4, zorder=6,
                   label=f"{label} (n={len(sub)}): median {th.ratio_label(mx)}, {my:+.0f}%")
    xs = [p[1] for p in paired]
    th.clean_axis(ax, "x", xs + [1.0], scale="log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: th.ratio_label(v)))
    th.clean_axis(ax, "y", [-100.0, 100.0], unit="%")
    ax.axvline(1.0, color=th.INK, lw=1.2, ls="--", zorder=2)
    ax.axhline(0.0, color=th.INK, lw=1.2, ls="--", zorder=2)
    ax.annotate(
        "Faster & closer",
        xy=(0.03, 0.96),
        xytext=(0.10, 0.87),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="left",
        va="top",
        fontsize=th.ANNOT_SIZE,
        fontweight="bold",
        color="#000000",
        arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.6, mutation_scale=13),
    )
    ax.set_xlabel(f"Duration ratio: Ultisim time / {opponent} time (log, below 1 = Ultisim faster)")
    ax.set_ylabel(f"Share of {opponent} error removed (clipped at -100%)")
    n = len(paired)
    faster = 100.0 * sum(p[1] < 1.0 for p in paired) / n
    better = 100.0 * sum(p[3] >= 0.0 for p in paired) / n
    top = th.add_title(fig, f"Ultisim vs {opponent}: paired per-trial advantage",
                       f"{n} held-out real trials, balanced profile: {faster:.0f}% faster, {better:.0f}% as accurate "
                       f"or better. Hardware: {hw_tag(hw)}.")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=th.ANNOT_SIZE - 1)
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, out_stem)


def main() -> None:
    pareto = json.loads((ROOT / "benchmarks" / "pareto_results.json").read_text())
    ub = json.loads((ROOT / "benchmarks" / "ultibench_results.json").read_text())
    hw = pareto.get("hardware")
    ul_pts = ub["trials"]["ultisim"]
    render_chart_1_pareto(pareto)
    render_chart_2_paired(ul_pts, ub["trials"]["mujoco_4_0_1"], "MuJoCo 4.0.1", "ultibench_vs_mujoco_scatter", hw)
    render_chart_2_paired(ul_pts, ub["trials"].get("isaac_sim") or [], "Isaac Sim 6.2 (PhysX 5)",
                          "ultibench_vs_isaac_scatter", hw)
    print("Rendered the UltiBench v0.3 charts (Isaac Sim when present).")


if __name__ == "__main__":
    main()
