"""Render all 3 UltiBench v0.2 charts in a clean Anthropic-inspired editorial theme.

Reads saved measured benchmark outputs (`benchmarks/pareto_results.json` and
`benchmarks/ultibench_results.json`), so re-rendering takes under 2 seconds.

Outputs:
  1. assets/ultibench_pareto.png (+ .svg)
  2. assets/ultibench_vs_mujoco_scatter.png (+ .svg)
  3. assets/ultibench_vs_isaac_scatter.png (+ .svg)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

# Anthropic-inspired warm editorial palette
BG = "#FAF9F6"          # warm ivory paper
PANEL = "#FFFFFF"       # subtle lifted surface where needed
INK = "#191918"         # deep warm charcoal
MUTED = "#6B6964"       # secondary warm gray
GRID = "#E7E4DC"        # hairline warm rule
SPINE = "#CFCBC2"       # subtle bottom/left axis rule

TERRACOTTA = "#D97757"  # Ultisim signature clay/coral
SLATE = "#4B5563"       # MuJoCo cool charcoal-slate
SAGE = "#52796F"        # Isaac Sim / Pareto positive sage
SOFT_SAGE = "#EBF3EE"   # subtle Pareto win wash
SOFT_CLAY = "#FBF0EC"   # subtle loss wash

PROFILES = ("fast", "balanced", "accurate", "ultra")


def apply_editorial_style(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(1.4)
    ax.spines["bottom"].set_linewidth(1.4)
    ax.tick_params(colors=INK, labelsize=10.5, length=5.5, width=1.3)
    ax.grid(True, which="major", color=GRID, linewidth=0.9, zorder=0)


def render_chart_1_pareto(pareto: dict) -> None:
    ul = pareto["pareto_ultisim"]
    mj = pareto["pareto_mujoco_4_0_1"]
    isaac = pareto.get("pareto_isaac_sim")
    hw = pareto.get("hardware", {})
    hw_tag = (
        f"{hw.get('gpu', 'NVIDIA A10G').split(',')[0]} | {hw.get('cpu_quota_vcpus', 8)} vCPU {hw.get('arch', 'x86_64')}"
        if hw
        else "Apple M4"
    )

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=220)
    fig.patch.set_facecolor(BG)
    apply_editorial_style(ax)
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())

    ul_x = [ul[p]["median_ms"] for p in PROFILES]
    ul_y = [ul[p]["macro_sim_pct"] for p in PROFILES]
    mj_x = [mj[p]["median_ms"] for p in PROFILES]
    mj_y = [mj[p]["macro_sim_pct"] for p in PROFILES]
    all_x = ul_x + mj_x
    all_y = ul_y + mj_y

    ax.plot(ul_x, ul_y, "-o", color=TERRACOTTA, lw=2.8, markersize=9.5,
            markerfacecolor=TERRACOTTA, markeredgecolor=BG, markeredgewidth=1.6,
            label=f"Ultisim (Rust CPU, {hw_tag}): fast -> balanced -> accurate -> ultra", zorder=5)
    ax.plot(mj_x, mj_y, "-s", color=SLATE, lw=2.5, markersize=8.5,
            markerfacecolor=SLATE, markeredgecolor=BG, markeredgewidth=1.5,
            label=f"MuJoCo 4.0.1 (CPU, {hw_tag}): fast -> balanced -> accurate -> ultra", zorder=4)

    if isaac:
        is_x = [isaac[p]["median_ms"] for p in PROFILES]
        is_y = [isaac[p]["macro_sim_pct"] for p in PROFILES]
        all_x = all_x + is_x
        all_y = all_y + is_y
        ax.plot(is_x, is_y, "-^", color=SAGE, lw=2.5, markersize=9.0,
                markerfacecolor=SAGE, markeredgecolor=BG, markeredgewidth=1.5,
                label=f"Isaac Sim 6.2 / PhysX 5 + Warp ({hw_tag}): fast -> balanced -> accurate -> ultra", zorder=4)
        is_off = {"fast": (10, -14), "balanced": (10, 8), "accurate": (-28, -20), "ultra": (-20, 12)}
        for p, x, y in zip(PROFILES, is_x, is_y):
            dx, dy = is_off[p]
            ax.annotate(f"{p} {y:.1f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=8.4, fontweight="bold", color=SAGE)
    else:
        ax.plot([], [], "-^", color=SAGE, lw=2.0, markersize=8, markerfacecolor=BG,
                markeredgewidth=1.7,
                label="Isaac Sim / PhysX 5: pending Linux NVIDIA GPU run")

    ul_off = {"fast": (-8, -22), "balanced": (-24, 14), "accurate": (6, -22), "ultra": (-10, 14)}
    mj_off = {"fast": (10, -6), "balanced": (10, -6), "accurate": (-48, 12), "ultra": (10, -20)}
    for p, x, y in zip(PROFILES, ul_x, ul_y):
        dx, dy = ul_off[p]
        ax.annotate(f"{p} {y:.1f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.6, fontweight="bold", color="#B85636")
    for p, x, y in zip(PROFILES, mj_x, mj_y):
        dx, dy = mj_off[p]
        ax.annotate(f"{p} {y:.1f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=8.6, fontweight="bold", color=SLATE)

    ax.text(
        0.02, 0.94, "Faster & closer to 100% reality",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=9, fontweight="bold", color=SAGE,
        bbox=dict(boxstyle="round,pad=0.32", fc=SOFT_SAGE, ec="#B7D1C2", lw=0.9),
    )

    ylo = max(0, int((min(all_y) - 8) // 10) * 10)
    yhi = min(100, int(((max(all_y) + 9) // 10) + 1) * 10)
    ax.set_xlim(min(all_x) * 0.45, max(all_x) * 2.8)
    ax.set_ylim(ylo, yhi)
    ax.set_yticks(list(range(ylo, yhi + 1, 10)))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g} ms"))
    ax.set_xlabel("Median serial wall duration per trial (batch=1, ms, log scale)", fontsize=10.8, fontweight="bold", color=INK, labelpad=8)
    ax.set_ylabel("Macro similarity vs real hardware (%)", fontsize=10.8, fontweight="bold", color=INK, labelpad=8)

    fig.text(0.08, 0.945, "UltiBench v0.3: Speed vs Accuracy Pareto Frontier (Real Hardware Only)",
             fontsize=14.5, fontweight="bold", color=INK)
    fig.text(0.08, 0.903,
             f"362 strictly held-out real hardware trials (4 regimes) | Hardware: {hw_tag}",
             fontsize=9.6, color=MUTED)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, frameon=True,
               facecolor=PANEL, edgecolor=SPINE, fontsize=8.6, bbox_to_anchor=(0.52, 0.015))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.85, bottom=0.27)

    fig.savefig(ASSETS / "ultibench_pareto.png", dpi=220, facecolor=BG)
    fig.savefig(ASSETS / "ultibench_pareto.svg", facecolor=BG)
    plt.close(fig)


def render_chart_2_paired(ul_pts: list[dict], mj_pts: list[dict], opponent: str, title_num: int, out_stem: str) -> None:
    fig, ax = plt.subplots(figsize=(10.4, 6.4), dpi=220)
    fig.patch.set_facecolor(BG)
    apply_editorial_style(ax)
    ax.set_xscale("log")

    # Warm editorial category colors (100% real hardware recordings, no [real] prefix needed)
    cat_style = {
        "mit_push": ("MIT Push (n=191)", "#3D6A99", "o"),
        "copper_rings": ("Franka Ring Insert (n=120)", "#D97757", "s"),
        "ur12e_gripper": ("UR12e Gripper 8-DOF (n=36)", "#7A5C99", "^"),
        "silicone_biaxial": ("Silicone Biaxial FEM (n=15)", "#3E7C66", "D"),
    }

    if not mj_pts:
        ax.axvspan(1.0, 1e3, ymin=0.5, ymax=1.0, color=SOFT_SAGE, alpha=0.85, zorder=1)
        ax.axvspan(1e-2, 1.0, ymin=0.0, ymax=0.5, color=SOFT_CLAY, alpha=0.80, zorder=1)
        ax.axvline(1.0, color=INK, ls="--", lw=1.0, alpha=0.55, zorder=2)
        ax.axhline(0.0, color=INK, ls="--", lw=1.0, alpha=0.55, zorder=2)
        ax.set_xlim(1e-2, 1e3)
        ax.set_ylim(-105, 108)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.text(
            0.5, 0.54,
            "Pending Linux NVIDIA RTX GPU Run\n\n"
            "Run benchmarks/compare_vs_isaac.py on an Isaac Sim / PhysX 5 host\n"
            "to populate all 379 paired trials (Ultisim vs Isaac Sim).",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=11, fontweight="bold", color=INK,
            bbox=dict(boxstyle="round,pad=0.65", fc=PANEL, ec=SPINE, lw=1.1),
        )
        ax.set_xlabel(f"Speed ratio vs {opponent} (opponent time / Ultisim time, log scale; >1x = Ultisim faster)",
                      fontsize=10, color=INK, labelpad=8)
        ax.set_ylabel(f"Percentage of {opponent} error reduced away (%)",
                      fontsize=10, color=INK, labelpad=8)
        fig.text(0.08, 0.945, f"Ultisim vs {opponent}: Paired Per-Trial Advantage",
                 fontsize=15, fontweight="bold", color=INK)
        fig.text(0.08, 0.903, "379 held-out real-world tests | same axes and error-reduction metric as MuJoCo comparison",
                 fontsize=9.8, color=MUTED)
        fig.subplots_adjust(left=0.08, right=0.96, top=0.86, bottom=0.13)
        fig.savefig(ASSETS / f"{out_stem}.png", dpi=220, facecolor=BG)
        fig.savefig(ASSETS / f"{out_stem}.svg", facecolor=BG)
        plt.close(fig)
        return

    paired = []
    clipped_neg = 0
    for u, m in zip(ul_pts, mj_pts):
        sr = max(m["wall_ms"], 1e-4) / max(u["wall_ms"], 1e-4)
        err_m = max(0.0, 100.0 - m["similarity_pct"])
        err_u = max(0.0, 100.0 - u["similarity_pct"])
        er_raw = 100.0 * (err_m - err_u) / max(err_m, 1.0)
        if er_raw < -100.0:
            clipped_neg += 1
        paired.append({
            "category": u["category"],
            "speed_ratio": sr,
            "err_red_pct": max(-100.0, min(100.0, er_raw)),
            "err_red_raw": er_raw,
        })

    xs_all = [p["speed_ratio"] for p in paired]
    xmin = min(0.015, min(xs_all) * 0.55)
    xmax = max(2e5, max(xs_all) * 2.5)
    ylo, yhi = -100.0, 100.0
    zero_frac = 0.5

    ax.axvspan(1.0, xmax, ymin=zero_frac, ymax=1.0, color=SOFT_SAGE, alpha=0.85, zorder=1)
    ax.axvspan(xmin, 1.0, ymin=0.0, ymax=zero_frac, color=SOFT_CLAY, alpha=0.80, zorder=1)
    ax.axvline(1.0, color=INK, ls="--", lw=1.0, alpha=0.55, zorder=2)
    ax.axhline(0.0, color=INK, ls="--", lw=1.0, alpha=0.55, zorder=2)

    for cat, (label, color, marker) in cat_style.items():
        sub = [p for p in paired if p["category"] == cat]
        sx = [p["speed_ratio"] for p in sub]
        sy = [p["err_red_pct"] for p in sub]
        ax.scatter(sx, sy, c=color, marker=marker, alpha=0.42, s=26, edgecolors=BG, linewidths=0.35, zorder=3)
        med_x = float(np.median(sx))
        med_y = float(np.median(sy))
        sr_str = f"{med_x:.2f}x" if med_x < 0.1 else (f"{med_x:.1f}x" if med_x < 100 else f"{med_x:.0f}x")
        ax.scatter([med_x], [med_y], c=color, marker=marker, s=155, edgecolors=INK, linewidths=1.3,
                   label=f"{label}  [med {sr_str}, {med_y:+.0f}% err reduced]", zorder=6)

    n = len(paired)
    faster_pct = 100.0 * sum(1 for p in paired if p["speed_ratio"] > 1.0) / n
    better_pct = 100.0 * sum(1 for p in paired if p["err_red_raw"] >= 0.0) / n
    both_n = sum(1 for p in paired if p["speed_ratio"] > 1.0 and p["err_red_raw"] >= 0.0)
    both_pct = 100.0 * both_n / n
    med_sr = float(np.median(xs_all))
    med_er = float(np.median([p["err_red_raw"] for p in paired]))

    ax.text(
        0.98, 0.96,
        f"Pareto Win Quadrant (Faster & Less Error)\n"
        f"Both faster & >= accuracy: {both_pct:.1f}% ({both_n}/{n})\n"
        f"Faster than {opponent}: {faster_pct:.1f}%  |  Median speedup: {med_sr:.1f}x\n"
        f"Error reduced or tied: {better_pct:.1f}%  |  Median err reduced: {med_er:+.1f}%",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.8, fontweight="bold", color="#234E3D",
        bbox=dict(boxstyle="round,pad=0.4", fc=PANEL, ec="#A9CBB7", lw=1.0, alpha=0.96),
        zorder=8,
    )
    ax.text(0.02, 0.96, "Slower, Less Error\n(3D FEM silicone pad vs rigid)", transform=ax.transAxes,
            ha="left", va="top", fontsize=8.6, color=MUTED, fontweight="bold")
    ax.text(0.02, 0.035, "Slower & More Error", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=8.6, color="#A44A3F", fontweight="bold")
    if clipped_neg > 0:
        ax.text(0.98, 0.03, f"Note: {clipped_neg}/{n} trials clipped at -100% floor",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2, color=MUTED, style="italic")

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(-100, 100)
    ax.set_yticks([-100, -75, -50, -25, 0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.set_xlabel(f"Speed ratio vs {opponent} ({opponent} time / Ultisim time, log scale; >1x = Ultisim faster)",
                  fontsize=10.8, fontweight="bold", color=INK, labelpad=8)
    ax.set_ylabel(f"Percentage of {opponent} error reduced away (%)",
                  fontsize=10.8, fontweight="bold", color=INK, labelpad=8)

    fig.text(0.08, 0.945, f"Ultisim vs {opponent}: Paired Per-Trial Advantage",
             fontsize=15, fontweight="bold", color=INK)
    fig.text(0.08, 0.903,
             "362 held-out real hardware recordings (Balanced profile, equal DOFs) | large markers = medians",
             fontsize=9.8, color=MUTED)
    ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.11), frameon=True, facecolor=PANEL,
              edgecolor=GRID, fontsize=8.4, framealpha=0.96)
    fig.subplots_adjust(left=0.08, right=0.96, top=0.86, bottom=0.13)

    fig.savefig(ASSETS / f"{out_stem}.png", dpi=220, facecolor=BG)
    fig.savefig(ASSETS / f"{out_stem}.svg", facecolor=BG)
    plt.close(fig)


def main() -> None:
    pareto = json.loads((ROOT / "benchmarks" / "pareto_results.json").read_text())
    ub = json.loads((ROOT / "benchmarks" / "ultibench_results.json").read_text())
    ul_pts = ub["trials"]["ultisim"]
    mj_pts = ub["trials"]["mujoco_4_0_1"]
    is_pts = ub["trials"].get("isaac_sim") or []

    render_chart_1_pareto(pareto)
    render_chart_2_paired(ul_pts, mj_pts, "MuJoCo 4.0.1", 2, "ultibench_vs_mujoco_scatter")
    render_chart_2_paired(ul_pts, is_pts, "Isaac Sim 6.2 (PhysX 5)", 3, "ultibench_vs_isaac_scatter")
    print("Rendered all 3 UltiBench v0.3 real-only charts (including Isaac Sim if present).")


if __name__ == "__main__":
    main()
