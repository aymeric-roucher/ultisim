"""Render every UltiBench chart from saved results, in the shared theme of chart_theme.py.

Reads `benchmarks/pareto_results.json`, `benchmarks/ultibench_results.json` and
`benchmarks/scatter_points.json`, so re-rendering takes a couple of seconds and never reruns physics.

Outputs (PNG + SVG under assets/):
  ultibench_pareto, ultibench_vs_mujoco_scatter, ultibench_vs_isaac_scatter,
  ultibench_headline_scatter, scatter_duration_vs_perf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chart_theme import (
    ANNOT_SIZE,
    CATEGORY_STYLE,
    INK,
    ISAAC,
    LOSS_WASH,
    MUJOCO,
    TICK_SIZE,
    ULTISIM,
    WIN_WASH,
    add_title,
    clean_axis,
    footnote,
    ratio_label,
    round_sig,
    save,
    style_axes,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("fast", "balanced", "accurate", "ultra")


def render_chart_1_pareto(pareto: dict) -> None:
    ul = pareto["pareto_ultisim"]
    mj = pareto["pareto_mujoco_4_0_1"]
    ul_x = [ul[p]["median_ms"] for p in PROFILES]
    ul_y = [ul[p]["macro_sim_pct"] for p in PROFILES]
    mj_x = [mj[p]["median_ms"] for p in PROFILES]
    mj_y = [mj[p]["macro_sim_pct"] for p in PROFILES]

    fig, ax = plt.subplots(figsize=(12, 7))
    style_axes(ax)
    ax.plot(ul_x, ul_y, "-o", color=ULTISIM, lw=3, markersize=10, markeredgecolor="white", markeredgewidth=1.5,
            zorder=5)
    ax.plot(mj_x, mj_y, "-s", color=MUJOCO, lw=3, markersize=9.5, markeredgecolor="white", markeredgewidth=1.5,
            zorder=4)
    ul_off = {"fast": (0, 13), "balanced": (0, 13), "accurate": (0, -24), "ultra": (-6, 13)}
    mj_off = {"fast": (14, -4), "balanced": (14, -4), "accurate": (-14, -4), "ultra": (0, -24)}
    for name, x, y in zip(PROFILES, ul_x, ul_y):
        ax.annotate(f"{name} {y:.1f}%", (x, y), xytext=ul_off[name], textcoords="offset points",
                    ha="left" if name == "ultra" else "center", fontsize=ANNOT_SIZE - 1, color=ULTISIM, fontweight="bold")
    for name, x, y in zip(PROFILES, mj_x, mj_y):
        dx, dy = mj_off[name]
        ax.annotate(f"{name} {y:.1f}%", (x, y), xytext=(dx, dy), textcoords="offset points",
                    ha="right" if dx < 0 else ("left" if dx else "center"), fontsize=ANNOT_SIZE - 1, color=MUJOCO, fontweight="bold")
    for name, xs, ys, color in (("Ultisim", ul_x, ul_y, ULTISIM), ("MuJoCo 4.0.1", mj_x, mj_y, MUJOCO)):
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(22, 0), textcoords="offset points", ha="left", va="center",
                    color=color, fontsize=ANNOT_SIZE + 2, fontweight="bold")

    clean_axis(ax, "x", ul_x + mj_x, scale="log", unit=" ms")
    clean_axis(ax, "y", ul_y + mj_y, unit="%")
    ax.text(0.02, 0.03, "\u2196 Better: up and left", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=ANNOT_SIZE, color=ISAAC, fontweight="bold")
    ax.set_xlabel("Median wall time per trial (log scale; left is faster)")
    ax.set_ylabel("Motion similarity to real robot\n(mean of 5 regime scores)")

    best_ul = max(PROFILES, key=lambda p: ul[p]["macro_sim_pct"])
    best_mj = max(PROFILES, key=lambda p: mj[p]["macro_sim_pct"])
    top = add_title(
        fig,
        f"Ultisim beats MuJoCo 4.0.1 at every profile; at balanced it is about "
        f"{mj['balanced']['median_ms'] / ul['balanced']['median_ms']:.0f}x faster and "
        f"{ul['balanced']['macro_sim_pct'] - mj['balanced']['macro_sim_pct']:.0f} percentage points closer to reality "
        "(profile sweep)",
        f"Ultisim's fastest profile is still {mj[best_mj]['median_ms'] / ul['fast']['median_ms']:.0f}x faster than "
        f"MuJoCo's most accurate one and {ul['fast']['macro_sim_pct'] - mj[best_mj]['macro_sim_pct']:.0f} points closer. "
        f"Speed-ups are ratios of median trial times in the profile sweep (balanced "
        f"{mj['balanced']['median_ms'] / ul['balanced']['median_ms']:.1f}x). Similarity is the unweighted regime mean; "
        "the headline chart gives the smaller trial-weighted gap. 379 held-out tests, Apple M4.",
    )
    bottom = footnote(fig, "Y axis starts at 40%. Timings come from the profile sweep, a separate run from the headline "
             "chart: compare ratios, not absolute times.\nIsaac Sim (PhysX 5) pending a Linux NVIDIA GPU run.")
    fig.subplots_adjust(left=0.11, right=0.8, top=top - 0.04, bottom=bottom)
    save(fig, "ultibench_pareto")


def paired_trials(ul_pts: list[dict], opp_pts: list[dict]) -> list[dict]:
    """Per-trial duration ratio (Ultisim time / opponent time) and percentage of opponent error removed."""
    paired = []
    for u, m in zip(ul_pts, opp_pts, strict=True):
        if u["category"] != m["category"] or u["id"] != m["id"]:
            raise ValueError(f"unpaired trials: {u['id']} vs {m['id']}")
        err_m = max(0.0, 100.0 - m["similarity_pct"])
        err_u = max(0.0, 100.0 - u["similarity_pct"])
        er_raw = 100.0 * (err_m - err_u) / max(err_m, 1.0)
        paired.append({
            "category": u["category"],
            "duration_ratio": max(u["wall_ms"], 1e-4) / max(m["wall_ms"], 1e-4),
            "err_red_pct": max(-100.0, min(100.0, er_raw)),
            "err_red_raw": er_raw,
        })
    return paired


def paired_stats(paired: list[dict]) -> dict:
    n = len(paired)
    faster = [p["duration_ratio"] < 1.0 for p in paired]
    better = [p["err_red_raw"] >= 0.0 for p in paired]
    return {
        "n_trials": n,
        "faster_pct": 100.0 * sum(faster) / n,
        "better_or_tied_pct": 100.0 * sum(better) / n,
        "pareto_win_both_pct": 100.0 * sum(f and b for f, b in zip(faster, better)) / n,
        "median_duration_ratio": float(np.median([p["duration_ratio"] for p in paired])),
        "median_speed_ratio": float(np.median([1.0 / p["duration_ratio"] for p in paired])),
        "median_error_reduced_pct": float(np.median([p["err_red_raw"] for p in paired])),
    }


def render_chart_2_paired(paired: list[dict], opponent: str, out_stem: str, reference: list[dict]) -> None:
    """Paired scatter. `reference` (the MuJoCo pairs) sets the shared x range and regime sizes so the charts match."""
    x_values = [p["duration_ratio"] for p in reference]
    fig, ax = plt.subplots(figsize=(12, 7))
    style_axes(ax)
    clean_axis(ax, "x", x_values, scale="log", unit="x", powers=True)
    ax.tick_params(axis="x", labelsize=TICK_SIZE + 2)  # superscripts render small
    clean_axis(ax, "y", [-100.0, 100.0], unit="%", max_intervals=8)
    xlo, xhi = ax.get_xlim()
    ax.fill_between([xlo, 1.0], 0, 100, color=WIN_WASH, zorder=0.5, lw=0)
    ax.fill_between([1.0, xhi], -100, 0, color=LOSS_WASH, zorder=0.5, lw=0)
    ax.axvline(1.0, color=INK, ls="--", lw=1.3, zorder=2)
    ax.axhline(0.0, color=INK, ls="--", lw=1.3, zorder=2)
    ax.text(0.015, 0.975, "Better: faster and less error", transform=ax.transAxes, ha="left", va="top",
            fontsize=ANNOT_SIZE, color=ISAAC, fontweight="bold")
    ax.text(0.985, 0.025, "Worse:\nslower,\nmore error", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=ANNOT_SIZE, color="#A13A2A", fontweight="bold", linespacing=1.15)
    ax.set_xlabel(f"Duration ratio: Ultisim time / {opponent} time (log scale; left of 1x = Ultisim faster)")
    ax.set_ylabel(f"Error reduction vs {opponent}\n(higher is better)")

    if not paired:
        ax.text(0.5, 0.5, "PENDING\nNo paired data yet:\nawaiting a Linux NVIDIA GPU run",
                transform=ax.transAxes, ha="center", va="center", fontsize=ANNOT_SIZE + 2, color=INK,
                bbox=dict(boxstyle="round,pad=0.7", fc="white", ec=INK, lw=1.2))
        top = add_title(fig, f"Ultisim vs {opponent}: paired per-trial comparison pending",
                        "Same axes, metric and 379 held-out tests as the MuJoCo 4.0.1 chart; to be filled once the run "
                        "completes.")
        ax.legend(handles=[plt.Line2D([0], [0], marker=mk, ls="", markerfacecolor=c, markeredgecolor=INK,
                                      markersize=12,
                                      label=f"{lab} (n={sum(p['category'] == cat for p in reference)})")
                           for cat, (lab, c, mk) in CATEGORY_STYLE.items()],
                  loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=ANNOT_SIZE + 0.5,
                  title="Regime (no data yet)", title_fontsize=ANNOT_SIZE + 0.5, alignment="left", labelspacing=1.1,
                  borderaxespad=0)
        bottom = footnote(fig, f"Error reduction = 1 \u2212 Ultisim error / {opponent} error; +100% means Ultisim has zero error.")
        fig.subplots_adjust(left=0.13, right=0.68, top=top - 0.04, bottom=bottom)
        save(fig, out_stem)
        return

    for cat, (label, color, marker) in CATEGORY_STYLE.items():
        sub = [p for p in paired if p["category"] == cat]
        sx = [p["duration_ratio"] for p in sub]
        sy = [p["err_red_pct"] for p in sub]
        inside = [p["err_red_raw"] >= -100.0 for p in sub]
        ax.scatter([x for x, k in zip(sx, inside) if k], [y for y, k in zip(sy, inside) if k], c=color, marker=marker,
                   alpha=0.45 if len(sub) > 150 else 0.8, s=30, edgecolors="white", linewidths=0.4, zorder=10, clip_on=False)
        ax.scatter([x for x, k in zip(sx, inside) if not k], [-100.0] * inside.count(False), facecolors="none",
                   edgecolors=color, marker=marker, s=55, linewidths=1.6, zorder=10, clip_on=False)
        mx, my = float(np.median(sx)), float(np.median(sy))
        ax.scatter([mx], [my], c=color, marker=marker, s=190, edgecolors=INK, linewidths=1.5, zorder=11,
                   clip_on=False, label=f"{label} (n={len(sub)})\nmedian {ratio_label(mx)}, {round(my):+d}%".replace("+0%", "0%"))

    min_med = min(float(np.median([p["duration_ratio"] for p in paired if p["category"] == c])) for c in CATEGORY_STYLE)
    st = paired_stats(paired)
    clipped = sum(1 for p in paired if p["err_red_raw"] < -100.0)
    clipped_by = ", ".join(f"{n} {CATEGORY_STYLE[c][0]}" for c in CATEGORY_STYLE
                           if (n := sum(p["category"] == c and p["err_red_raw"] < -100.0 for p in paired)))
    lowest = min(p["err_red_raw"] for p in paired)
    top = add_title(
        fig,
        f"Ultisim runs faster than {opponent} on {st['faster_pct']:.0f}% of {st['n_trials']} paired held-out "
        f"tests and cuts or ties its error on {st['better_or_tied_pct']:.0f}%",
        f"Balanced profile. Median of per-trial duration ratios {ratio_label(st['median_duration_ratio'])}; median error "
        f"reduction {st['median_error_reduced_pct']:.1f}%; faster and at least as accurate on "
        f"{st['pareto_win_both_pct']:.0f}%.",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=ANNOT_SIZE + 0.5,
              title="Regime (large marker = median)", title_fontsize=ANNOT_SIZE + 0.5, alignment="left",
              labelspacing=1.1, borderaxespad=0)
    bottom = footnote(fig, f"Open markers: {clipped} of {st['n_trials']} trials ({clipped_by}) fall below \u2212100% "
             f"(lowest \u2212{-lowest:,.0f}%) and are drawn at \u2212100%. "
             f"Smallest median ratio {ratio_label(min_med)} means about {round_sig(1 / min_med):,.10g}x faster. Leaning "
             "bolt median drawn at +99%.\nError reduction = 1 \u2212 Ultisim error / MuJoCo error (+100% = zero error). Timings from the "
             "same run as the headline chart, whose ratio of median times differs from the median of per-trial ratios.")
    fig.subplots_adjust(left=0.13, right=0.68, top=top - 0.04, bottom=bottom)
    save(fig, out_stem)


def main() -> None:
    from make_scatter import plot_scatter
    from ultibench import plot_headline

    pareto = json.loads((ROOT / "benchmarks" / "pareto_results.json").read_text())
    ub = json.loads((ROOT / "benchmarks" / "ultibench_results.json").read_text())
    sc = json.loads((ROOT / "benchmarks" / "scatter_points.json").read_text())

    render_chart_1_pareto(pareto)
    paired = paired_trials(ub["trials"]["ultisim"], ub["trials"]["mujoco_4_0_1"])
    render_chart_2_paired(paired, "MuJoCo 4.0.1", "ultibench_vs_mujoco_scatter", paired)
    render_chart_2_paired([], "Isaac Sim (PhysX 5)", "ultibench_vs_isaac_scatter", paired)
    plot_headline(ub["summary"])
    plot_scatter(sc["mit_push"]["ultisim"], sc["mit_push"]["mujoco_4_0_1"],
                 sc["leaning_bolt"]["ultisim"], sc["leaning_bolt"]["mujoco_4_0_1"],
                 sc["parallel_pinch"]["ultisim"], sc["parallel_pinch"]["mujoco_4_0_1"])
    print("Rendered all 5 UltiBench charts.")


if __name__ == "__main__":
    main()
