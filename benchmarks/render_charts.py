"""Render the UltiBench charts from a results file (no simulation, under a few seconds).

    env -u PYTHONPATH .venv/bin/python benchmarks/render_charts.py [benchmarks/ultibench_results_modal.json]

Outputs (v0.3 editorial theme):
  1. assets/ultibench_regimes.png (+ .svg): per regime, every simulator's test error relative to MuJoCo default
     (holdout as a hollow marker); lower is better.
  2. assets/ultibench_pareto.png (+ .svg): per regime, test error vs exclusive single-core throughput, one point per
     simulator: the accuracy-vs-speed frontier at the same CPU reservation.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

BG, PANEL, INK, MUTED, GRID = "#FAF9F6", "#FFFFFF", "#191918", "#6B6964", "#E7E4DC"
SIM_STYLE = {"ultisim": ("#D97757", "o"), "mujoco_default": ("#9AA3AF", "s"), "mujoco_tuned": ("#4B5563", "s"),
             "isaac_default": ("#9CC3B4", "^"), "isaac_tuned": ("#52796F", "^")}


def style(sim: str) -> tuple[str, str]:
    return SIM_STYLE["ultisim" if sim.startswith("ultisim:") else sim]


def editorial(ax: plt.Axes) -> None:
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelsize=8.5)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)


def finite(v: object) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def panels(n: int) -> tuple[plt.Figure, list[plt.Axes]]:
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12.5, 3.6 * rows), dpi=200)
    fig.patch.set_facecolor(BG)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def header(fig: plt.Figure, title: str, report: dict) -> None:
    hw = report["hardware"]
    fig.text(0.04, 0.975, title, fontsize=14, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.945, f"{hw['cpu']} | GPU {hw['gpu']} | MuJoCo {hw['mujoco']} | train-only fits, test split shown",
             fontsize=8.5, color=MUTED, va="top")


def chart_regimes(report: dict) -> None:
    cases = report["cases"]
    fig, axes = panels(len(cases))
    for ax, (name, r) in zip(axes, cases.items()):
        editorial(ax)
        m = r["metric"]
        base = r["sims"]["mujoco_default"]["test"][m]
        sims = [s for s, v in r["sims"].items() if "test" in v]
        for i, s in enumerate(sims):
            v = r["sims"][s]
            col, mk = style(s)
            rel = v["test"][m] / base
            ax.barh(i, rel if finite(rel) else 0.0, color=col, zorder=3, height=0.62)
            ax.text(rel if finite(rel) else 0.0, i, f"  {v['test'][m]:.3g}", va="center", fontsize=7.5, color=INK)
            if "holdout" in v and finite(v["holdout"][m] / base):
                ax.plot(v["holdout"][m] / base, i, mk, mfc="none", mec=INK, ms=6, zorder=4)
        ax.set_yticks(range(len(sims)), sims, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(1.0, color=INK, lw=0.8, ls="--", zorder=2)
        tag = " (ANALYTIC)" if r["kind"] == "analytic" else ""
        ax.set_title(f"{name}{tag}: {m}", fontsize=9.5, fontweight="bold", color=INK, loc="left")
        ax.set_xlabel("test error / MuJoCo default (lower is better)", fontsize=8, color=MUTED)
    header(fig, "UltiBench: error against real ground truth, every simulator", report)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"ultibench_regimes.{ext}", facecolor=BG)
    plt.close(fig)


def chart_pareto(report: dict) -> None:
    cases = report["cases"]
    fig, axes = panels(len(cases))
    for ax, (name, r) in zip(axes, cases.items()):
        editorial(ax)
        ax.set_xscale("log")
        m, sk = r["metric"], r["speed_key"]
        for s, v in r["sims"].items():
            lat = v.get("latency", {})
            if "test" not in v or not finite(lat.get(sk)) or not finite(v["test"][m]):
                continue
            col, mk = style(s)
            ax.plot(lat[sk], v["test"][m], mk, color=col, ms=8, mec=INK, mew=0.6, zorder=4)
            ax.annotate(s, (lat[sk], v["test"][m]), xytext=(5, 4), textcoords="offset points", fontsize=7, color=INK)
        ax.set_title(f"{name}: {m} vs speed", fontsize=9.5, fontweight="bold", color=INK, loc="left")
        ax.set_xlabel(f"{sk} (one pinned core, exclusive; log)", fontsize=8, color=MUTED)
        ax.set_ylabel(f"test {m}", fontsize=8, color=MUTED)
    header(fig, "UltiBench: accuracy vs speed at the same CPU reservation (down and right is better)", report)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"ultibench_pareto.{ext}", facecolor=BG)
    plt.close(fig)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "ultibench_results_modal.json"
    report = json.loads(path.read_text())
    ASSETS.mkdir(exist_ok=True)
    chart_regimes(report)
    chart_pareto(report)
    print(f"Rendered assets/ultibench_regimes and assets/ultibench_pareto from {path}")


if __name__ == "__main__":
    main()
