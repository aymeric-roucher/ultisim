"""Render the UltiBench charts from a results file with the shared theme (benchmarks/chart_theme.py).

    env -u PYTHONPATH .venv/bin/python benchmarks/render_merged_charts.py [benchmarks/ultibench_merged_results_modal.json]

Outputs in assets/ (.png and .svg):
  1. ultibench_merged_regimes: per regime, every simulator's test error relative to MuJoCo default (holdout hollow).
  2. ultibench_merged_pareto: per regime, test error vs exclusive single-core throughput, one point per simulator.
  3. ultibench_merged_vs_<baseline>_scatter: paired per-trial charts for the first ultisim variant against MuJoCo tuned
     and Isaac default: X = duration ratio (ultisim time / baseline time, log), Y = share of the baseline's error
     removed (%); better is the top left.
Keeps main's working-tree additions to the v0.3 script: a hardware tag in every subtitle, an Isaac series when the
results have one, Y limits from the data.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_theme as th  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM_STYLE = {"ultisim": (th.ULTISIM, "o"), "mujoco_default": ("#8A9BBF", "s"), "mujoco_tuned": (th.MUJOCO, "s"),
             "isaac_default": (th.ISAAC, "^"), "isaac_tuned": ("#8FBFAE", "^")}
CAT_COLOURS = {"mit_push": "#2B2B2B", "copper_rings": "#9C7F00", "ur12e_gripper": "#7A4FA0",
               "silicone_biaxial": "#0072B2", "peg_hex_real": "#B5478F", "leaning_bolt": "#009E73"}
CAT_MARKERS = {"mit_push": "o", "copper_rings": "s", "ur12e_gripper": "^", "silicone_biaxial": "D",
               "peg_hex_real": "P", "leaning_bolt": "v"}


def style(sim: str) -> tuple[str, str]:
    return SIM_STYLE["ultisim" if sim.startswith("ultisim:") else sim]


def finite(v: object) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def hw_tag(report: dict) -> str:
    hw = report["hardware"]
    cpu = hw["cpu"] if hw["cpu"] != "unknown" else (f"{hw['cpuinfo'].get('vendor_id', '')} family "
                                                   f"{hw['cpuinfo'].get('cpu family', '')} model {hw['cpuinfo'].get('model', '')}")
    tag = f"{hw.get('compute', '')}: {cpu}, one pinned core per simulator"
    g = report.get("modal", {}).get("gpu_container")
    return tag + (f" | Isaac on {g['hardware']['gpu'].split(',')[0]}" if g else "")


def grid(n: int) -> tuple[plt.Figure, list[plt.Axes]]:
    cols = 3
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(19, 5.2 * rows + 1.8))
    fig.patch.set_facecolor(th.BG)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def chart_regimes(report: dict) -> None:
    cases = report["cases"]
    fig, axes = grid(len(cases))
    top = th.add_title(fig, "Error against real ground truth, per regime and simulator",
                       f"Test error divided by MuJoCo default (lower is better), hollow marker = holdout. {hw_tag(report)}")
    for ax, (name, r) in zip(axes, cases.items()):
        th.style_axes(ax, grid_axis="x")
        m = r["metric"]
        base = r["sims"]["mujoco_default"]["test"][m]
        sims = [s for s, v in r["sims"].items() if "test" in v and finite(v["test"][m] / base)]
        rel = [r["sims"][s]["test"][m] / base for s in sims]
        hold = [r["sims"][s]["holdout"][m] / base for s in sims if "holdout" in r["sims"][s]]
        for i, s in enumerate(sims):
            col, mk = style(s)
            ax.barh(i, rel[i], color=col, height=0.62, zorder=3)
            ax.text(rel[i], i, f"  {r['sims'][s]['test'][m]:.3g}", va="center", fontsize=th.ANNOT_SIZE, color=th.INK)
            if "holdout" in r["sims"][s]:
                ax.plot(r["sims"][s]["holdout"][m] / base, i, mk, mfc="none", mec=th.INK, ms=9, mew=1.6, zorder=4)
        ax.set_yticks(range(len(sims)), sims)
        ax.invert_yaxis()
        th.clean_axis(ax, "x", [0.0, max(rel + [v for v in hold if finite(v)]) * 1.25], max_intervals=5)
        ax.axvline(1.0, color=th.INK, lw=1.2, ls="--", zorder=2)
        tag = " (ANALYTIC truth)" if r["kind"] == "analytic" else ""
        ax.set_title(f"{name}{tag}: {m}", fontsize=th.LABEL_SIZE, color=th.INK, loc="left")
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, "ultibench_merged_regimes")


def chart_pareto(report: dict) -> None:
    cases = report["cases"]
    fig, axes = grid(len(cases))
    top = th.add_title(fig, "Accuracy against speed at the same CPU reservation",
                       f"Test error (lower is better) vs single-core throughput (log). {hw_tag(report)}")
    for ax, (name, r) in zip(axes, cases.items()):
        th.style_axes(ax)
        m, sk = r["metric"], r["speed_key"]
        pts = [(s, v["latency"][sk], v["test"][m]) for s, v in r["sims"].items()
               if "test" in v and finite(v.get("latency", {}).get(sk)) and finite(v["test"][m])]
        for s, x, y in pts:
            col, mk = style(s)
            ax.plot(x, y, mk, color=col, ms=12, mec=th.INK, mew=0.8, zorder=4)
            ax.annotate(s, (x, y), xytext=(8, 6), textcoords="offset points", fontsize=th.ANNOT_SIZE - 1, color=th.INK)
        th.clean_axis(ax, "x", [p[1] for p in pts], scale="log", powers=False)
        ys = [p[2] for p in pts]
        th.clean_axis(ax, "y", [0.0, max(ys) * 1.1], max_intervals=5)
        ax.set_title(f"{name}: {m}", fontsize=th.LABEL_SIZE, color=th.INK, loc="left")
        ax.set_xlabel(sk)
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, "ultibench_merged_pareto")


def chart_paired(report: dict, ultisim: str, baseline: str, stem: str) -> None:
    """Per trial: X = ultisim time / baseline time (log), Y = % of the baseline's error removed. Better: top left."""
    fig, ax = plt.subplots(figsize=(13, 9))
    fig.patch.set_facecolor(th.BG)
    th.style_axes(ax)
    xs, ys = [], []
    for name, r in report["cases"].items():
        u, b = r["sims"].get(ultisim, {}), r["sims"].get(baseline, {})
        if "test_trial_err" not in u or "test_trial_err" not in b:
            continue
        ru = [tu / tb for tu, tb in zip(u["latency"]["trial_ms"], b["latency"]["trial_ms"])]
        red = [100.0 * (eb - eu) / eb if eb > 0 else 0.0 for eu, eb in zip(u["test_trial_err"], b["test_trial_err"])]
        keep = [(x, max(-100.0, y)) for x, y in zip(ru, red) if finite(x) and x > 0 and finite(y)]
        ax.scatter([k[0] for k in keep], [k[1] for k in keep], s=46, c=CAT_COLOURS[name], marker=CAT_MARKERS[name],
                   alpha=0.75, edgecolors="none", zorder=3, label=f"{name} (n={len(keep)})")
        xs += [k[0] for k in keep]
        ys += [k[1] for k in keep]
    if not xs:
        plt.close(fig)
        return
    th.clean_axis(ax, "x", xs + [1.0], scale="log")
    th.clean_axis(ax, "y", [min(ys + [-10.0]), 100.0], unit="%")
    ax.axvline(1.0, color=th.INK, lw=1.2, ls="--", zorder=2)
    ax.axhline(0.0, color=th.INK, lw=1.2, ls="--", zorder=2)
    ax.set_xlabel(f"duration ratio: {ultisim} time / {baseline} time (log, < 1 means ultisim is faster)")
    ax.set_ylabel(f"share of {baseline} error removed")
    ax.text(0.02, 0.97, "better: faster and more accurate", transform=ax.transAxes, ha="left", va="top",
            fontsize=th.ANNOT_SIZE, color=th.ISAAC, fontweight="bold")
    faster = sum(x < 1 for x in xs) / len(xs) * 100
    better = sum(y > 0 for y in ys) / len(ys) * 100
    top = th.add_title(fig, f"{ultisim} vs {baseline}, paired per test trial",
                       f"{len(xs)} trials: {faster:.0f}% faster, {better:.0f}% more accurate. {hw_tag(report)}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=th.ANNOT_SIZE)
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, stem)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "ultibench_merged_results_modal.json"
    report = json.loads(path.read_text())
    chart_regimes(report)
    chart_pareto(report)
    first = next(s for s in next(iter(report["cases"].values()))["sims"] if s.startswith("ultisim:"))
    for baseline in ("mujoco_tuned", "isaac_default"):
        chart_paired(report, first, baseline, f"ultibench_merged_vs_{baseline}_scatter")
    print(f"Rendered the UltiBench charts in {th.ASSETS} from {path}")


if __name__ == "__main__":
    main()
