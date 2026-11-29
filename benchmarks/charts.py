"""Render the UltiBench charts from a results file with the shared theme (benchmarks/chart_theme.py).

    env -u PYTHONPATH .venv/bin/python benchmarks/charts.py [benchmarks/ultibench_results_modal.json]

Outputs in assets/ (.png and .svg):
  1. ultibench_regimes: per regime, every simulator's test error relative to MuJoCo default (holdout hollow).
  2. ultibench_pareto: per regime, test error vs exclusive single-core throughput, one point per simulator.
  3. ultibench_vs_<baseline>_scatter: paired per-trial charts for the first ultisim variant against MuJoCo tuned
     and Isaac default: X = duration ratio (ultisim time / baseline time, log), Y = share of the baseline's error
     removed (%); better is the top left.
  4. ultibench_effort: per regime, test error at default and at tuned solver settings, one line per simulator.
  5. ultibench_price: per regime, test error vs Modal price of the compute per million steps, one point per simulator.
  6. ultibench_headline: one dark chart, wall time per step (log) vs accuracy aggregated over all cases.
  7. ultibench_effort_curve: one line per simulator over its effort levels, time per step (log) vs one accuracy
     over all cases (needs benchmarks/results_effort.json from benchmarks/effort.py).
Every subtitle carries a hardware tag; an Isaac series is drawn when the results have one.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chart_theme as th  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIM_STYLE = {"ultisim": (th.ULTISIM, "o"), "mujoco_default": ("#8A9BBF", "s"), "mujoco_tuned": (th.MUJOCO, "s"),
             "isaac_default": (th.ISAAC, "^"), "isaac_tuned": ("#8FBFAE", "^")}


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
    th.save(fig, "ultibench_regimes")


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
        ul = [p for p in pts if p[0].startswith("ultisim:")]
        if len(ul) > 1 and all(math.isclose(p[2], ul[0][2], rel_tol=1e-6) for p in ul):  # one solver behind every variant
            pts = [("ultisim (both)", *ul[0][1:])] + [p for p in pts if p not in ul]
        for s, x, y in pts:
            col, mk = style("ultisim:" if s.startswith("ultisim") else s)
            ax.plot(x, y, mk, color=col, ms=12, mec=th.INK, mew=0.8, zorder=4)
            ax.annotate(s, (x, y), xytext=(6, -16 if "tuned" in s else 8), textcoords="offset points", fontsize=11, color=th.INK)
        th.clean_axis(ax, "x", [p[1] for p in pts], scale="log", max_intervals=3, powers=False)
        ys = [p[2] for p in pts]
        th.clean_axis(ax, "y", [0.0, max(ys) * 1.1], max_intervals=5)
        ax.set_title(f"{name}: {m}", fontsize=th.LABEL_SIZE, color=th.INK, loc="left")
        ax.set_xlabel(sk.replace("_per_s", "/s").replace("_", " ").capitalize())
        ax.set_ylabel("Test error")
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, "ultibench_pareto")


# Modal list prices in dollars per second (https://modal.com/pricing, 29 Nov 2026): one physical core, one Nvidia A10.
PRICE_CORE, PRICE_A10 = 0.0000131, 0.000306


def chart_price(report: dict) -> None:
    """Per regime: test error against the Modal price of the compute, one point per simulator (best is bottom left)."""
    cases = report["cases"]
    fig, axes = grid(len(cases))
    top = th.add_title(fig, "Accuracy against price of compute",
                       "Test error vs dollars per million steps at Modal list prices (log): one core for ultisim and MuJoCo, "
                       f"one A10 plus one core for Isaac Sim, memory not counted. Best is bottom left. {hw_tag(report)}")
    for ax, (name, r) in zip(axes, cases.items()):
        th.style_axes(ax)
        m, sk = r["metric"], r["speed_key"]
        pts = [(s, v["test"][m], 1e6 * (PRICE_CORE + PRICE_A10 * s.startswith("isaac")) / v["latency"][sk])
               for s, v in r["sims"].items() if "test" in v and finite(v.get("latency", {}).get(sk)) and finite(v["test"][m])]
        ul = [p for p in pts if p[0].startswith("ultisim:")]
        if len(ul) > 1 and all(math.isclose(p[1], ul[0][1], rel_tol=1e-6) for p in ul):  # one solver behind every variant
            pts = [p for p in pts if p not in ul[1:]]
        for s, x, y in pts:
            col, mk = style(s)
            ax.plot(x, y, mk, color=col, ms=12, mec=th.INK, mew=0.8, zorder=4)
            ax.annotate(s.replace("ultisim:default", "ultisim").replace("ultisim:world", "ultisim, coupled solver"), (x, y),
                        xytext=(8, -16 if "tuned" in s else 6), textcoords="offset points", fontsize=11, color=th.INK)
        xs = [p[1] for p in pts]
        wide = max(xs) / min(xs) > 30
        th.clean_axis(ax, "x", xs if wide else [0.0, max(xs) * 1.25], scale="log" if wide else "linear", max_intervals=5)
        th.clean_axis(ax, "y", [p[2] for p in pts], scale="log", unit=" $", max_intervals=4)
        ax.set_title(f"{name}: {m}", fontsize=th.LABEL_SIZE, color=th.INK, loc="left")
        ax.set_xlabel("Test error" + (" (log)" if wide else ""))
        ax.set_ylabel(f"Dollars per million {sk.replace('sim_s_per_wall_s', 'simulated seconds').replace('_per_s', '').replace('ctrl', 'control').replace('_', ' ')}")
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, "ultibench_price")


def chart_headline(report: dict) -> None:
    """One picture: wall time per step (log) against accuracy aggregated over every case, default to tuned settings.

    Accuracy of a simulator on a case = lowest test error of any simulator on that case / its own test error
    (1 = the best there, bounded so no case dominates); the big marker is the mean over the cases, at the geometric
    mean of the wall time per step. Small markers are the single cases."""
    dark, ink, soft = "#0D1117", "#F2F4F8", "#8B95A7"
    fam = {"ultisim": ("ultisim", "#FF6B4A", "o", ["ultisim:default"]),
           "mujoco": ("MuJoCo", "#5B9DFF", "s", ["mujoco_default", "mujoco_tuned"]),
           "isaac": ("Isaac Sim", "#3DDC97", "^", ["isaac_default", "isaac_tuned"])}
    cases = report["cases"]
    best = {n: min(v["test"][r["metric"]] for v in r["sims"].values() if "test" in v) for n, r in cases.items()}
    fig, ax = plt.subplots(figsize=(13, 8.2))
    fig.patch.set_facecolor(dark)
    ax.set_facecolor(dark)
    for label, col, mk, sims in fam.values():
        agg = []
        for s in sims:
            pts = [(1e3 / r["sims"][s]["latency"][r["speed_key"]], best[n] / r["sims"][s]["test"][r["metric"]])
                   for n, r in cases.items()]
            ax.scatter(*zip(*pts), s=46, marker=mk, color=col, alpha=0.5, linewidths=0, zorder=2)
            agg.append((math.exp(sum(math.log(x) for x, _ in pts) / len(pts)), 100 * sum(y for _, y in pts) / len(pts)))
        xs, ys = zip(*agg)
        ax.plot(xs, [y / 100 for y in ys], "-", color=col, lw=3.2, alpha=0.9, zorder=4, solid_capstyle="round")
        for width, alpha in ((30, 0.10), (20, 0.16)):  # glow
            ax.scatter(xs, [y / 100 for y in ys], s=width ** 2, color=col, alpha=alpha, linewidths=0, zorder=3)
        ax.scatter(xs, [y / 100 for y in ys], s=330, marker=mk, color=col, edgecolors=dark, linewidths=2.2, zorder=5)
        for k, (x, y) in enumerate(agg):
            name = label if len(agg) == 1 else f"{label}, {'default' if k == 0 else 'tuned'} settings"
            ax.annotate(f"{name}\n{y:.0f}% at {th.fmt_number(th.round_sig(x))} ms per step", (x, y / 100), xytext=(16, 10) if len(agg) == 1 else (-14, 20) if k == 0 else (16, -38),
                        textcoords="offset points", ha="right" if k == 0 and len(agg) > 1 else "left", color=ink, fontsize=13, fontweight="bold" if label == "ultisim" else "normal",
                        linespacing=1.35, zorder=6)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.04)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}%"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{th.fmt_number(v)} ms"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#30363D")
    ax.tick_params(colors=soft, labelsize=13, length=0, pad=8)
    ax.grid(True, which="major", color="#1C2330", linewidth=1.2)
    ax.set_axisbelow(True)
    ax.set_xlabel("Wall time per simulation step (log scale): left is faster", color=soft, fontsize=13.5, labelpad=12)
    ax.set_ylabel("Accuracy against real recordings: higher is closer to reality", color=soft, fontsize=13.5, labelpad=12)
    ax.annotate("better", xy=(0.03, 0.965), xytext=(0.115, 0.86), xycoords="axes fraction", color=ink, fontsize=13,
                fontweight="bold", arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.8, mutation_scale=16))
    fig.text(0.045, 0.955, "ultisim is closer to reality than MuJoCo and Isaac Sim, at CPU speed", color=ink, fontsize=21,
             fontweight="bold", va="top")
    fig.text(0.045, 0.905, f"Accuracy = mean over {len(cases)} cases of (lowest test error of any simulator / own test error).\nLarge markers: all cases, "
             "with a line from default to tuned solver settings. Small markers: single cases.", color=soft, fontsize=12.5, va="top", linespacing=1.4)
    fig.text(0.045, 0.022, f"UltiBench, test splits. {hw_tag(report)}. ultisim has no solver settings to tune.", color="#5E6878",
             fontsize=10)
    fig.tight_layout(rect=(0.02, 0.04, 0.98, 0.85))
    fig.savefig(th.ASSETS / "ultibench_headline.png", dpi=200, facecolor=dark)
    fig.savefig(th.ASSETS / "ultibench_headline.svg", facecolor=dark)
    plt.close(fig)


def chart_effort_curve(report: dict, effort: dict) -> None:
    """One line per simulator, one dot per effort level: time per step (log) against one accuracy over all cases.

    Accuracy on a case = lowest test error of any simulator and level on that case / own test error; the dot is the
    mean over the cases (a level that fails on a case scores 0 there), at the geometric mean of the time per step.
    Errors under a thousandth of the worst one on a case count as equal."""
    cases = report["cases"]
    series: dict[str, dict[str, dict[str, tuple[float, float]]]] = {"ultisim": {}, "MuJoCo": {}, "Isaac Sim": {}}
    for n, r in cases.items():
        m, sk = r["metric"], r["speed_key"]
        for sim, pub, key in (("ultisim", "ultisim:default", "ultisim"), ("MuJoCo", "mujoco_default", "mujoco")):
            base = effort["cases"][n][key]["medium"]["per_s"]
            for level, v in effort["cases"][n][key].items():
                series[sim].setdefault(level, {})[n] = ((math.inf, math.nan) if "failed" in v else
                                                        (v["error"], base / v["per_s"] / r["sims"][pub]["latency"][sk]))
        for level in ("default", "tuned"):
            v = r["sims"][f"isaac_{level}"]
            series["Isaac Sim"].setdefault(level, {})[n] = (v["test"][m], 1.0 / v["latency"][sk])
    # Errors under a thousandth of the worst finite one on a case count as equal (the leaning bolt: 1e-6 deg against 54).
    floor = {n: 1e-3 * max(lv[n][0] for sim in series.values() for lv in sim.values() if math.isfinite(lv[n][0])) for n in cases}
    best = {n: max(floor[n], min(lv[n][0] for sim in series.values() for lv in sim.values())) for n in cases}
    bg, ink, soft = "#FAF9F5", "#1F1E1D", "#6B6A66"
    colors = {"ultisim": "#E8603C", "MuJoCo": "#6F6E69", "Isaac Sim": "#1FA67A"}
    fig, ax = plt.subplots(figsize=(11, 7.2))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    for sim, levels in series.items():
        pts = []
        for level, per_case in levels.items():
            times = [t for _, t in per_case.values() if math.isfinite(t)]
            pts.append((1e3 * math.exp(sum(map(math.log, times)) / len(times)),
                        100 * sum(best[n] / max(e, floor[n]) for n, (e, _) in per_case.items()) / len(per_case), level))
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=colors[sim], lw=2.6, ms=12, mec=ink, mew=1.1, label=sim,
                zorder=4 if sim == "ultisim" else 3)
        for x, y, level in pts:
            ax.annotate(level.replace("medium", "med"), (x, y), xytext=(0, 12 if sim != "MuJoCo" else -20), textcoords="offset points",
                        ha="center", fontsize=10.5, color=ink)
    ax.set_xscale("log")
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: th.fmt_number(v)))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(ink)
    ax.tick_params(colors=ink, labelsize=11.5, length=5)
    ax.set_xlabel("Time per simulation step (ms, log scale)", color=ink, fontsize=12.5, labelpad=10)
    ax.set_ylabel("Accuracy against real recordings (%)", color=ink, fontsize=12.5, labelpad=10)
    fig.text(0.035, 0.955, "UltiBench", color=ink, fontsize=15, fontweight="bold", va="top")
    fig.text(0.965, 0.955, "Accuracy vs compute time", color=soft, fontsize=12, va="top", ha="right")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3, frameon=False, fontsize=12.5, handlelength=0, markerscale=0.9,
              labelcolor=ink, prop={"weight": "bold", "size": 12.5}, columnspacing=2.4, handletextpad=0.9)
    fig.text(0.035, 0.02, f"Accuracy: mean over {len(cases)} cases of (lowest test error of any simulator and level / own test error). ultisim "
             "and MuJoCo: four effort levels at the published friction fit;\nIsaac Sim: its published default and tuned runs (A10). "
             "Time per step: geometric mean over the cases, on the hardware of the published run. Errors under 1/1000 of the worst on a case count as equal.", color=soft, fontsize=8.2, linespacing=1.5)
    fig.tight_layout(rect=(0.01, 0.07, 0.99, 0.9))
    th.save(fig, "ultibench_effort_curve")


def chart_effort(report: dict) -> None:
    """One line per simulator from default solver settings to settings tuned on train; ultisim has none to tune."""
    cases = report["cases"]
    fig, axes = grid(len(cases))
    top = th.add_title(fig, "Test error against tuning effort, per regime and simulator",
                       "Left: default solver settings, physical parameters fitted on train. Right: solver settings also tuned on "
                       f"train. ultisim has no solver settings to tune (flat line). Lower is better. {hw_tag(report)}")
    for ax, (name, r) in zip(axes, cases.items()):
        th.style_axes(ax, grid_axis="y")
        m = r["metric"]
        err = lambda s: r["sims"][s]["test"][m]  # noqa: E731
        u = next(s for s in r["sims"] if s.startswith("ultisim:"))
        lines = [("ultisim", th.ULTISIM, "o", [err(u)] * 2)] + [
            (lab, col, mk, [err(f"{k}_default"), err(f"{k}_tuned")])
            for lab, k, col, mk in (("MuJoCo", "mujoco", th.MUJOCO, "s"), ("Isaac Sim", "isaac", th.ISAAC, "^")) if f"{k}_tuned" in r["sims"]]
        for lab, col, mk, ys in lines:
            ax.plot([0, 1], ys, marker=mk, color=col, lw=2.6, ms=11, mec=th.INK, mew=0.8, zorder=4, label=lab)
        ys = [y for line in lines for y in line[3]]
        wide = max(ys) / min(ys) > 30
        th.clean_axis(ax, "y", ys if wide else [0.0, max(ys) * 1.1], scale="log" if wide else "linear", max_intervals=5)
        ax.set_xlim(-0.45, 1.45)
        for x in (0, 1):  # value labels, pushed apart where two simulators nearly coincide
            f = 0.0
            for y, col in sorted((line[3][x], line[1]) for line in lines):
                f = max(ax.transAxes.inverted().transform(ax.transData.transform((x, y)))[1], f + 0.045)
                ax.text(0.19 if x == 0 else 0.81, f, f"{y:.3g}", transform=ax.transAxes, ha="right" if x == 0 else "left",
                        va="center", fontsize=th.ANNOT_SIZE, color=col)
        ax.set_xticks([0, 1], ["Default settings", "Tuned settings"])
        ax.set_title(f"{name}: {m}" + (" (log)" if wide else ""), fontsize=th.LABEL_SIZE, color=th.INK, loc="left")
    axes[0].legend(frameon=False, fontsize=th.ANNOT_SIZE, loc="best")
    fig.tight_layout(rect=(0, 0, 1, top))
    th.save(fig, "ultibench_effort")


def chart_paired(report: dict, ultisim: str, baseline: str, stem: str) -> None:
    """Per test trial: ultisim time / baseline time against the share of the baseline's error removed."""
    points: dict[str, list[tuple[float, float]]] = {}
    for name, r in report["cases"].items():
        u, b = r["sims"].get(ultisim, {}), r["sims"].get(baseline, {})
        if "test_trial_err" not in u or "test_trial_err" not in b:
            continue
        ratio = [tu / tb for tu, tb in zip(u["latency"]["trial_ms"], b["latency"]["trial_ms"])]
        removed = [100.0 * (eb - eu) / eb if eb > 0 else 0.0 for eu, eb in zip(u["test_trial_err"], b["test_trial_err"])]
        points[name] = [(x, y) for x, y in zip(ratio, removed) if finite(x) and x > 0 and finite(y)]
    if any(points.values()):
        th.paired_scatter(points, ultisim, baseline, "test trials", hw_tag(report), stem)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "benchmarks" / "ultibench_results_modal.json"
    report = json.loads(path.read_text())
    chart_regimes(report)
    chart_pareto(report)
    chart_headline(report)
    effort = ROOT / "benchmarks" / "results_effort.json"
    if effort.exists():
        chart_effort_curve(report, json.loads(effort.read_text()))
    chart_effort(report)
    chart_price(report)
    first = next(s for s in next(iter(report["cases"].values()))["sims"] if s.startswith("ultisim:"))
    for baseline in ("mujoco_tuned", "isaac_default"):
        chart_paired(report, first, baseline, f"ultibench_vs_{baseline}_scatter")
    print(f"Rendered the UltiBench charts in {th.ASSETS} from {path}")


if __name__ == "__main__":
    main()
