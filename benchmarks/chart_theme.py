"""Shared UltiBench chart theme: palette, legible axes, clean axis limits and saving.

Every chart script imports this module so all charts look like one system.
"""
from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ASSETS.mkdir(exist_ok=True)

BG = "#FFFFFF"
INK = "#1A1A1A"        # titles, spines, ticks, tick labels
MUTED = "#383838"      # subtitles and notes (11:1 contrast on white)
GRID = "#ECEAE6"

ULTISIM = "#C8553D"    # terracotta
MUJOCO = "#2F4B7C"     # deep blue
ISAAC = "#3E7C66"      # sage green
WIN_WASH = "#E3F0E7"
LOSS_WASH = "#F8E1DB"

CATEGORY_STYLE: dict[str, tuple[str, str, str]] = {
    # key: (label, colour, marker). Okabe-Ito based, avoiding the simulators' terracotta, navy and sage.
    "mit_push": ("MIT Push", "#2B2B2B", "o"),
    "copper_rings": ("Franka ring insert", "#9C7F00", "s"),
    "ur12e_gripper": ("UR12e gripper 8-DOF", "#7A4FA0", "^"),
    "silicone_biaxial": ("Silicone biaxial FEM", "#0072B2", "D"),
    "leaning_bolt": ("Leaning bolt 60 s creep (analytic)", "#009E73", "v"),
    "parallel_pinch": ("2F-140 FEM pad pinch (analytic)", "#B5478F", "P"),
    "peg_hex_real": ("Hex peg insertion", "#B5478F", "P"),
}

TITLE_SIZE = 17
SUBTITLE_SIZE = 14
LABEL_SIZE = 13.5
TICK_SIZE = 14
ANNOT_SIZE = 12
FOOTNOTE_SIZE = 13
SPINE_WIDTH = 1.6

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "svg.fonttype": "none",
        "axes.titleweight": "bold",
    }
)


def style_axes(ax: plt.Axes, grid_axis: Literal["both", "x", "y"] = "both") -> None:
    """Dark, thick left/bottom spines, large dark tick labels, light major grid."""
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(SPINE_WIDTH)
    ax.tick_params(which="major", colors=INK, labelcolor=INK, labelsize=TICK_SIZE, length=7, width=SPINE_WIDTH)
    ax.tick_params(which="minor", colors=INK, length=4, width=1.0)
    ax.grid(True, axis=grid_axis, which="major", color=GRID, linewidth=1.0, zorder=0)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_size(LABEL_SIZE)
    ax.yaxis.label.set_size(LABEL_SIZE)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def nice_linear_limits(vmin: float, vmax: float, max_intervals: int = 7) -> tuple[float, float, float]:
    """Smallest (lo, hi, step) with step in {1, 2, 5} x 10^k, lo <= vmin, hi >= vmax, lo and hi multiples of step."""
    if not vmax > vmin:
        raise ValueError(f"need vmax > vmin, got {vmin}, {vmax}")
    k = math.floor(math.log10((vmax - vmin) / max_intervals))
    while True:
        for m in (1, 2, 5):
            step = m * 10.0 ** k
            lo = math.floor(vmin / step + 1e-9) * step
            hi = math.ceil(vmax / step - 1e-9) * step
            if round((hi - lo) / step) <= max_intervals:
                return lo, hi, step
        k += 1


def fmt_number(v: float) -> str:
    """Plain decimal with no scientific notation: 0.00003, 0.5, 20, 1,000."""
    if v == 0 or abs(v) >= 1:
        return f"{v:,.10g}"
    decimals = 1 - math.floor(math.log10(abs(v)))
    return f"{v:.{decimals}f}".rstrip("0").rstrip(".")


def tick_label(v: float, unit: str, decimals: int | None = None, powers: bool = False) -> str:
    """Tick text. `decimals` fixes linear precision; `powers` writes 10^k; ms of 1000 or more become seconds."""
    if powers and v < 1:
        return f"$10^{{{round(math.log10(v))}}}${unit}"
    if unit == " ms" and v >= 1000:
        return f"{fmt_number(v / 1000)} s"
    text = f"{v:,.{decimals}f}" if decimals is not None else fmt_number(v)
    return f"{text.replace('-', '\u2212')}{unit}"


def ratio_label(r: float) -> str:
    """Two significant digits, plain decimal."""
    r = round_sig(r)
    if r >= 0.01:
        return f"{fmt_number(r)}x"
    return f"{fmt_number(r)}x"


def footnote(fig: plt.Figure, text: str, x: float = 0.02) -> float:
    """Grey note at the bottom left, each paragraph wrapped to the figure width.

    Returns the axes `bottom` (figure fraction) that leaves room for the note plus x tick labels and x label.
    """
    width = int(fig.get_size_inches()[0] * (1 - 2 * x) * 72 / (FOOTNOTE_SIZE * 0.55))
    lines = [line for para in text.split("\n") for line in textwrap.wrap(para, width=width)]
    fig.text(x, 0.015, "\n".join(lines), fontsize=FOOTNOTE_SIZE, color=MUTED, ha="left", va="bottom")
    fig_h = fig.get_size_inches()[1]
    return 0.015 + (len(lines) * FOOTNOTE_SIZE * 1.2 / 72 + 1.0) / fig_h


def round_sig(v: float, sig: int = 2) -> float:
    return round(v, sig - 1 - math.floor(math.log10(abs(v))))


def clean_axis(
    ax: plt.Axes,
    axis: Literal["x", "y"],
    values: list[float],
    scale: Literal["linear", "log"] = "linear",
    unit: str = "",
    max_intervals: int = 7,
    powers: bool = False,
) -> None:
    """Set clean limits containing every value, with ticks on those limits and an optional unit suffix."""
    target = ax.xaxis if axis == "x" else ax.yaxis
    set_lim = ax.set_xlim if axis == "x" else ax.set_ylim
    vmin, vmax = min(values), max(values)
    if scale == "log":
        # Log axes are not rounded: limits hug the data with a 5% margin of the log span on each side.
        (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
        pad = max((vmax / vmin) ** 0.05, 1.15)
        lo, hi = vmin / pad, vmax * pad
        mults = (1,) if hi / lo >= 10 else (1, 2, 3, 4, 5, 6, 7, 8, 9)
        ticks = [m * 10.0 ** k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
                 for m in mults if lo <= m * 10.0 ** k <= hi]
        if len(ticks) > max_intervals + 1:
            ticks = ticks[:: math.ceil(len(ticks) / (max_intervals + 1))]
        target.set_major_locator(mticker.FixedLocator(ticks))
        target.set_minor_locator(mticker.LogLocator(subs=tuple(range(2, 10))))
        target.set_minor_formatter(mticker.NullFormatter())
    else:
        lo, hi, step = nice_linear_limits(vmin, vmax, max_intervals)
        n = round((hi - lo) / step)
        target.set_major_locator(mticker.FixedLocator([lo + i * step for i in range(n + 1)]))
        decimals = max(0, -math.floor(math.log10(step) + 1e-9))
        target.set_major_formatter(mticker.FuncFormatter(lambda v, _: tick_label(v, unit, decimals=decimals)))
    set_lim(lo, hi)
    if scale == "log":
        target.set_major_formatter(mticker.FuncFormatter(lambda v, _: tick_label(v, unit, powers=powers)))


def add_title(fig: plt.Figure, title: str, subtitle: str, x: float = 0.02) -> float:
    """Left-aligned takeaway title and grey subtitle, wrapped to the figure width.

    Returns the figure-fraction y just below the subtitle, for placing the axes top.
    """
    fig_w, fig_h = fig.get_size_inches()
    usable_pt = fig_w * (1 - 2 * x) * 72

    def wrap(text: str, size: float, em: float) -> list[str]:
        return textwrap.wrap(text, width=int(usable_pt / (size * em)))

    y = 1 - 0.18 / fig_h
    for lines, size, weight, color, em in ((wrap(title, TITLE_SIZE, 0.66), TITLE_SIZE, "bold", INK, 0.66),
                                          (wrap(subtitle, SUBTITLE_SIZE, 0.56), SUBTITLE_SIZE, "normal", MUTED, 0.56)):
        fig.text(x, y, "\n".join(lines), fontsize=size, fontweight=weight, color=color, ha="left", va="top",
                 linespacing=1.25)
        y -= (len(lines) * size * 1.25 + 6) / 72 / fig_h
    return y


def paired_scatter(points: dict[str, list[tuple[float, float]]], ours: str, baseline: str, what: str, tail: str,
                   stem: str) -> None:
    """Paired per-trial chart. points: category -> (our time / baseline time, share of the baseline's error removed
    in %), one pair per trial. X is log (below 1 = faster), Y is clipped at -100 %; each category's median is the
    large marker. Subtitle: "<n> <what>: ..% faster, ..% as accurate or better. <tail>"."""
    fig, ax = plt.subplots(figsize=(14, 9))
    fig.patch.set_facecolor(BG)
    style_axes(ax)
    for cat, (label, col, mk) in CATEGORY_STYLE.items():
        sub = points.get(cat)
        if not sub:
            continue
        sx, sy = [p[0] for p in sub], [max(-100.0, p[1]) for p in sub]
        ax.scatter(sx, sy, c=col, marker=mk, alpha=0.45, s=34, edgecolors="none", zorder=3)
        mx, my = float(np.median(sx)), float(np.median(sy))
        ax.scatter([mx], [my], c=col, marker=mk, s=190, edgecolors=INK, linewidths=1.4, zorder=6,
                   label=f"{label} (n={len(sub)}): median {ratio_label(mx)}, {my:+.0f}%")
    pairs = [p for sub in points.values() for p in sub]
    clean_axis(ax, "x", [p[0] for p in pairs] + [1.0], scale="log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: ratio_label(v)))
    clean_axis(ax, "y", [-100.0, 100.0], unit="%")
    ax.axvline(1.0, color=INK, lw=1.2, ls="--", zorder=2)
    ax.axhline(0.0, color=INK, lw=1.2, ls="--", zorder=2)
    ax.annotate("Faster & closer", xy=(0.03, 0.96), xytext=(0.10, 0.87), xycoords="axes fraction",
                textcoords="axes fraction", ha="left", va="top", fontsize=ANNOT_SIZE, fontweight="bold", color="#000000",
                arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.6, mutation_scale=13))
    ax.set_xlabel(f"Duration ratio: {ours} time / {baseline} time (log, below 1 = {ours} faster)")
    ax.set_ylabel(f"Share of {baseline} error removed (clipped at -100%)")
    faster = 100.0 * sum(p[0] < 1.0 for p in pairs) / len(pairs)
    better = 100.0 * sum(p[1] >= 0.0 for p in pairs) / len(pairs)
    top = add_title(fig, f"{ours} vs {baseline}: paired per-trial advantage",
                    f"{len(pairs)} {what}: {faster:.0f}% faster, {better:.0f}% as accurate or better. {tail}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=ANNOT_SIZE - 1)
    fig.tight_layout(rect=(0, 0, 1, top))
    save(fig, stem)


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(ASSETS / f"{stem}.png", dpi=200, facecolor=BG)
    fig.savefig(ASSETS / f"{stem}.svg", facecolor=BG)
    plt.close(fig)
