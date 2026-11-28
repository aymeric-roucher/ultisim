"""Shared UltiBench chart theme: palette, legible axes, clean axis limits and saving.

Every chart script imports this module so all charts look like one system.
"""
from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Literal

import matplotlib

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
WIN_WASH = "#F3F8F4"
LOSS_WASH = "#FBEFEC"

CATEGORY_STYLE: dict[str, tuple[str, str, str]] = {
    # key: (label, colour, marker)
    # Okabe-Ito based, avoiding the Ultisim terracotta and MuJoCo navy used for simulators
    "mit_push": ("Real MIT push", "#2B2B2B", "o"),
    "copper_rings": ("Real Franka ring insert", "#B39200", "s"),
    "ur12e_gripper": ("Real UR12e gripper", "#7A4FA0", "^"),
    "leaning_bolt": ("Leaning bolt 60 s creep", "#009E73", "D"),
    "parallel_pinch": ("2F-140 FEM pad pinch", "#B5478F", "P"),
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
        ax.spines[side].set_position(("outward", 8))  # markers on the axis limits stay clear of the spine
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


def nice_log_limits(vmin: float, vmax: float) -> tuple[float, float]:
    """Largest 1-2-5 x 10^k value <= vmin and smallest one >= vmax."""
    if not 0 < vmin < vmax:
        raise ValueError(f"need 0 < vmin < vmax, got {vmin}, {vmax}")
    k_lo = math.floor(math.log10(vmin))
    lo = max(m * 10.0 ** k_lo for m in (1, 2, 5) if m * 10.0 ** k_lo <= vmin * (1 + 1e-9))
    k_hi = math.floor(math.log10(vmax))
    hi = min(m * 10.0 ** k for k in (k_hi, k_hi + 1) for m in (1, 2, 5) if m * 10.0 ** k >= vmax * (1 - 1e-9))
    return lo, hi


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
        (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
        lo, hi = nice_log_limits(vmin, vmax)
        if vmax / vmin >= 10:
            lo, hi = 10.0 ** math.floor(math.log10(vmin) + 1e-9), 10.0 ** math.ceil(math.log10(vmax) - 1e-9)
            k0, k1 = math.ceil(math.log10(lo) - 1e-9), math.floor(math.log10(hi) + 1e-9)
            stride = max(1, math.ceil((k1 - k0) / max_intervals))
            ticks = [10.0 ** k for k in range(k0, k1 + 1, stride)]
        else:
            ticks = [m * 10.0 ** k for k in range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
                     for m in (1, 2, 5) if lo * (1 - 1e-9) <= m * 10.0 ** k <= hi * (1 + 1e-9)]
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


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(ASSETS / f"{stem}.png", dpi=200, facecolor=BG)
    fig.savefig(ASSETS / f"{stem}.svg", facecolor=BG)
    plt.close(fig)
