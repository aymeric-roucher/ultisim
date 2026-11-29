"""Size of the tracked source, the number this repo keeps down.

    env -u PYTHONPATH .venv/bin/python tools/size_report.py [--chart]

Prints the characters of tracked source (.rs, .py, .wgsl, .toml, .md) in the working tree per top-level area and
exits 1 when the total is over the budget in tools/size_budget.json; it writes nothing. With --chart it also redraws
assets/size_over_time.png (the same total at every commit on origin/main, from `git ls-tree -r -l`, which counts
bytes: equal to characters except for the few non-ASCII ones). Lower the budget in every commit that removes source.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import chart_theme as th  # noqa: E402

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

LANGUAGES = {".rs": "Rust and shaders", ".wgsl": "Rust and shaders", ".py": "Python", ".toml": "docs and config",
             ".md": "docs and config"}
BUDGET = ROOT / "tools" / "size_budget.json"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def working_tree() -> dict[str, int]:
    """Characters per tracked source file that exists in the working tree."""
    paths = [p for p in git("ls-files").splitlines() if Path(p).suffix in LANGUAGES and (ROOT / p).is_file()]
    return {p: len((ROOT / p).read_text()) for p in paths}


def history() -> list[tuple[datetime, dict[str, int]]]:
    """(commit time, bytes per language) for every first-parent commit on main, oldest first."""
    out = []
    for line in git("log", "--first-parent", "--reverse", "--format=%H %ct", "origin/main").splitlines():
        commit, stamp = line.split()
        sizes = dict.fromkeys(LANGUAGES.values(), 0)
        for entry in git("ls-tree", "-r", "-l", commit).splitlines():
            meta, path = entry.split("\t")
            if Path(path).suffix in LANGUAGES:
                sizes[LANGUAGES[Path(path).suffix]] += int(meta.split()[3])
        out.append((datetime.fromtimestamp(int(stamp)), sizes))
    return out


def chart(points: list[tuple[datetime, dict[str, int]]], budget: int) -> None:
    times = [t for t, _ in points]
    series = {"Total": ([sum(s.values()) / 1e3 for _, s in points], th.INK),
              "Rust and shaders": ([s["Rust and shaders"] / 1e3 for _, s in points], th.ULTISIM),
              "Python": ([s["Python"] / 1e3 for _, s in points], th.MUJOCO)}
    fig, ax = plt.subplots(figsize=(12, 7))
    th.style_axes(ax)
    label_y = 0.0  # end labels go bottom up, each at least 6 % of the top value above the one before
    for name, (values, colour) in sorted(series.items(), key=lambda kv: kv[1][0][-1]):
        ax.plot(times, values, color=colour, linewidth=2.4, marker="o", markersize=4)
        label_y = max(values[-1], label_y + 0.06 * series["Total"][0][-1])
        ax.annotate(f" {name}: {values[-1]:,.0f}k", (times[-1], label_y), color=colour, fontsize=th.ANNOT_SIZE, va="center")
    ax.axhline(budget / 1e3, color=th.MUTED, linewidth=1.2, linestyle="--")
    ax.annotate(f"budget: {budget / 1e3:,.0f}k", (times[0], budget / 1e3), color=th.MUTED, fontsize=th.ANNOT_SIZE,
                va="bottom")
    th.clean_axis(ax, "y", [0.0, budget / 1e3, *series["Total"][0]], unit="k")
    ax.set_ylabel("Characters of tracked source")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.set_xlim(times[0], times[-1] + (times[-1] - times[0]) * 0.22)
    total = series["Total"][0]
    top = th.add_title(fig, f"Tracked source on main: {total[-1]:,.0f}k characters, from {total[0]:,.0f}k at the first commit",
                       "Every commit on main; .rs, .py, .wgsl, .toml and .md files. The dashed line is the budget "
                       "that tools/size_report.py enforces.")
    fig.subplots_adjust(left=0.09, right=0.97, top=top - 0.02, bottom=0.11)
    fig.savefig(th.ASSETS / "size_over_time.png", dpi=200, facecolor=th.BG)
    plt.close(fig)


def main() -> None:
    sizes = working_tree()
    areas: dict[str, int] = {}
    for path, n in sizes.items():
        area = path.split("/")[0] if "/" in path else "(root)"
        areas[area] = areas.get(area, 0) + n
    total = sum(sizes.values())
    budget = json.loads(BUDGET.read_text())["max_total_characters"]
    for area, n in sorted(areas.items(), key=lambda kv: -kv[1]):
        print(f"{area:12s} {n:>10,}")
    for language in dict.fromkeys(LANGUAGES.values()):
        print(f"{language:16s} {sum(n for p, n in sizes.items() if LANGUAGES[Path(p).suffix] == language):>10,}")
    print(f"{'total':12s} {total:>10,}   budget {budget:,}")
    if "--chart" in sys.argv[1:]:
        chart(history(), budget)
    if total > budget:
        sys.exit(f"over budget by {total - budget:,} characters: simplify, do not raise the budget")


if __name__ == "__main__":
    main()
