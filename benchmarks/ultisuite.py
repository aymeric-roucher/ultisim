"""ultisuite: ultisim vs MuJoCo (default and tuned) against REAL ground truth, one command.

    env -u PYTHONPATH .venv/bin/python benchmarks/ultisuite.py [--cases a,b] [--ultisim-options '{"k": v}']

Writes benchmarks/results_ultisuite.json and benchmarks/results_ultisuite.md.

Registering a case (other tracks): write a module exposing `CASES: list[Case]` and add its module name to
CASE_MODULES below. Each case owns one entry in benchmarks/ultisuite_splits.json with fixed "train", "test" and
"holdout" id lists. Rules every runner follows:
  - tune / fit only on split["train"]; report metrics on split["test"] and split["holdout"];
  - return a flat dict of metrics per split, e.g. {"test": {"pos_rmse_mm": 1.2, ...}, "holdout": {...},
    "fitted": {...}, "wall_s": 3.1}; the case's `metric` key must appear in "test" and "holdout";
  - ultisim runners receive the `ultisim_options` dict (solver / throughput ablations) and must apply every key
    or raise; MuJoCo runners never see it.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
SPLITS_PATH = BENCH / "ultisuite_splits.json"
RESULTS_JSON = BENCH / "results_ultisuite.json"
RESULTS_MD = BENCH / "results_ultisuite.md"
SEED = 0

Split = dict[str, list]  # {"train": [...ids], "test": [...], "holdout": [...]}
Metrics = dict[str, object]


@dataclass
class Case:
    name: str
    source: str  # real data source (dataset name + URL)
    metric: str  # headline metric key, lower is better
    unit: str
    run_ultisim: Callable[[Split, dict], Metrics]
    run_mujoco_default: Callable[[Split], Metrics]
    run_mujoco_tuned: Callable[[Split], Metrics]
    kind: str = "real"  # "real" (headline table) or "unit" (unit test, not ranked against reality)
    notes: str = ""


CASE_MODULES: list[str] = ["ultisuite_cases"]


def load_cases() -> list[Case]:
    cases: list[Case] = []
    for mod in CASE_MODULES:
        cases.extend(importlib.import_module(mod).CASES)
    names = [c.name for c in cases]
    assert len(names) == len(set(names)), f"duplicate case names: {names}"
    return cases


def load_splits() -> dict[str, Split]:
    return json.loads(SPLITS_PATH.read_text())


def run_case(case: Case, split: Split, ultisim_options: dict) -> dict:
    out: dict[str, object] = {"source": case.source, "metric": case.metric, "unit": case.unit, "kind": case.kind,
                              "notes": case.notes, "n": {k: len(v) for k, v in split.items()}}
    for label, fn in (
        ("mujoco_default", lambda: case.run_mujoco_default(split)),
        ("mujoco_tuned", lambda: case.run_mujoco_tuned(split)),
        ("ultisim", lambda: case.run_ultisim(split, ultisim_options)),
    ):
        t0 = time.perf_counter()
        res = fn()
        res.setdefault("wall_s", time.perf_counter() - t0)
        for part in ("test", "holdout"):
            assert case.metric in res[part], f"{case.name}/{label}: '{case.metric}' missing in {part}"
        out[label] = res
    return out


def fmt(v: object) -> str:
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
    return str(v)


def markdown(results: dict[str, dict]) -> str:
    rows = ["| Case (real ground truth) | Metric | MuJoCo default | MuJoCo tuned | ultisim | Best on test |",
            "|---|---|---:|---:|---:|---|"]
    for kind in ("real", "unit"):
        for name, r in results.items():
            if r["kind"] != kind:
                continue
            m = r["metric"]
            vals = {k: r[k]["test"][m] for k in ("mujoco_default", "mujoco_tuned", "ultisim")}
            cells = [f"{fmt(vals[k])} (hold {fmt(r[k]['holdout'][m])})" for k in vals]
            best = min(vals, key=lambda k: vals[k])
            label = name if kind == "real" else f"{name} (unit test, not reality)"
            rows.append(f"| {label} | {m} [{r['unit']}] | {' | '.join(cells)} | {best} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    ap.add_argument("--ultisim-options", default="{}", help="JSON dict forwarded to every ultisim runner")
    ap.add_argument("--out", default=str(RESULTS_JSON))
    args = ap.parse_args()
    ultisim_options = json.loads(args.ultisim_options)
    wanted = [c for c in args.cases.split(",") if c]

    cases = load_cases()
    if wanted:
        unknown = set(wanted) - {c.name for c in cases}
        assert not unknown, f"unknown cases: {unknown}"
        cases = [c for c in cases if c.name in wanted]
    splits = load_splits()

    results: dict[str, dict] = {}
    for case in cases:
        print(f"[ultisuite] {case.name} ...", flush=True)
        results[case.name] = run_case(case, splits[case.name], ultisim_options)
    report = {"seed": SEED, "ultisim_options": ultisim_options, "cases": results}
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".md").write_text(markdown(results))
    print(markdown(results))
    print(f"Saved {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(BENCH))
    main()
