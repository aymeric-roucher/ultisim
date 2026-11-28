"""UltiBench: ultisim vs MuJoCo (default and tuned) against REAL ground truth, one command.

    env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py [--cases a,b] [--ultisim-options '{"k": v}']

Writes benchmarks/ultibench_results.json and benchmarks/ultibench_results.md.

Registering a case (other tracks): write a module exposing `CASES: list[Case]` (and optionally
`SPLIT_MAKERS: dict[name, () -> Split]`) and add its module name to CASE_MODULES below. Run `--make-splits` once
to freeze the new split into the splits file, then commit that file. Each case owns one entry in benchmarks/ultibench_splits.json with fixed "train", "test" and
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
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
BENCH = Path(__file__).resolve().parent
SPLITS_PATH = BENCH / "ultibench_splits.json"
RESULTS_JSON = BENCH / "ultibench_results.json"
RESULTS_MD = BENCH / "ultibench_results.md"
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
    score_key: str = ""  # train objective key (default: metric); used for speed at matched accuracy
    speed_key: str = ""  # throughput key reported by every runner on the same scene (higher is faster)
    extra: tuple[str, ...] = ()  # secondary test metrics shown in the table
    kind: str = "real"  # "real" (measured truth), "analytic" (exact physics answer) or "unit" (unit test)
    notes: str = ""
    # ultisim on the monolithic World solver (src/world.rs), where the case has a World scene.
    run_ultisim_world: Callable[[Split, dict], Metrics] | None = None


CASE_MODULES: list[str] = ["ultibench_cases"]


def load_cases() -> list[Case]:
    cases: list[Case] = []
    for mod in CASE_MODULES:
        cases.extend(importlib.import_module(mod).CASES)
    names = [c.name for c in cases]
    assert len(names) == len(set(names)), f"duplicate case names: {names}"
    return cases


def load_splits() -> dict[str, Split]:
    return json.loads(SPLITS_PATH.read_text())


def make_missing_splits() -> None:
    """Fill ultibench_splits.json for cases that have none, from each module's SPLIT_MAKERS. Existing splits are
    never rewritten: they are fixed once made."""
    splits = load_splits()
    for mod in CASE_MODULES:
        for name, maker in getattr(importlib.import_module(mod), "SPLIT_MAKERS", {}).items():
            if name not in splits:
                print(f"[ultibench] making split for {name}", flush=True)
                splits[name] = maker()
    SPLITS_PATH.write_text(json.dumps(splits, indent=1) + "\n")


def parts(split: Split) -> list[str]:
    """Evaluated parts: train and test always, holdout when the case has one."""
    return [p for p in ("train", "test", "holdout") if split.get(p)]


def run_case(case: Case, split: Split, ultisim_options: dict, world_options: dict) -> dict:
    out: dict[str, object] = {"source": case.source, "metric": case.metric, "unit": case.unit, "kind": case.kind,
                              "extra": list(case.extra),
                              "notes": case.notes, "n": {k: len(v) for k, v in split.items()}}
    for label, fn in (
        ("mujoco_default", lambda: case.run_mujoco_default(split)),
        ("mujoco_tuned", lambda: case.run_mujoco_tuned(split)),
        ("ultisim", lambda: case.run_ultisim(split, ultisim_options)),
        *([("ultisim_world", lambda: case.run_ultisim_world(split, world_options))] if case.run_ultisim_world else []),
    ):
        t0 = time.perf_counter()
        res = fn()
        res.setdefault("wall_s", time.perf_counter() - t0)
        for part in parts(split):
            assert case.metric in res[part], f"{case.name}/{label}: '{case.metric}' missing in {part}"
        out[label] = res
    if case.speed_key:
        out["speed_at_matched_accuracy"] = matched_speed(case, out)
    return out


def matched_speed(case: Case, out: dict) -> dict:
    """ultisim's speed on its train run vs the fastest MuJoCo setting the tuner tried whose train score is at
    least as good as ultisim's (same scene, same split). None = no MuJoCo setting reached ultisim's accuracy."""
    key = case.score_key or case.metric
    target = out["ultisim"]["train"][key]
    tried = out["mujoco_tuned"]["fitted"]["tried"]
    ok = [t for t in tried if t["train_score"] <= target]
    best = max(ok, key=lambda t: t[case.speed_key]) if ok else None
    return {"score_key": key, "speed_key": case.speed_key, "ultisim_train_score": target,
            "ultisim_speed": out["ultisim"]["train"][case.speed_key],
            "mujoco_fastest_matching": best, "n_mujoco_settings_tried": len(tried)}


def run_named_case(name: str, split: Split, ultisim_options: dict, world_options: dict) -> dict:
    case = next(c for c in load_cases() if c.name == name)
    print(f"[ultibench] {name} ...", flush=True)
    t0 = time.perf_counter()
    out = run_case(case, split, ultisim_options, world_options)
    print(f"[ultibench] {name} done in {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def fmt(v: object) -> str:
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
    return str(v)


def markdown(results: dict[str, dict]) -> str:
    rows = ["Test split value, holdout in parentheses; secondary test metrics below each value. Lower is better.", "",
            "| Case | Metric | MuJoCo default | MuJoCo tuned | ultisim (legacy) | ultisim (World) | Best on test |",
            "|---|---|---:|---:|---:|---:|---|"]
    for kind in ("real", "analytic", "unit"):
        for name, r in results.items():
            if r["kind"] != kind:
                continue
            m = r["metric"]
            vals = {k: r[k]["test"][m] for k in ("mujoco_default", "mujoco_tuned", "ultisim", "ultisim_world") if k in r}
            cells = []
            for k in ("mujoco_default", "mujoco_tuned", "ultisim", "ultisim_world"):
                if k not in r:
                    cells.append("no World scene")
                    continue
                c = fmt(vals[k]) + (f" ({fmt(r[k]['holdout'][m])})" if "holdout" in r[k] else "")
                c += "".join(f"<br>{e} {fmt(r[k]['test'][e])}" for e in r["extra"])
                cells.append(c)
            best = min(vals, key=lambda k: vals[k])
            label = {"real": name, "analytic": f"{name} (analytic truth, not measured)",
                     "unit": f"{name} (unit test, not reality)"}[kind]
            rows.append(f"| {label} | {m} [{r['unit']}] | {' | '.join(cells)} | {best} |")
    rows += ["", "Speed on the same scene at matched train accuracy (fastest MuJoCo setting tried by the tuner "
             "whose train score is at least as good as ultisim's):", "",
             "| Case | Speed unit | ultisim | MuJoCo at ultisim's accuracy |", "|---|---|---:|---:|"]
    for name, r in results.items():
        sm = r.get("speed_at_matched_accuracy")
        if sm:
            mj = sm["mujoco_fastest_matching"]
            mj_txt = fmt(mj[sm["speed_key"]]) if mj else f"none of {sm['n_mujoco_settings_tried']} settings reached it"
            rows.append(f"| {name} | {sm['speed_key']} | {fmt(sm['ultisim_speed'])} | {mj_txt} |")
    return "\n".join(rows) + "\n"


def hardware(machine: str, jobs: int) -> dict:
    """Where the numbers come from: machine label, CPU model, cores, GPU (unused by the simulators here), load."""
    import platform
    import shutil
    if platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        label = machine or f"{cpu} laptop"
    else:
        cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                    if ln.startswith("model name")), platform.processor())
        label = machine or f"Linux {cpu}"
    gpu = (subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
           if shutil.which("nvidia-smi") else "none")
    return {"machine": label, "cpu": cpu, "cpu_count": os.cpu_count(), "gpu_present": gpu,
            "simulators_run_on": "CPU", "case_processes": jobs,
            "world_processes_per_case": int(os.environ.get("ULTIBENCH_WORLD_JOBS", "8")),
            "load_average_start": list(os.getloadavg())}


def hardware_line(hw: dict) -> str:
    return (f"Hardware: {hw['machine']} ({hw['cpu']}, {hw['cpu_count']} cores, GPU present: {hw['gpu_present']}; "
            f"simulators on {hw['simulators_run_on']}, {hw['case_processes']} case processes, up to "
            f"{hw['world_processes_per_case']} World processes per case); load average at start "
            f"{', '.join(f'{x:.1f}' for x in hw['load_average_start'])}, at end "
            f"{', '.join(f'{x:.1f}' for x in hw['load_average_end'])}. Speeds compare only within one machine.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    ap.add_argument("--ultisim-options", default="{}", help="JSON dict forwarded to every ultisim runner")
    ap.add_argument("--world-options", default="{}", help="JSON dict of World solver options (key=value) for ultisim_world")
    ap.add_argument("--machine", default="", help="hardware label for the results, e.g. 'Modal A10G' (default: detected)")
    ap.add_argument("--out", default=str(RESULTS_JSON))
    ap.add_argument("--jobs", type=int, default=6, help="cases run in parallel processes")
    ap.add_argument("--make-splits", action="store_true", help="create missing fixed splits, then exit")
    args = ap.parse_args()
    if args.make_splits:
        make_missing_splits()
        return
    ultisim_options = json.loads(args.ultisim_options)
    world_options = json.loads(args.world_options)
    hw_start = hardware(args.machine, args.jobs)
    wanted = [c for c in args.cases.split(",") if c]

    cases = load_cases()
    if wanted:
        unknown = set(wanted) - {c.name for c in cases}
        assert not unknown, f"unknown cases: {unknown}"
        cases = [c for c in cases if c.name in wanted]
    splits = load_splits()

    # Cases are independent: run them in parallel processes (each one is single-threaded).
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {c.name: pool.submit(run_named_case, c.name, splits[c.name], ultisim_options, world_options) for c in cases}
        results = {name: f.result() for name, f in futures.items()}
    hw = {**hw_start, "load_average_end": list(os.getloadavg())}
    report = {"seed": SEED, "hardware": hw, "ultisim_options": ultisim_options, "world_options": world_options,
              "cases": results}
    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2) + "\n")
    out.with_suffix(".md").write_text(hardware_line(hw) + "\n\n" + markdown(results))
    print(markdown(results))
    print(f"Saved {out} and {out.with_suffix('.md')}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(BENCH))
    main()
