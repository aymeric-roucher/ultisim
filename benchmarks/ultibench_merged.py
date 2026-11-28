"""UltiBench: ultisim variants vs MuJoCo (default and tuned) vs Isaac Sim against REAL ground truth.

One command, locally (Isaac needs Linux + NVIDIA, so it runs on Modal: benchmarks/modal_ultibench_merged.py):

    env -u PYTHONPATH .venv/bin/python benchmarks/ultibench_merged.py --make-pack          # once, from data/
    env -u PYTHONPATH .venv/bin/python benchmarks/ultibench_merged.py --ultisim vanilla [--subset 4] [--cases a,b]

Writes benchmarks/ultibench_merged_results.json and .md (or --out). Every results file carries a hardware block.

Phases:
  1. accuracy (parallel, --jobs processes, one thread each): every (case, simulator) fits on the train split only,
     then is scored on train / test / holdout. Speeds measured here are contended and are not reported.
  2. latency (exclusive: one job at a time, pinned to the same single core for every simulator): the frozen fit
     is re-run on the test split; per-trial wall time (median, p90) and single-process throughput.
  3. speed at matched train accuracy (exclusive, same core): ultisim's train run vs the fastest MuJoCo tuner settings
     whose train score is at least as good, re-measured (the three fastest candidates by contended speed).
  4. batched throughput (exclusive, the same BATCH_PROCS cores for every simulator): 1024 MIT Push trials over
     BATCH_PROCS pinned processes, control steps per second. GPU batches (mujoco-warp, PhysX) run on Modal.
  5. startup on its own line: ultisim process start, `import mujoco`, Isaac Kit boot (Modal).

ultisim variants (the plug-in interface). `--ultisim LABEL[=JSON]`, repeatable; LABEL names the version in every
result ("vanilla", "our branch", ...; never a bare "ultisim"), JSON is the options dict given to every ultisim runner:
  {"solver": "legacy"}   default: the legacy per-scene solvers, `ultisim_bench <mode> key=value...`
  {"solver": "world"}    the coupled World solver, `ultisim_bench world <scene> key=value...` (World SolverOptions
                         from_kv pairs); cases with a World scene: mit_push, copper_rings, peg_hex_real,
                         leaning_bolt. If the binary lacks the scene, the run fails with a clear error; cases
                         without a World scene (ur12e_gripper, silicone_biaxial) raise if asked for one.
  any other key=value    passed to the binary verbatim: legacy modes take e.g. profile=fast|balanced|accurate|ultra,
                         and d_hat / kappa / newton_iters / eps_v for leaning_body and peg_rollout; the binary
                         panics on a key a mode does not apply, so an ablation never runs with an option ignored.
  e.g. --ultisim vanilla --ultisim 'world={"solver": "world", "base": "fast"}' --ultisim 'fast={"profile": "fast"}'
--bin LABEL=PATH runs that label with another ultisim_bench build (default: target/release/ultisim_bench).
MuJoCo and Isaac runners never see these options.

Registering a case: add a Case to benchmarks/ultibench_cases.py (rules in its docstring), add its fixed split to
benchmarks/ultibench_splits.json ({"train", "test", "holdout"} id lists), then rerun --make-pack.
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import ultibench_cases as uc  # noqa: E402

ROOT = BENCH.parent
SPLITS_PATH = BENCH / "ultibench_splits.json"
PACK_PATH = BENCH / "ultibench_pack.json.gz"
RESULTS_JSON = BENCH / "ultibench_merged_results.json"
PARTS = ("train", "test", "holdout")
BATCH_PROCS = 8
BATCH_ENVS = 1024
MATCHED_CANDIDATES = 3
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS")
MJ_SIMS = ("mujoco_default", "mujoco_tuned")


# ----------------------------------------------------------------------------------------------------------
# Pack: identical inputs for every simulator
# ----------------------------------------------------------------------------------------------------------
def to_json(obj: object) -> object:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    return obj


def to_arrays(obj: object) -> object:
    """Numeric lists (any depth) back to float64 arrays; strings and dicts stay as they are."""
    if isinstance(obj, dict):
        return {k: to_arrays(v) for k, v in obj.items()}
    if isinstance(obj, list):
        flat = obj
        while flat and isinstance(flat[0], list):
            flat = flat[0]
        if flat and isinstance(flat[0], (int, float)) and not isinstance(flat[0], bool):
            return np.asarray(obj, dtype=np.float64)
        return [to_arrays(v) for v in obj]
    return obj


def make_pack(path: Path) -> None:
    splits = json.loads(SPLITS_PATH.read_text())
    pack = {}
    for case in uc.CASES:
        print(f"[pack] {case.name}", flush=True)
        pack[case.name] = to_json(case.pack(splits[case.name]))
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(pack, f)
    print(f"[pack] wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def load_pack(path: Path, subset: int | None) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        raw = json.load(f)
    pack = {}
    for name, c in raw.items():
        items = {p: [to_arrays(it) for it in c["items"].get(p, [])][:subset] for p in PARTS}
        # the bolt's lean angle is a float item field, the gripper lag a grid value: both survive to_arrays
        pack[name] = {"items": items, "meta": to_arrays(c["meta"])}
    return pack


# ----------------------------------------------------------------------------------------------------------
# Hardware and CPU reservation
# ----------------------------------------------------------------------------------------------------------
def hardware() -> dict:
    import mujoco

    cpu = platform.processor()
    cpuinfo: dict[str, str] = {}
    if Path("/proc/cpuinfo").exists():
        first = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        cpuinfo = {k.strip(): v.strip() for k, _, v in (ln.partition(":") for ln in first.splitlines())
                   if k.strip() in ("vendor_id", "cpu family", "model", "model name", "stepping", "cpu MHz")}
        cpu = cpuinfo["model name"]
    elif platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    gpu = None
    if subprocess.run(["which", "nvidia-smi"], capture_output=True).returncode == 0:
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                       "--format=csv,noheader"], text=True).strip()
    pinning = hasattr(os, "sched_setaffinity")
    return {"os": f"{platform.system()} {platform.release()}", "arch": platform.machine(), "cpu": cpu,
            "logical_cpus": os.cpu_count(), "usable_cpus": len(os.sched_getaffinity(0)) if pinning else os.cpu_count(),
            "cpuinfo": cpuinfo, "gpu": gpu, "compute": "A10G" if gpu and "A10" in gpu else (gpu or "CPU-only"),
            "python": platform.python_version(), "mujoco": mujoco.__version__,
            "cpu_pinning": pinning, "latency_cores": sorted(latency_cores()), "batch_procs": BATCH_PROCS,
            "load_avg_start": os.getloadavg()}


def latency_cores() -> set[int]:
    """The single core every simulator's latency runs on: the first core this process may use."""
    return {min(os.sched_getaffinity(0))} if hasattr(os, "sched_getaffinity") else {0}


def single_thread_env() -> None:
    for k in THREAD_ENV:
        os.environ[k] = "1"


def pin(cores: set[int]) -> None:
    """Process initializer: one BLAS / OpenMP thread, and the given cores where the OS allows pinning (Linux).
    Child processes (the ultisim binary) inherit the affinity."""
    single_thread_env()
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, cores)


def exclusive(cores: set[int], fn, *args):  # noqa: ANN001, ANN201
    """Run fn(*args) alone in a fresh process pinned to `cores`."""
    with ProcessPoolExecutor(max_workers=1, initializer=pin, initargs=(cores,)) as pool:
        return pool.submit(fn, *args).result()


# ----------------------------------------------------------------------------------------------------------
# Units
# ----------------------------------------------------------------------------------------------------------
def case_by_name(name: str) -> uc.Case:
    return next(c for c in uc.CASES if c.name == name)


def set_bin(path: str) -> None:
    uc.BIN = Path(path)


def fit_unit(case_name: str, sim: str, options: dict, data: dict) -> dict:
    case = case_by_name(case_name)
    train = data["items"]["train"]
    if sim in MJ_SIMS:
        return case.fit_mujoco(train, data["meta"], sim == "mujoco_tuned")
    return case.fit_ultisim(train, data["meta"], options)


def eval_unit(case_name: str, sim: str, options: dict, data: dict, fitted: dict, part: str) -> dict:
    case = case_by_name(case_name)
    items = data["items"][part]
    if sim in MJ_SIMS:
        return case.eval_mujoco(items, data["meta"], fitted)
    return case.eval_ultisim(items, data["meta"], options, fitted)


def accuracy_unit(case_name: str, sim: str, options: dict, binary: str, data: dict) -> dict:
    set_bin(binary)
    t0 = time.perf_counter()
    print(f"[ultibench] {case_name} / {sim} ...", flush=True)
    fitted = fit_unit(case_name, sim, options, data)
    out: dict = {"fitted": fitted, "fit_wall_s": time.perf_counter() - t0}
    for part in PARTS:
        if data["items"][part]:
            m = eval_unit(case_name, sim, options, data, fitted, part)
            m.pop("trial_ms")
            err = m.pop("trial_err")
            if part == "test":
                out["test_trial_err"] = err  # per trial, in pack order (the same order for every simulator)
            out[part] = m
    print(f"[ultibench] {case_name} / {sim} done in {time.perf_counter() - t0:.0f} s", flush=True)
    return out


def latency_unit(case_name: str, sim: str, options: dict, binary: str, data: dict, fitted: dict, part: str) -> dict:
    set_bin(binary)
    case = case_by_name(case_name)
    m = eval_unit(case_name, sim, options, data, fitted, part)
    ms = np.asarray(m["trial_ms"])
    return {"part": part, "n_trials": len(ms), "median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)),
            case.speed_key: m[case.speed_key], "score": m["score"], "trial_ms": m["trial_ms"]}


def batch_push_unit(sim: str, options: dict, binary: str, data: dict, fitted: dict, cores: list[int]) -> dict:
    """BATCH_ENVS MIT Push test trials (cycled) over len(cores) processes, each pinned to one core."""
    test = data["items"]["test"]
    trials = [test[i % len(test)] for i in range(BATCH_ENVS)]
    chunks = [trials[i::len(cores)] for i in range(len(cores))]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=len(cores)) as pool:
        futs = [pool.submit(_batch_chunk, sim, options, binary, data["meta"], fitted, ch, c) for ch, c in zip(chunks, cores)]
        [f.result() for f in futs]
    wall = time.perf_counter() - t0
    steps = sum(len(t["tip_xy"]) - 1 for t in trials)
    return {"scene": "mit_push test trials", "n_envs": BATCH_ENVS, "procs": len(cores), "wall_s": wall,
            "env_ctrl_steps_per_s": steps / wall}


def _batch_chunk(sim: str, options: dict, binary: str, meta: dict, fitted: dict, trials: list, core: int) -> None:
    pin({core})
    set_bin(binary)
    if sim in MJ_SIMS:
        uc.push_eval_mujoco(trials, meta, fitted)
    else:
        uc.push_eval_ultisim(trials, meta, options, fitted)


def startup_times(bins: dict[str, str]) -> dict:
    out: dict = {}
    for label, b in bins.items():
        runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            subprocess.run([b, "mit_push"], input="", capture_output=True, check=True)
            runs.append((time.perf_counter() - t0) * 1e3)
        out[f"ultisim:{label}_process_ms"] = min(runs)
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        subprocess.run([sys.executable, "-c", "import mujoco"], check=True)
        runs.append((time.perf_counter() - t0) * 1e3)
    out["mujoco_python_import_ms"] = min(runs)
    return out


# ----------------------------------------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------------------------------------
def fmt(v: object) -> str:
    if isinstance(v, float):
        if not math.isfinite(v):
            return str(v)
        return f"{v:.3g}" if abs(v) < 1e4 else f"{v:,.0f}"
    return str(v)


def markdown(report: dict) -> str:
    hw = report["hardware"]
    rows = [f"Hardware: {hw.get('compute', '')} run, {hw['cpu']} {hw.get('cpuinfo', '')} ({hw['usable_cpus']} usable of "
            f"{hw['logical_cpus']} logical CPUs), GPU {hw['gpu']}, {hw['os']}, MuJoCo {hw['mujoco']}, "
            f"CPU pinning {hw['cpu_pinning']}.", ""]
    if "gpu_container" in report.get("modal", {}):
        g = report["modal"]["gpu_container"]["hardware"]
        rows += [f"Isaac and GPU batches: {g['compute']} container, {g['cpu']} {g.get('cpuinfo', '')}, GPU {g['gpu']}, "
                 "same CPU reservation, separate host.", ""]
    rows += [
            "Startup: " + ", ".join(f"{k} {fmt(v)}" for k, v in report["startup"].items()), "",
            "Test split value (holdout in parentheses); lower is better. Latency: median per-trial wall time on the "
            "test split, exclusive, one pinned core.", ""]
    for kind in ("real", "analytic"):
        for name, r in report["cases"].items():
            if r["kind"] != kind:
                continue
            m = r["metric"]
            label = name if kind == "real" else f"{name} (ANALYTIC truth, not measured)"
            rows += [f"### {label}: {m} [{r['unit']}]", "", r["source"], "",
                     "| Simulator | " + m + " | " + " | ".join(r["extra"]) + f" | latency ms | {r['speed_key']} |",
                     "|---|" + "---:|" * (len(r["extra"]) + 3)]
            for sim, s in r["sims"].items():
                if "skipped" in s:
                    rows.append(f"| {sim} | {s['skipped']} |")
                    continue
                v = fmt(s["test"][m]) + (f" ({fmt(s['holdout'][m])})" if "holdout" in s else "")
                lat = s.get("latency", {})
                rows.append(f"| {sim} | {v} | " + " | ".join(fmt(s["test"].get(e, float('nan'))) for e in r["extra"])
                            + f" | {fmt(lat.get('median_ms', float('nan')))} | {fmt(lat.get(r['speed_key'], float('nan')))} |")
            rows.append("")
    rows += ["Speed at matched train accuracy (exclusive, same core): fastest MuJoCo tuner setting whose train score "
             "is at least as good as ultisim's, re-measured.", "",
             "| Case | ultisim | speed key | ultisim speed | best MuJoCo speed at that accuracy |", "|---|---|---|---:|---:|"]
    for name, r in report["cases"].items():
        for label, sm in r.get("matched_speed", {}).items():
            mj = sm["mujoco_fastest_matching"]
            mj_txt = fmt(mj[sm["speed_key"]]) if mj else f"none of {sm['n_mujoco_settings_tried']} reached it"
            rows.append(f"| {name} | {label} | {sm['speed_key']} | {fmt(sm['ultisim_speed'])} | {mj_txt} |")
    if report.get("batched"):
        rows += ["", f"Batched throughput (exclusive): {BATCH_ENVS} envs, control steps per second.", "",
                 "| Simulator | backend | env ctrl steps/s | scene |", "|---|---|---:|---|"]
        for sim, b in report["batched"].items():
            backend = b.get("backend") or f"CPU, {b['procs']} pinned processes"
            rows.append(f"| {sim} | {backend} | "
                        f"{fmt(b.get('env_ctrl_steps_per_s', b.get('env_steps_per_sec', float('nan'))))} | {b['scene']} |")
    return "\n".join(rows) + "\n"


# ----------------------------------------------------------------------------------------------------------
def parse_ultisim(specs: list[str]) -> dict[str, dict]:
    out = {}
    for s in specs:
        label, _, js = s.partition("=")
        assert label and label != "ultisim", f"--ultisim needs a version label, got {s!r}"
        out[label] = json.loads(js) if js else {}
    return out


def run(args: argparse.Namespace) -> dict:
    single_thread_env()
    variants = parse_ultisim(args.ultisim)
    bins = {label: str(uc.BIN) for label in variants}
    for spec in args.bin:
        label, _, path = spec.partition("=")
        assert label in variants, f"--bin {label}: no --ultisim {label}"
        bins[label] = str(Path(path).resolve())
    sims = [f"ultisim:{label}" for label in variants] + [s for s in MJ_SIMS if s in args.mujoco.split(",")]
    pack = load_pack(Path(args.pack), args.subset)
    cases = [c for c in uc.CASES if not args.cases or c.name in args.cases.split(",")]
    assert not args.cases or len(cases) == len(args.cases.split(",")), f"unknown case in {args.cases}"
    report: dict = {"hardware": hardware(), "subset": args.subset, "ultisim_variants": variants, "ultisim_bins": bins,
                    "cases": {}, "batched": {}}

    def opts(sim: str) -> tuple[dict, str]:
        label = sim.split(":", 1)[1] if sim.startswith("ultisim:") else None
        return (variants[label], bins[label]) if label else ({}, str(uc.BIN))

    def runs(case: uc.Case, sim: str) -> bool:
        return case.world or opts(sim)[0].get("solver", "legacy") != "world"

    units = [(c.name, s) for c in cases for s in sims if runs(c, s)]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=single_thread_env) as pool:
        futs = {u: pool.submit(accuracy_unit, u[0], u[1], *opts(u[1]), pack[u[0]]) for u in units}
        results = {u: f.result() for u, f in futs.items()}
    for c in cases:
        for s in sims:
            results.setdefault((c.name, s), {"skipped": "no World scene for this case"})
    for c in cases:
        report["cases"][c.name] = {"source": c.source, "metric": c.metric, "unit": c.unit, "kind": c.kind,
                                   "extra": list(c.extra), "speed_key": c.speed_key, "notes": c.notes,
                                   "n": {p: len(pack[c.name]["items"][p]) for p in PARTS},
                                   "sims": {s: results[(c.name, s)] for s in sims}}
    if not args.no_speed:
        speed_phase(report, cases, sims, pack, opts)
        report["startup"] = startup_times(bins)
    else:
        report["startup"] = {}
    report["hardware"]["load_avg_end"] = os.getloadavg()
    return report


def speed_phase(report: dict, cases: list[uc.Case], sims: list[str], pack: dict, opts) -> None:  # noqa: ANN001
    for c in cases:
        r = report["cases"][c.name]
        for s in sims:
            u = r["sims"][s]
            if "skipped" in u:
                continue
            print(f"[speed] {c.name} / {s} latency", flush=True)
            u["latency"] = exclusive(latency_cores(), latency_unit, c.name, s, *opts(s), pack[c.name], u["fitted"], "test")
        tuned = r["sims"].get("mujoco_tuned")
        if tuned is None or "tried" not in tuned["fitted"]:
            continue
        r["matched_speed"] = {}
        for s in (x for x in sims if x.startswith("ultisim:") and "skipped" not in r["sims"][x]):
            ul = exclusive(latency_cores(), latency_unit, c.name, s, *opts(s), pack[c.name], r["sims"][s]["fitted"], "train")
            target = r["sims"][s]["train"]["score"]
            ok = [t for t in tuned["fitted"]["tried"] if t["train_score"] <= target and t.get(c.speed_key)]
            ok = sorted(ok, key=lambda t: -t[c.speed_key])[:MATCHED_CANDIDATES]
            remeasured = [{**exclusive(latency_cores(), latency_unit, c.name, "mujoco_tuned", {}, str(uc.BIN),
                                       pack[c.name], t["fitted"], "train"), "fitted": t["fitted"]} for t in ok]
            best = max(remeasured, key=lambda t: t[c.speed_key]) if remeasured else None
            r["matched_speed"][s] = {"speed_key": c.speed_key, "ultisim_train_score": target,
                                     "ultisim_speed": ul[c.speed_key], "mujoco_fastest_matching": best,
                                     "n_mujoco_settings_tried": len(tuned["fitted"]["tried"])}
    if "mit_push" in report["cases"]:
        cores = sorted(os.sched_getaffinity(0))[:BATCH_PROCS] if hasattr(os, "sched_getaffinity") else list(range(BATCH_PROCS))
        for s in sims:
            u = report["cases"]["mit_push"]["sims"][s]
            if "skipped" in u:
                continue
            print(f"[speed] batched mit_push / {s}", flush=True)
            report["batched"][s] = batch_push_unit(s, *opts(s), pack["mit_push"], u["fitted"], cores)


def self_test() -> None:
    """Checks of the ultisim plug-in interface against the built binary (run: --self-test)."""
    b = str(uc.BIN)
    commands = [("mit_push", {}, [b, "mit_push"]), ("mit_push", {"profile": "fast"}, [b, "mit_push", "profile=fast"]),
                ("mit_push", {"solver": "legacy", "profile": "ultra"}, [b, "mit_push", "profile=ultra"])]
    for mode, options, want in commands:
        assert uc.ultisim_command(mode, options) == want, (mode, options, uc.ultisim_command(mode, options))
    world_ok = uc.world_scene_supported(b, "push")
    errors = [("gripper_replay", {"solver": "world"}, ValueError, "no World scene"),
              ("biaxial_elastomer", {"solver": "world"}, ValueError, "no World scene"),
              ("mit_push", {"solver": "bogus"}, ValueError, "'legacy' or 'world'")]
    if not world_ok:
        errors.append(("mit_push", {"solver": "world"}, RuntimeError, "has no `world push` scene"))
    for mode in ("insertion_replay", "peg_rollout"):
        if not uc.world_scene_supported(b, uc.WORLD_SCENES[mode]):
            errors.append((mode, {"solver": "world"}, RuntimeError, f"has no `world {uc.WORLD_SCENES[mode]}` scene"))
    for mode, options, exc, text in errors:
        try:
            uc.ultisim_command(mode, options)
        except exc as e:
            assert text in str(e), (mode, options, str(e))
        else:
            raise AssertionError(f"{mode} {options}: expected {exc.__name__}")
    try:
        uc.ultisim_bin("mit_push", "", {"bogus": 1})
    except RuntimeError as e:
        assert "does not apply options" in str(e), str(e)
    else:
        raise AssertionError("the binary accepted an option no mode applies")
    legacy = uc.parse_push_line("1 2 3 -0.001 0.0002 500 7.5", "legacy")
    assert legacy == (1, 2, 3, -0.001, 0.0002, 7.5), legacy
    world = uc.parse_push_line("1 2 3 -0.001 500 7.5 40 300 1.5e-05", "world")
    assert world == (1, 2, 3, -0.001, 1.5e-05, 7.5), world
    assert math.isnan(uc.parse_push_line("1 2 3 -0.001 500 7.5 40 300 NaN", "world")[4])
    if world_ok:  # the World push scene runs end to end on one recorded-like push
        out = uc.ultisim_bin("mit_push", "0 0 0 0.01 0.3 0.2 3 -0.06 0 -0.055 0 -0.05 0\n", {"solver": "world"})
        assert len(out.split()) == 9, out
    # The ring and peg World scenes read the legacy modes' line and print the same columns: a ring 2 mm above
    # the hole on a reference going 1 mm down, and a 12-point prism above a socket under one wrench record.
    ring = "0 0 0.008 0.02 900 900 60 0.0012 0.0024 0.0045 0.25 3 0 0 0.008 0 0 0.0075 0 0 0.007\n"
    prism = [(0.005 * math.cos(a), 0.005 * math.sin(a), z) for a in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5) for z in (-0.01, 0.01)]
    peg = " ".join(f"{x:.9g}" for x in [0, 0, 0.03, 0.02, 0.007, 0, 0.01, 0, 0, 0.045, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0,
                                         0, 0, 0, 0.4, 2e-5, 2e-5, 2e-5, 600, 6, 0.3, 0.1, 1, 0, 0, -2, 0, 0, 0,
                                         len(prism), *(c for pt in prism for c in pt)]) + "\n"
    shared = 0
    for mode, line in (("insertion_replay", ring), ("peg_rollout", peg)):
        if uc.world_scene_supported(b, uc.WORLD_SCENES[mode]):
            legacy, world_out = (uc.ultisim_bin(mode, line, {"solver": s}).split() for s in ("legacy", "world"))
            assert len(legacy) == len(world_out) and len(legacy) > 4, (mode, len(legacy), len(world_out))
            shared += 1
    print(f"self-test ok ({len(commands)} commands, {len(errors) + 1} errors, 2 output formats; world push "
          f"{'supported' if world_ok else 'not in this binary'}; {shared} of 2 ring and peg World scenes print the "
          f"legacy columns)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ultisim", action="append", default=[], help="LABEL[=JSON options], repeatable")
    ap.add_argument("--bin", action="append", default=[], help="LABEL=PATH: ultisim_bench build for that label")
    ap.add_argument("--mujoco", default="mujoco_default,mujoco_tuned", help="MuJoCo variants to run ('' for none)")
    ap.add_argument("--cases", default="", help="comma-separated case names (default: all)")
    ap.add_argument("--subset", type=int, default=None, help="first N items of every split part (smoke runs)")
    ap.add_argument("--pack", default=str(PACK_PATH))
    ap.add_argument("--out", default=str(RESULTS_JSON))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--no-speed", action="store_true", help="skip the exclusive speed phases")
    ap.add_argument("--make-pack", action="store_true", help="build the pack from data/ and the splits file")
    ap.add_argument("--self-test", action="store_true", help="check the ultisim options interface, then exit")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.make_pack:
        make_pack(Path(args.pack))
        return
    assert args.ultisim, "give at least one --ultisim LABEL"
    report = run(args)
    out = Path(args.out)
    out.write_text(json.dumps(uc_json(report), indent=1) + "\n")
    out.with_suffix(".md").write_text(markdown(report))
    print(markdown(report))
    print(f"Saved {out} and {out.with_suffix('.md')}")


def uc_json(obj: object) -> object:
    """JSON-safe copy: arrays to lists, tuples to lists, non-finite floats kept as strings."""
    obj = to_json(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: uc_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [uc_json(v) for v in obj]
    return obj


if __name__ == "__main__":
    main()
