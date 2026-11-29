"""Accuracy against compute effort: every simulator at several effort levels on the UltiBench test splits.

    env -u PYTHONPATH .venv/bin/python benchmarks/effort.py            # sweep, writes benchmarks/results_effort.json

ultisim and MuJoCo are rerun here at each level with the physical parameters of the published fit
(benchmarks/ultibench_results_modal.json), one process, one core. A level changes only numerical effort:
  ultisim  the precision profile of the push, gripper and silicone scenes, the step-error tolerance and largest step
           of the coupled-solver scenes (rings, peg, leaning bolt);
  MuJoCo   the time step, every other setting at its default (the gripper and silicone models keep their own step, so
           MuJoCo is the same at every level on those two cases).
Isaac Sim is not rerun: its two levels are the published default and tuned runs.
Time per step is put on the published run's hardware: published time at the default level x (time here at the level /
time here at the default level).
"""
from __future__ import annotations

import json
import math
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ultibench as ub  # noqa: E402
import ultibench_cases as uc  # noqa: E402

OUT = ub.BENCH / "results_effort.json"
PROFILE_CASES = ("mit_push", "ur12e_gripper", "silicone_biaxial")
# level -> (ultisim profile, ultisim coupled-solver options, MuJoCo time step); "medium" is every default.
LEVELS: dict[str, tuple[str, dict, float]] = {
    "low": ("fast", {"err_tol": 1e-3, "dt_max": 0.05}, 0.005),
    "medium": ("balanced", {}, 0.002),
    "high": ("accurate", {"err_tol": 5e-5, "dt_max": 0.01}, 0.001),
    "max": ("ultra", {"err_tol": 1e-5, "dt_max": 0.005}, 0.0005),
}


def sweep() -> dict:
    pack = ub.load_pack(ub.PACK_PATH, None)
    published = json.loads((ub.BENCH / "ultibench_results_modal.json").read_text())["cases"]
    rows: dict[str, dict] = {}
    for name, pub in published.items():
        case, data = ub.case_by_name(name), pack[name]
        test, m, sk = data["items"]["test"], pub["metric"], pub["speed_key"]
        for level, (profile, solver, timestep) in LEVELS.items():
            options = {"profile": profile} if name in PROFILE_CASES else solver
            fit = pub["sims"]["mujoco_default"]["fitted"]
            stepped = "timestep" in (fit["settings"] or {})  # the gripper and silicone models keep their own step
            mj_fit = {**fit, "settings": {**fit["settings"], "timestep": timestep}} if stepped else fit
            runs = {"ultisim": lambda: case.eval_ultisim(test, data["meta"], options, pub["sims"]["ultisim:default"]["fitted"]),
                    "mujoco": lambda: case.eval_mujoco(test, data["meta"], mj_fit)}
            for sim, run in runs.items():
                try:
                    r = run()
                    rows.setdefault(name, {}).setdefault(sim, {})[level] = {"error": r[m], "per_s": r[sk]}
                except RuntimeError as e:  # MuJoCo unstable at this step, or an ultisim step failing at this tolerance
                    rows.setdefault(name, {}).setdefault(sim, {})[level] = {"failed": str(e)[:200]}
                print(name, level, sim, rows[name][sim][level], flush=True)
    return {"hardware": {"machine": platform.machine(), "processor": platform.processor(), "note": "one process, one core"},
            "levels": {k: {"ultisim_profile": v[0], "ultisim_solver": v[1], "mujoco_timestep": v[2]} for k, v in LEVELS.items()},
            "cases": rows}


if __name__ == "__main__":
    OUT.write_text(json.dumps(sweep(), indent=1))
    print(f"Saved {OUT}")
