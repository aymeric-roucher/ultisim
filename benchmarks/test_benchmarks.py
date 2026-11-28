"""Tests of the Python benchmarks: splits, pack shapes, metrics, hardware block, size budget and one tiny run per case.

    cargo build --release --bin ultisim_bench
    env -u PYTHONPATH .venv/bin/python -m pytest benchmarks/test_benchmarks.py -q

Under a minute once benchmarks/ultibench_pack.json.gz exists (the first run builds it from data/, about 80 s). No Modal.
The end-to-end numbers in SMOKE are pinned: a physics change in the Rust crate or in a MuJoCo model moves them, and
the commit that moves them updates them here on purpose.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

BENCH = Path(__file__).resolve().parent
sys.path[:0] = [str(BENCH), str(BENCH.parent / "tools")]
import ultibench_cases as uc  # noqa: E402
import ultibench_merged as ub  # noqa: E402

SPLITS = json.loads(ub.SPLITS_PATH.read_text())
CASE_NAMES = [c.name for c in uc.CASES]
V1, V2 = "1d", "n x 2"  # array shapes of a pack item field; other fields are named by their Python type

# case -> (items per part, item fields, meta keys)
PACK_SHAPE: dict[str, tuple[tuple[int, int, int], dict[str, str], list[str]]] = {
    "mit_push": ((40, 191, 40), {"id": "str", "dt": "float", "obj_init": V1, "obj_final": V1, "tip_xy": V2}, []),
    "copper_rings": ((24, 120, 72), {"id": "str", "dt": "float", "x_real": "n x 3", "x_ref": "n x 3", "fz_real": V1}, []),
    "ur12e_gripper": ((25, 36, 0), {"id": "str", "dt": "float", "cmds": V1, "meas": V1}, []),
    "silicone_biaxial": ((5, 15, 0), {"id": "str", "material": "str", "length_m": "float", "thickness_m": "float",
                                      "dx_m": V1, "fx_n": V1, "dy_m": V1, "fy_n": V1}, []),
    "peg_hex_real": ((8, 25, 25), {"id": "str", "split": "str", "qpos": "n x 7", "qvel": "n x 6", "ft": "n x 6",
                                   "wrench": "n x 3"}, ["damping", "models", "scenes"]),
    "leaning_bolt": ((1, 2, 2), {"id": "str", "lean_deg": "float"}, ["bolt"]),
}

# case -> (fixed physical parameters, MuJoCo settings and MuJoCo parameters when they differ, ultisim metric, MuJoCo
# metric) on the first two test items
ELASTO_E = dict.fromkeys(uc.ELASTO_THICKNESS, 2.0e5)
SMOKE: dict[str, tuple[dict, dict, float, float]] = {
    "mit_push": ({"mu_table": 0.27, "mu_pusher": 0.27}, {"settings": uc.MJ_DEFAULT}, 0.8651999243952322, 2.5980966118541433),
    "copper_rings": (uc.RING_START, {"settings": uc.MJ_DEFAULT}, 0.9540368104515651, 0.7534098657286896),
    "ur12e_gripper": (uc.GRIP_UL_START, {"settings": None, "params": {"stop": 0.21}}, 0.014447286222963256, 0.03680950470374526),
    "silicone_biaxial": (ELASTO_E, {"settings": uc.MJ_FLEX_DEFAULT}, 0.07486559336162665, 16.708939010801146),
    "peg_hex_real": ({"mu": 0.27}, {"settings": uc.MJ_DEFAULT}, 3.1200320621512927, 2.8519063129684303),
    "leaning_bolt": ({}, {"settings": uc.MJ_DEFAULT}, 0.05027186469411227, 54.29519426399861),
}

# Hand-computed metric inputs. A 3-4-5 push error, a 1 mm ring offset, a 0.1 opening offset.
A = np.array
PUSH = [{"obj_init": A([0.0, 0.0, 0.0]), "obj_final": A([0.1, 0.0, 0.0])}]
RING = [{"x_real": A([[0.0, 0.0, 0.0], [0.0, 0.0, -0.01]]), "x_ref": np.zeros((2, 3)), "fz_real": A([2.0, 2.0])}]
RING_PRED = (RING[0]["x_real"] + [0.001, 0.0, 0.0], A([1.0, -1.0]))
RING_SIM = 60.0 * (1.0 - 0.001 / np.sqrt(0.5e-4)) + 20.0
GRIP = [{"meas": A([0.0, 1.0, 1.0, 0.0]), "cmds": np.zeros(4)}]
ELASTO = [{"fx_n": A([3.0, 4.0]), "fy_n": A([0.0, 0.0]), "dx_m": np.zeros(2)}]
ELASTO_REL = np.sqrt(0.5) / 2.5
PEG = [{"key": "a", "skipped": False, "f_sim": A([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),
        "f_meas": A([[0.0, 0.0, 4.0], [0.0, 0.0, 0.0]]), "pos_err_mm": 2.0, "rot_err_deg": 1.0, "wall_ms": 10.0}]
BOLT = [{"drift_deg": 1.0, "min_gap_mm": 0.2, "wall_ms": 1000.0}, {"drift_deg": 3.0, "min_gap_mm": -0.1, "wall_ms": 2000.0}]
METRICS: list[tuple[str, str, tuple, object]] = [
    ("ultibench_cases", "wrap_angle", (1.5 * np.pi,), -0.5 * np.pi),
    ("ultibench_cases", "push_errors", (PUSH, [(0.103, 0.004, 0.0)]),
     {"pos_rmse_mm": 5.0, "yaw_rmse_deg": 0.0, "score": 5.0, "similarity_pct": 95.0, "n_pos_err_over_10mm": 0}),
    ("ultibench_cases", "gap_stats", ([0.001, -0.002, 0.003],), {"min_gap_mm": -2.0, "median_contact_gap_mm": 1.0}),
    ("ultibench_cases", "quat_angle_deg", (A([1.0, 0.0, 0.0, 0.0]), A([1.0, 1.0, 0.0, 0.0])), 90.0),
    ("ultibench_cases", "ring_scores", (RING, [RING_PRED], [2.0], [0.0005]),
     {"pos_rmse_mm": 1.0, "fz_rmse_N": 1.0, "similarity_pct": RING_SIM, "score": 100.0 - RING_SIM, "min_gap_mm": 0.5,
      "ctrl_steps_per_s": 1000.0}),
    ("ultibench_cases", "grip_scores", (GRIP, [GRIP[0]["meas"] + 0.1], [2.0]),
     {"opening_rmse": 0.1, "similarity_pct": 100.0 * (1.0 - 0.1 / np.sqrt(0.5)), "ctrl_steps_per_s": 2000.0}),
    ("ultibench_cases", "elasto_scores", (ELASTO, [(A([3.0, 4.0]), A([1.0, 1.0]))], [1.0]),
     {"force_rel_rmse": ELASTO_REL, "n_diverged": 0, "similarity_pct": 100.0 * (1.0 - ELASTO_REL), "points_per_s": 2000.0}),
    ("ultibench_cases", "peg_metrics", (PEG, [0.001]),
     {"pos_err_mm": 2.0, "force_rmse_N": np.sqrt(4.5), "force_rmse_contact_N": 3.0, "score": 2.0 + np.sqrt(4.5),
      "min_gap_mm": 1.0, "window_steps_per_s": 1000.0}),
    ("ultibench_cases", "bolt_aggregate", (BOLT,),
     {"drift_deg": 2.0, "min_gap_mm": -0.1, "max_drift_deg": 3.0, "score": 2.0, "sim_s_per_wall_s": 40.0}),
    ("ultibench_v3", "se2_similarity_pct", (PUSH[0]["obj_init"], PUSH[0]["obj_final"], (0.103, 0.004), 0.0), (95.0, 5.0, 0.0)),
    ("ultibench_v3", "insertion_similarity_pct", (RING_PRED[0], RING[0]["x_real"], RING_PRED[1], RING[0]["fz_real"]),
     (RING_SIM, 1.0, 1.0)),
    ("ultibench_v3", "elastomer_similarity_pct", (A([3.0, 4.0]), A([1.0, 1.0]), A([3.0, 4.0]), A([0.0, 0.0])),
     100.0 * (1.0 - ELASTO_REL)),
    ("spread", "interval_coverage", (np.tile(np.arange(101.0), (2, 1)), A([50.0, 99.0])),
     {"n": 2, "coverage_50": 0.5, "width_50": 50.0, "coverage_90": 0.5, "width_90": 90.0, "median_abs_err": 24.5}),
    ("spread", "binary_calibration", (A([0.0, 1.0, 1.0, 0.0]), A([0.0, 1.0, 0.0, 0.0])),
     {"n": 4, "brier": 0.25, "base_rate": 0.25, "brier_of_base_rate": 0.1875}),
]


@pytest.fixture(scope="session")
def pack() -> dict:
    assert uc.BIN.is_file(), f"build first: cargo build --release --bin ultisim_bench ({uc.BIN})"
    if not ub.PACK_PATH.exists():
        ub.make_pack(ub.PACK_PATH)
    return ub.load_pack(ub.PACK_PATH, None)


def field_shape(value: object) -> str:
    if isinstance(value, np.ndarray):
        return V1 if value.ndim == 1 else f"n x {value.shape[1]}"
    return type(value).__name__


@pytest.mark.parametrize("name", CASE_NAMES)
def test_split_and_pack(name: str, pack: dict) -> None:
    """Parts are disjoint, the pack holds exactly the split's items in order, and every item has the pinned fields."""
    counts, fields, meta_keys = PACK_SHAPE[name]
    split = SPLITS[name]
    assert tuple(len(split[p]) for p in ub.PARTS) == counts
    ids = [str(i) for p in ub.PARTS for i in split[p]]
    assert len(set(ids)) == len(ids), "an id is in two parts of the split"
    for part in ub.PARTS:
        items = pack[name]["items"][part]
        assert len(items) == len(split[part])
        assert all({k: field_shape(v) for k, v in it.items()} == fields for it in items)
    assert sorted(pack[name]["meta"]) == meta_keys


@pytest.mark.parametrize(("module", "function", "args", "expected"), METRICS, ids=[m[1] for m in METRICS])
def test_metric(module: str, function: str, args: tuple, expected: object) -> None:
    got = getattr(importlib.import_module(module), function)(*args)
    if isinstance(expected, dict):
        got = {k: got[k] for k in expected}
    assert got == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("name", CASE_NAMES)
def test_case_smoke(name: str, pack: dict) -> None:
    """Both adapters of every case, end to end on two test items with fixed parameters (no fitting)."""
    case = ub.case_by_name(name)
    params, mujoco_fit, want_ultisim, want_mujoco = SMOKE[name]
    items, meta = pack[name]["items"]["test"][:2], pack[name]["meta"]
    got = (case.eval_ultisim(items, meta, {}, {"params": params})[case.metric],
           case.eval_mujoco(items, meta, {"params": params, **mujoco_fit})[case.metric])
    assert got == pytest.approx((want_ultisim, want_mujoco), rel=1e-6)


@pytest.mark.parametrize(("variant", "want", "tolerance"), [("legacy", SMOKE["leaning_bolt"][2], 1e-7), ("full", 3.46e-6, 1e-6)])
def test_ablation_leaning_bolt(variant: str, want: float, tolerance: float, pack: dict) -> None:
    """The ablation runs on the registry's pack: its legacy unit gives the leaning_bolt case's number, its World
    unit holds the bolt (drift in degrees over 60 s, mean of the two test angles)."""
    sys.path.insert(0, str(BENCH / "ablation"))
    import ablation

    assert ablation.lean(ablation.VARIANTS[variant])["test"]["drift_deg"] == pytest.approx(want, abs=tolerance)


def test_solver_ablation_reads_world_push(pack: dict) -> None:
    """solver_ablation.py parses the World push line itself: one train push must come back scored."""
    import solver_ablation

    (row,) = solver_ablation.run_push(pack["mit_push"]["items"]["train"][:1], (0.3, 0.15), ["base=fast"])
    assert 0.0 <= row["sim"] <= 100.0 and row["steps"] > 0 and row["wall_ms"] > 0


def test_ultisim_options_interface() -> None:
    ub.self_test()


def test_hardware_block() -> None:
    from hardware import hardware

    hw = hardware(cores_used=3)
    assert {"machine", "os", "arch", "cpu", "logical_cpus", "usable_cpus", "cpu_quota", "gpu", "compute", "python",
            "load_avg_start", "cores_used"} <= set(hw)
    assert hw["cpu"] in hw["machine"] and hardware("Modal A10G")["machine"] == "Modal A10G"
    assert 1 <= hw["usable_cpus"] <= hw["logical_cpus"] and len(hw["load_avg_start"]) == 3 and hw["cores_used"] == 3
    json.dumps(hw)


@pytest.mark.parametrize(("budget", "over"), [(None, False), (0, True)])
def test_size_budget(budget: int | None, over: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The committed budget holds for the working tree; a budget of 0 fails the run."""
    import size_report

    sizes = size_report.working_tree()
    assert sizes["benchmarks/test_benchmarks.py"] == len(Path(__file__).read_text())
    assert all(Path(p).suffix in size_report.LANGUAGES for p in sizes)
    monkeypatch.setattr(size_report, "chart", lambda points, limit: None)
    if budget is not None:
        monkeypatch.setattr(size_report, "BUDGET", tmp_path / "budget.json")
        size_report.BUDGET.write_text(json.dumps({"max_total_characters": budget}))
    if over:
        with pytest.raises(SystemExit, match="over budget"):
            size_report.main()
    else:
        size_report.main()
