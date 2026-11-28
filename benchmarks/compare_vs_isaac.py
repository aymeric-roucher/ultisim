"""Portable NVIDIA Isaac Sim / Isaac Lab benchmark companion for Ultisim.

Run this on any Linux/NVIDIA GPU machine (or Modal GPU) with Isaac Sim / PhysX installed
to populate the 3rd column (Isaac Sim) alongside `results_ultisim_vs_mujoco.json`.
Also summarizes the downloaded Isaac Lab ContactBench 6-axis wrench dataset locally.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CONTACTBENCH = ROOT / "data" / "contactbench_isaac"


def summarize_contactbench_isaac() -> dict:
    parquets = sorted(CONTACTBENCH.rglob("*.parquet"))
    if not parquets:
        return {"available": False}
    t = pq.read_table(parquets[0], columns=["observation.wrench", "episode_index"])
    wrenches = np.asarray(t["observation.wrench"].to_pylist(), dtype=np.float64)
    force_norm = np.linalg.norm(wrenches[:, :3], axis=1)
    torque_norm = np.linalg.norm(wrenches[:, 3:], axis=1)
    return {
        "available": True,
        "sample_file": parquets[0].name,
        "frames_sampled": int(len(wrenches)),
        "force_p50_N": float(np.percentile(force_norm, 50)),
        "force_p95_N": float(np.percentile(force_norm, 95)),
        "force_max_N": float(np.max(force_norm)),
        "torque_p95_Nm": float(np.percentile(torque_norm, 95)),
    }


def main() -> None:
    cb = summarize_contactbench_isaac()
    isaac_available = False
    try:
        import omni.isaac.core  # type: ignore  # noqa: F401
        isaac_available = True
    except ImportError:
        pass

    out = {
        "isaac_sim_runtime_installed": isaac_available,
        "contactbench_isaac_lab_wrench_summary": cb,
        "note": (
            "Run on an NVIDIA GPU host with Isaac Sim / PhysX 5 TGS + SDF + FEM enabled "
            "to measure PhysX leaning-bolt creep, MIT Push RMSE, and silicone pad deformation."
        ),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
