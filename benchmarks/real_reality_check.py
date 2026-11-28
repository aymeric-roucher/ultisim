"""Reality Check real-episode replay: ultisim vs MuJoCo (organisers' rc_engine cell model) vs the REAL UR12e + 2F-140.

    env -u PYTHONPATH .venv/bin/python benchmarks/real_reality_check.py            # full benchmark
    env -u PYTHONPATH .venv/bin/python benchmarks/real_reality_check.py --write-fixtures   # MuJoCo ground truth for Rust tests

Writes benchmarks/results_real_reality_check.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "target" / "release" / "ultisim_bench"
FIXTURES = ROOT / "tests" / "fixtures"
ENGINE = Path("/Users/aymeric/Documents/Code/DAVE/reality-check-contestant-pack/reality-check-practice/engine")
sys.path.insert(0, str(ENGINE))

from rc_engine import embodiment as E  # noqa: E402

ARM_BODY = "tool0"
GRIPPER_BASE = "gripper/base"
PADS = ("gripper/right_pad1", "gripper/left_pad1")


def robot_model() -> mujoco.MjModel:
    return E.robot_spec().compile()


def body_pose(d: mujoco.MjData, bid: int) -> tuple[np.ndarray, np.ndarray]:
    return d.xpos[bid].copy(), d.xmat[bid].reshape(3, 3).copy()


def write_fixtures(n_fk: int = 40, seed: int = 0) -> None:
    """MuJoCo forward kinematics, body Jacobian and settled 2F-140 linkage, as plain text for tests."""
    m = robot_model()
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    tool, gbase = m.body(ARM_BODY).id, m.body(GRIPPER_BASE).id
    lines = []
    for _ in range(n_fk):
        q = rng.uniform(-np.pi, np.pi, 6)
        d.qpos[:] = 0.0
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mujoco.mj_jacBody(m, d, jacp, jacr, tool)
        p_t, r_t = body_pose(d, tool)
        p_g, r_g = body_pose(d, gbase)
        row = [*q, *p_t, *r_t.ravel(), *p_g, *r_g.ravel(), *jacp[:, :6].ravel(), *jacr[:, :6].ravel()]
        lines.append(" ".join(f"{v:.17g}" for v in row))
    FIXTURES.mkdir(parents=True, exist_ok=True)
    (FIXTURES / "ur12e_fk_mujoco.txt").write_text(
        "# q[6] tool0_pos[3] tool0_rot[9 row-major] gripper_base_pos[3] gripper_base_rot[9] jacp[3x6] jacr[3x6]\n"
        + "\n".join(lines) + "\n")

    # Linkage: zero gravity, drive to a set of commands, settle, read the driver angle and pad poses
    # in the gripper base frame. MuJoCo's loop closure is soft (solref 0.005): the stock spring-link
    # preload (stiffness 0.05, springref -25.62, about 1.3 N m) stretches it by up to ~1 mm, so the
    # preload is zeroed here to compare geometry, not compliance.
    m.opt.gravity[:] = 0.0
    for side in ("right", "left"):
        m.jnt_stiffness[m.joint(f"gripper/{side}_spring_link_joint").id] = 0.0
    act = m.actuator(E.GRIPPER_ACTUATOR).id
    jd = m.joint(E.GRIPPER_JOINT).id
    pads = [m.geom(p).id for p in PADS]
    glines = []
    for ctrl in np.linspace(0.0, 200.0, 11):
        mujoco.mj_resetData(m, d)
        d.ctrl[act] = ctrl
        for _ in range(4000):
            mujoco.mj_step(m, d)
        assert d.ncon == 0, f"pads touched at ctrl {ctrl}"
        p_g, r_g = body_pose(d, gbase)
        row = [float(d.qpos[m.jnt_qposadr[jd]])]
        for g in pads:
            p = r_g.T @ (d.geom_xpos[g] - p_g)
            r = r_g.T @ d.geom_xmat[g].reshape(3, 3)
            row += [*p, *r.ravel()]
        glines.append(" ".join(f"{v:.17g}" for v in row))
    (FIXTURES / "robotiq_2f140_linkage_mujoco.txt").write_text(
        "# driver_q right_pad_pos[3] right_pad_rot[9] left_pad_pos[3] left_pad_rot[9] (gripper base frame, MuJoCo settled)\n"
        + "\n".join(glines) + "\n")
    print(f"wrote {FIXTURES}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-fixtures", action="store_true")
    args = ap.parse_args()
    if args.write_fixtures:
        write_fixtures()
        return
    raise NotImplementedError("benchmark not written yet")


if __name__ == "__main__":
    main()
