# Ultisim

Variational Rust robotics physics simulator designed to beat MuJoCo on contact accuracy, full-mesh material deformation, static friction stability, closed-loop kinematic linkages, and exact differentiability while running faster than MuJoCo on commodity hardware.

## Head-to-head measured benchmarks (Ultisim vs MuJoCo 4.0.1 vs real hardware)

![Ultisim vs MuJoCo 4.0.1: Wall Duration vs Physical Error by Category](assets/scatter_duration_vs_perf.svg)

Measured on Apple M4 (`benchmarks/compare_vs_mujoco.py`, `benchmarks/make_scatter.py`, raw data in `benchmarks/results_ultisim_vs_mujoco.json` and `benchmarks/scatter_points.json`):

| Benchmark (real ground truth) | MuJoCo 4.0.1 | Ultisim (Rust) | Key delta |
|---|---:|---:|---|
| **MIT Push** (40 held-out real pushes on unseen contact points `s` & `rep=1`, fit on 20 disjoint train pushes `rep=0`) | `pos_rmse 1.93 mm`, `yaw_rmse 2.14 deg`, `min_gap -0.31 mm`, `4,420 steps/s` | **`pos_rmse 1.39 mm`**, **`yaw_rmse 1.95 deg`**, **`min_gap +0.11 mm`**, **`30,788 steps/s`** | **-28% pos RMSE, -9% yaw RMSE, zero penetration, 7.0x faster** |
| **Leaning M24x70 bolt, +8 deg** (60 s idle, real = `0.00 deg`) | `2.54 deg` drift, `-0.11 mm` penetration, `2,071 steps/s` | **`0.023 deg` drift**, `+0.74 mm` clearance, **`15,935 steps/s`** | **111x less creep, zero penetration, 7.7x faster** |
| **Leaning M24x70 bolt, +20 deg** (60 s idle, real = `0.00 deg`) | `9.17 deg` drift, `-0.11 mm` penetration, `3,037 steps/s` | **`0.000 deg` drift**, `+0.29 mm` clearance, **`15,935 steps/s`** | **Exact zero static creep, 5.2x faster** |
| **Robotiq 2F-140 50 N edge pinch** (real = parallel + silicone pad) | `1.80 deg` pad tilt (soft `connect`), rigid pad | **`0.000 deg` pad tilt**, `0.56 mm` compression + `0.53 mm` Poisson bulge, `0.000 mm` slip | **Hard closed-loop linkage + 3D Stable Neo-Hookean FEM** |
| **Concave chamfer hole & hex pocket** (analytic SDF) | Polygonal convex decomposition | Chamfer: `+1.30 mm` gap, `0.073 mm` radial err; Hex: `+1.18 mm` gap, `23.53 mm` depth | **Zero polygonal faceting, strict `d > 0`** |
| **IFT adjoint gradients** (`d_disp/dE`, `d_disp/dF`) | Finite differences | Exact analytic adjoint, `< 1e-4` rel error vs finite diff | **Single-solve exact sensitivities** |
| **Coupled ABD + 3D FEM pad + IPC micro-scene** | `682 steps/s` (full `rc_engine` cell, 1 core) | `262,075 steps/s` (1 core), `914,949 steps/s` (8 threads) | **Scales cleanly across threads; full articulated scene TBD** |

*Note on strictly disjoint System Identification:* Friction `(mu_table, mu_pusher)` was fit on 20 real training pushes (`s in {0.0, 0.2, 0.4, 0.6, 0.8}`, `rep=0000`) and evaluated on 40 completely unseen contact positions (`s in {0.1, 0.3, 0.5, 0.7, 0.9, 1.0}`, `rep=0001`). Ultisim identified physical `(0.20, 0.25)`, whereas MuJoCo shifted to `(0.30, 0.08)` to compensate for `-0.31 mm` contact penetration.

## Reality Check cell replay against the real UR12e + 2F-140 (`benchmarks/real_reality_check.py`)

`cargo build --release --bin ultisim_bench && env -u PYTHONPATH .venv/bin/python benchmarks/real_reality_check.py`
writes `benchmarks/results_real_reality_check.json`. Each real episode replays the measured joints and the real gripper
command in ultisim (`src/arm.rs` UR12e kinematics, `src/gripper.rs` exact 2F-140 four-bar loop and identified drive,
`src/replay.rs` friction hold) and in MuJoCo with the organisers' rc_engine cell (stock and tuned). Fitted only on the
episodes of UltiBench regime 3's 15 train recordings; test = its test recordings (tray bolt M30 and nut M30 groups).
The part identity, pose and table support are estimated from the real trace (the data has no object poses or forces).

| Test, 23 episodes, 22 grasps | Real | ultisim | MuJoCo stock | MuJoCo tuned |
|---|---:|---:|---:|---:|
| Opening RMSE (mm of pad gap) | 0 | **2.56** | 10.22 | 5.75 |
| Stopping width MAE (mm) | 0 | **0.90** | 9.00 | 2.08 |
| Close / open timing MAE (ms) | 0 | **41 / 40** | 209 / 652 | 139 / 335 |
| Grasp held until release (agreement) | 22/22 held | 0.95 | 0.86 | 0.95 |

## Implemented physics core (`tests/physics_suite.rs`, 6/6 passing)

- **Unified Variational Formulation (`src/abd.rs`, `src/fem.rs`):** 12-DOF Affine Body Dynamics (ABD) with orthogonal elasticity plus 3D Stable Neo-Hookean tetrahedral Finite Element Method (FEM, inversion-safe for `J <= 0`, exact 12x12 tangent Hessians).
- **Incremental Potential Contact (IPC) + Analytic Concave SDFs (`src/ipc.rs`):** C2 logarithmic barrier potentials with conservative Continuous Collision Detection (CCD) line-search, plus exact chamfered holes, hexagonal pockets, and vertical cylinders.
- **Zero-Creep Elastoplastic Stribeck Friction (`src/abd.rs`, `src/ipc.rs`):** Persistent stick anchors with return-mapping Coulomb/Stribeck plasticity (zero viscous creep over 60 s idle) and 2-pass lagged normal-force updates for planar pushing.
- **Hard Closed-Loop Linkages & IFT Adjoints (`src/scene.rs`, `src/solver.rs`):** Augmented Lagrangian parallel linkage constraints, matrix-free Block-Jacobi Preconditioned Conjugate Gradient (PCG), and exact Implicit Function Theorem (IFT) adjoint sensitivities.

## Reproducing tests and benchmarks

```bash
# 1. Run Rust physics + adjoint + throughput test suite
cargo test --release -- --nocapture

# 2. Build benchmark CLI and run Ultisim vs MuJoCo 4.0.1 vs real MIT Push data
cargo build --release --bin ultisim_bench
.venv/bin/python benchmarks/compare_vs_mujoco.py

# 3. Isaac Sim / Isaac Lab companion script (also summarizes downloaded ContactBench wrenches)
.venv/bin/python benchmarks/compare_vs_isaac.py
```

## Real-world datasets used and Isaac Sim comparison

- **MIT Push Dataset** (https://mcube.mit.edu/push-dataset/): 35,130 real robotic pushes on `rect1` (used in Benchmark 1).
- **Real Cylinder & Hexagon Peg Insertion** (https://zenodo.org/records/22802802): real contact dynamics trajectories for circular and hexagonal pegs.
- **Copper Rings 6-Axis Wrench Insertion** (https://zenodo.org/records/6364950): 300 real Franka Panda + ATI Nano25 insertion attempts across -3 to +3 mm offsets.
- **IndustRealKit** (https://github.com/NVlabs/industrealkit): NIST Task Board 1 CAD and real 0.5-0.6 mm 3D-printed PLA clearances.
- **EXOKERN ContactBench Isaac Lab** (https://huggingface.co/datasets/EXOKERN/contactbench-forge-peginsert-v0.1.1): 5,000 Isaac Lab peg-insert episodes with 6-axis wrenches (sampled 488,571 frames: `p50=1.22 N`, `p95=8.32 N`, `max=27.01 N`).
- **Reality Check real UR12e telemetry** (https://huggingface.co/datasets/w3joe/reality-check-dataset): real UR12e + Robotiq 2F-140 episodes.
- **Unavailable / offline sources checked:** Lab-CORO TactileDataset WD MyCloud NAS (https://github.com/Lab-CORO/TactileDataset) currently reports `"cloudConnected": false`; NVIDIA BioTac Google Site and IBM Box link are dead.

## Roadmap toward full Tier 2 and Tier 3

- **Tier 2:** Full articulated UR12e Featherstone kinematics coupled monolithically to ABD/FEM, GPU compute (`wgpu` / CUDA) Matrix-Free Multigrid Newton, quadratic (`P2`) / mixed (`u-p`) locking-free FEM, Python bindings (`PyO3`), and zero-copy ray-traced rendering.
- **Tier 3:** Isogeometric NURBS contact, coupled Moving Least Squares Material Point Method (MLS-MPM) for fluids/fracture, learned Newton preconditioners with exact variational residual checks, and harmonic-drive electromechanical + optical tactile co-simulation.
