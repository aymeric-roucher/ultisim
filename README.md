# Ultisim

Variational Rust robotics physics simulator designed to beat MuJoCo on contact accuracy, full-mesh material deformation, static friction stability, closed-loop kinematic linkages, and exact differentiability while running faster than MuJoCo on commodity hardware.

## UltiBench results (real ground truth, MuJoCo default and tuned)

Produced by one command, `env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py`, with fixed splits in
`benchmarks/ultibench_splits.json`; protocol, case notes and which wins survive fair tuning are in
[BENCHMARKS.md](BENCHMARKS.md).

Test split value, holdout in parentheses; secondary test metrics below each value. Lower is better.

| Case | Metric | MuJoCo default | MuJoCo tuned | ultisim | Best on test |
|---|---|---:|---:|---:|---|
| mit_push | pos_rmse_mm [mm] | 2.04 (1.74)<br>pos_median_mm 1.67<br>n_pos_err_over_10mm 0<br>yaw_rmse_deg 1.88<br>similarity_pct 67.2<br>median_contact_gap_mm -0.302 | 2.04 (1.74)<br>pos_median_mm 1.67<br>n_pos_err_over_10mm 0<br>yaw_rmse_deg 1.87<br>similarity_pct 67.2<br>median_contact_gap_mm -0.358 | 4.54 (4.7)<br>pos_median_mm 1.31<br>n_pos_err_over_10mm 4<br>yaw_rmse_deg 4<br>similarity_pct 68.6<br>median_contact_gap_mm 0.144 | mujoco_default |
| peg_hex_real | pos_err_mm [mm after 10 records (~1 s)] | 2.51 (2.46)<br>rot_err_deg 1.18<br>force_rmse_N 3.03<br>force_rmse_contact_N 3.6<br>max_start_shift_mm 0 | 1.94 (1.82)<br>rot_err_deg 1.01<br>force_rmse_N 2.55<br>force_rmse_contact_N 2.98<br>max_start_shift_mm 0 | 2.6 (2.36)<br>rot_err_deg 0.458<br>force_rmse_N 3.12<br>force_rmse_contact_N 3.69<br>max_start_shift_mm 0.624 | mujoco_tuned |
| copper_rings | pos_rmse_mm [mm] | 1.12 (1.42)<br>fz_rmse_N 2.18<br>similarity_pct 67<br>min_gap_mm -0.582 | 1.75 (2.32)<br>fz_rmse_N 1.8<br>similarity_pct 69.9<br>min_gap_mm -0.387 | 0.909 (1.78)<br>fz_rmse_N 2.25<br>similarity_pct 65.9<br>min_gap_mm 0.497 | ultisim |
| ur12e_gripper | opening_rmse [normalised opening] | 0.0714<br>similarity_pct 77.6 | 0.0712<br>similarity_pct 77.7 | 0.0486<br>similarity_pct 85 | ultisim |
| leaning_bolt (analytic truth, not measured) | drift_deg [deg over 60 s] | 54.3 (56.4)<br>tip_slide_mm 63.8<br>rest_gap_table_mm -0.254<br>rest_gap_wall_mm -6.41e-09<br>min_gap_mm -0.363 | 0.126 (2.23e-10)<br>tip_slide_mm 0.118<br>rest_gap_table_mm -4.7e-06<br>rest_gap_wall_mm -8.1e-07<br>min_gap_mm -0.00246 | 0.0338 (0.131)<br>tip_slide_mm 0.0674<br>rest_gap_table_mm 0.687<br>rest_gap_wall_mm 0.635<br>min_gap_mm 0.435 | ultisim |

Speed on the same scene at matched train accuracy (fastest MuJoCo setting tried by the tuner whose train score is at least as good as ultisim's):

| Case | Speed unit | ultisim | MuJoCo at ultisim's accuracy |
|---|---|---:|---:|
| mit_push | ctrl_steps_per_s | 41,758 | none of 51 settings reached it |
| leaning_bolt | sim_s_per_wall_s | 1.71e+03 | 122 |
| peg_hex_real | window_steps_per_s | 291 | 4.49e+03 |
| copper_rings | ctrl_steps_per_s | 96,060 | none of 128 settings reached it |

## Implemented physics core (`tests/physics_suite.rs`, unit tests)

- **Unified Variational Formulation (`src/abd.rs`, `src/fem.rs`):** 12-DOF Affine Body Dynamics (ABD) with orthogonal elasticity plus 3D Stable Neo-Hookean tetrahedral Finite Element Method (FEM, inversion-safe for `J <= 0`, exact 12x12 tangent Hessians).
- **Incremental Potential Contact (IPC) + Analytic Concave SDFs (`src/ipc.rs`):** C2 logarithmic barrier potentials with conservative Continuous Collision Detection (CCD) line-search, plus exact chamfered holes, hexagonal pockets, and vertical cylinders.
- **Zero-Creep Elastoplastic Stribeck Friction (`src/abd.rs`, `src/ipc.rs`):** Persistent stick anchors with return-mapping Coulomb/Stribeck plasticity (zero viscous creep over 60 s idle) and 2-pass lagged normal-force updates for planar pushing.
- **Hard Closed-Loop Linkages & IFT Adjoints (`src/scene.rs`, `src/solver.rs`):** Augmented Lagrangian parallel linkage constraints, matrix-free Block-Jacobi Preconditioned Conjugate Gradient (PCG), and exact Implicit Function Theorem (IFT) adjoint sensitivities.

## Reproducing tests and benchmarks

```bash
# 1. Run Rust physics + adjoint + throughput test suite
cargo test --release -- --nocapture

# 2. Build the benchmark CLI and run UltiBench (writes benchmarks/ultibench_results.{json,md})
cargo build --release --bin ultisim_bench
env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py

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
