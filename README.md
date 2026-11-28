# Ultisim

Variational Rust robotics physics simulator designed to beat MuJoCo on contact accuracy, full-mesh material deformation, static friction stability, closed-loop kinematic linkages, and exact differentiability while running faster than MuJoCo on commodity hardware.

## UltiBench: ultisim vs MuJoCo (default and tuned) vs Isaac Sim against real ground truth

Six regimes, each a registered case (`benchmarks/ultibench_cases.py`) with a fixed split (`benchmarks/ultibench_splits.json`):
MIT Push, Franka copper ring, UR12e + 2F-140 gripper, silicone biaxial stretch, real hex peg, and the leaning bolt
(analytic truth, labelled as such). All fitting is on the train split only; every simulator reads the same pack.
MuJoCo is reported both with its default solver settings and tuned on train; Isaac Sim default and with a modest
train-only tune. ultisim variants are labelled options dicts (`--ultisim LABEL=JSON`, e.g. `{"solver": "world"}`);
the interface is documented in `benchmarks/ultibench.py`.

![UltiBench: error per regime](assets/ultibench_regimes.png)

![UltiBench: accuracy vs speed at the same CPU reservation](assets/ultibench_pareto.png)

Results: `benchmarks/ultibench_results_modal.md` (Modal A10G, full set, hardware block in the JSON).

## Implemented physics core (`tests/physics_suite.rs`, 6/6 passing)

- **Unified Variational Formulation (`src/abd.rs`, `src/fem.rs`):** 12-DOF Affine Body Dynamics (ABD) with orthogonal elasticity plus 3D Stable Neo-Hookean tetrahedral Finite Element Method (FEM, inversion-safe for `J <= 0`, exact 12x12 tangent Hessians).
- **Incremental Potential Contact (IPC) + Analytic Concave SDFs (`src/ipc.rs`):** C2 logarithmic barrier potentials with conservative Continuous Collision Detection (CCD) line-search, plus exact chamfered holes, hexagonal pockets, and vertical cylinders.
- **Zero-Creep Elastoplastic Stribeck Friction (`src/abd.rs`, `src/ipc.rs`):** Persistent stick anchors with return-mapping Coulomb/Stribeck plasticity (zero viscous creep over 60 s idle) and 2-pass lagged normal-force updates for planar pushing.
- **Hard Closed-Loop Linkages & IFT Adjoints (`src/scene.rs`, `src/solver.rs`):** Augmented Lagrangian parallel linkage constraints, matrix-free Block-Jacobi Preconditioned Conjugate Gradient (PCG), and exact Implicit Function Theorem (IFT) adjoint sensitivities.

## Reproducing tests and benchmarks

```bash
cargo test --release -- --nocapture
cargo build --release --bin ultisim_bench
env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py --make-pack          # pack from data/ (once)
env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py --self-test          # ultisim options interface
env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py --ultisim vanilla --subset 2   # local smoke
env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py --ultisim vanilla              # local full (no Isaac)
modal run benchmarks/modal_ultibench.py --ultisim vanilla                       # full set on A10G, with Isaac
env -u PYTHONPATH .venv/bin/python benchmarks/render_charts.py                  # charts from the results file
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
