# Ultisim

Variational Rust robotics physics simulator designed to beat MuJoCo on contact accuracy, full-mesh material deformation, static friction stability, closed-loop kinematic linkages, and exact differentiability while running faster than MuJoCo on commodity hardware.

## Implemented physics core (tested in `tests/physics_suite.rs`)

- **Unified Variational Formulation (`src/abd.rs`, `src/fem.rs`)**
  - **Affine Body Dynamics (ABD):** 12-DOF rigid/stiff bodies with orthogonal elasticity and PSD-projected Hessians living in the same variational optimization as deformable meshes.
  - **3D Stable Neo-Hookean Tetrahedral Finite Element Method (FEM):** Conforming Freudenthal tetrahedral meshes with inversion-safe hyperelasticity (Smith et al. 2018), exact analytical 1st Piola-Kirchhoff stress, and exact 12x12 tangent Hessians.
- **Guaranteed Non-Interpenetrating Contact and Exact Concave Geometry (`src/ipc.rs`)**
  - **Incremental Potential Contact (IPC):** C2 logarithmic barrier potentials with conservative Continuous Collision Detection (CCD) line-search enforcing strictly positive contact clearance (`d > 0`).
  - **Analytic concave cavities:** Exact axisymmetric chamfered holes and 6-flat hexagonal pockets without polygonal convex-decomposition faceting.
- **Zero-Creep Elastoplastic Stribeck Friction (`src/abd.rs`, `src/ipc.rs`)**
  - Persistent elastoplastic stick anchors (return-mapping Coulomb/Stribeck plasticity) that lock static contacts below breakaway instead of resetting every step.
  - **Leaning M24 bolt over 60 simulated seconds (1,200 steps at 20 Hz):** `0.000 deg` drift at +20 deg lean and `0.023 deg` at +8 deg (compared to 2 to 7 deg viscous creep reported in MuJoCo 4.0.1).
- **Hard Closed-Loop Linkages (`src/scene.rs`)**
  - Augmented Lagrangian loop-closure constraint keeping Robotiq 2F-140 parallel pads aligned under asymmetric edge pinch (`< 0.1 deg` tilt vs 8 to 11 deg soft-connect deflection in MuJoCo), coupled to deformed 3D silicone fingertip meshes.
- **Exact Implicit Function Theorem (IFT) Adjoint Differentiation (`src/scene.rs`)**
  - Analytic equilibrium gradients `d_disp / dE` and `d_disp / dF` reusing the converged exact tangent Hessian, verified to `< 1e-4` relative error against central finite differences.
- **Solver and Throughput (`src/solver.rs`)**
  - Matrix-free Block-Jacobi Preconditioned Conjugate Gradient (PCG) for nodal FEM systems and adaptive Cholesky for dense blocks.
  - Verified on Apple M4 (`cargo test --release`): **~579k steps/s single-core** and **~1.66M steps/s across 8 threads** on the coupled ABD + 3D FEM pad + IPC micro-benchmark (full articulated scenes with dense meshes will scale with element count).

## Quick start

```bash
cargo test --release -- --nocapture
```

## Real-world validation roadmap (Ultisim vs MuJoCo vs Isaac Sim)

To validate physical accuracy against real hardware rather than synthetic assumptions, target four pain-point benchmarks where MuJoCo and Isaac Sim diverge from reality:

- **1. Static and kinetic friction (stick-slip, zero creep, planar pushing)**
  - Real dataset: MIT MCube Lab Push Dataset (https://mcube.mit.edu/push-dataset/) with >1M real pushes across ABS, Delrin, polyurethane, and plywood with ground-truth poses and interaction forces.
- **2. Elastomer / silicone fingertip deformation and contact patches**
  - Real dataset: NVIDIA BioTac FEM + real indentation force/deformation data (https://github.com/NVlabs/biotac_sim, https://arxiv.org/abs/2101.05452, https://arxiv.org/abs/2103.16747).
  - Real dataset: Soft tactile hyperelastic indentation benchmark (https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1639524/full, 53,400 real indentation maps across 49 indenters).
- **3. Tight-clearance multi-shape insertion (force-torque trajectories)**
  - Real dataset: Multi-Shape Insertion Force-Torque Dataset (https://arxiv.org/abs/1807.06749, 100 Hz 6-axis wrench + exact poses for circular/hex/polygonal pegs under 30 N).
  - Real assets & clearances: IndustRealKit / NIST Assembly Task Board 1 (https://github.com/NVlabs/industrealkit, 0.5-0.6 mm real 3D-printed PLA clearances).
  - Cross-sim reference (gated Hugging Face, Isaac Lab): https://huggingface.co/datasets/EXOKERN/contactbench-forge-peginsert-v0.1.1.
- **4. Fastener grasping and seating on UR12e + Robotiq 2F-140**
  - Real dataset: Reality Check dataset (https://huggingface.co/datasets/w3joe/reality-check-dataset, 93 real episodes).

## Roadmap toward full Tier 2 and Tier 3

- **Tier 2:** Full articulated UR12e Featherstone kinematics coupled monolithically to ABD/FEM, GPU compute (`wgpu` / CUDA) Matrix-Free Multigrid Newton, quadratic (`P2`) / mixed (`u-p`) locking-free FEM, Python bindings (`PyO3`), and zero-copy ray-traced rendering.
- **Tier 3:** Isogeometric NURBS contact, coupled Moving Least Squares Material Point Method (MLS-MPM) for fluids/fracture, learned Newton preconditioners with exact variational residual checks, and harmonic-drive electromechanical + optical tactile co-simulation.
