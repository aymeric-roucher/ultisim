# UltiBench and Curated Real-World Simulator Benchmarks

Goal: compare **Ultisim**, **MuJoCo 4.0.1**, and **NVIDIA Isaac Sim (PhysX 5)** on both **physical similarity to reality (%)** and **wall-clock speed**, using strictly held-out real hardware trajectories plus canonical independent physics-engine stress tests.

## 1. Merged UltiBench (`benchmarks/ultibench_merged.py`, cases in `benchmarks/ultibench_cases.py`; not yet run on the full set)

Every regime is a registered case with a fixed train / test / holdout split (`benchmarks/ultibench_splits.json`),
one metric (lower is better) and runners for ultisim (labelled variants), MuJoCo default, MuJoCo tuned on train,
and (on Modal) Isaac Sim default and tuned. Results go to `benchmarks/ultibench_merged_results_modal.md`.

| Case | Kind | Source | Split (train / test / holdout) | Metric |
|---|---|---|---|---|
| mit_push | real | https://mcube.mit.edu/push-dataset/ | 40 / 191 / 40 | final pose error, mm |
| copper_rings | real | https://zenodo.org/records/6364950 | 24 (slot 1) / 120 (hard offsets, slots 2-4) / 72 (easy offsets) | pose RMSE, mm (+ ATI normal force) |
| ur12e_gripper | real | https://huggingface.co/datasets/w3joe/reality-check-dataset | 25 / 36 / 0 | opening RMSE |
| silicone_biaxial | real | https://zenodo.org/records/15187640 | 5 (one per material) / 15 / 0 | force RMSE / RMS force |
| peg_hex_real | real | https://zenodo.org/records/22802802 | 8 episodes / 25 / 25 | pose error after 10 records, mm (+ F/T force) |
| leaning_bolt | ANALYTIC | Coulomb static equilibrium (not a measurement) | 1 / 2 / 2 lean angles | drift over 60 s, deg |

Fairness rules (details in the `ultibench_cases.py` docstring): fits use the train split only; physical
parameters use the same log-grid search for MuJoCo and ultisim (Isaac uses coarser grids, flagged); MuJoCo
contacts are explicit pairs with the fitted friction (not the max of the two geoms); the ring hole is the same
chamfered bore in MuJoCo (48 convex sectors) and ultisim; every contact case reports penetration and standoff.

## 2. Downloaded locally, queued for UltiBench v0.3

- **Real Cylindrical and Hexagonal Peg-in-Hole Insertion Contact Dynamics**
  - Source: https://zenodo.org/records/22802802 (`data/real_peg_hex_insertion.zip`, 172 MB, `cylinder_peg` and `hexagon_peg` real episodes; requires UR10e FK mapping for `qpos_ref`).
  - Tests: Tight-clearance concave contact, chamfer guidance, and jamming/wedging prediction.
- **IndustRealKit / NIST Assembly Task Board 1**
  - Source: https://github.com/NVlabs/industrealkit (`data/industrealkit/`, real 0.5-0.6 mm 3D-printed PLA clearances).
  - Tests: Tight-tolerance peg, gear, and connector insertion fidelity.
- **EXOKERN ContactBench Isaac Lab Peg-Insert Reference**
  - Source: https://huggingface.co/datasets/EXOKERN/contactbench-forge-peginsert-v0.1.1 (`data/contactbench_isaac/`, 5,000 Isaac Lab episodes, 6-axis wrenches).
  - Tests: Cross-simulator wrench alignment with NVIDIA Isaac Lab / PhysX 5.

## 3. External canonical benchmarks to integrate next

- **Erez, Tassa, Todorov (ICRA 2015) Multi-Engine Robotics Suite**
  - Reference: https://homes.cs.washington.edu/~todorov/papers/ErezICRA15.pdf
  - Tests: Energy/momentum conservation, stacked-box drift, closed-loop kinematic chains, and multi-joint articulated accuracy vs Bullet, MuJoCo, ODE, and PhysX.
- **Incremental Potential Contact (IPC) Stress & Extreme-Deformation Suite**
  - Reference: https://ipc-sim.github.io/ (Li et al., SIGGRAPH 2020)
  - Tests: Thin-shell / thin-washer non-interpenetration, high-speed impact CCD, twist-buckle hyperelasticity, and 10^6 stiffness-ratio rigid-soft coupling.
- **Factory & IndustReal Real-to-Sim Tight Assembly Benchmarks (RSS 2022-2023)**
  - Reference: https://arxiv.org/abs/2205.03532 and https://sites.google.com/usc.edu/industreal
  - Tests: Nut-on-bolt threading, real SDF-based gear meshing, and sim-to-real policy transfer rates.
- **Real Soft Tactile & Elastomer Indentation Datasets**
  - Lab-CORO TactileDataset (15,400 real + 15,400 Abaqus + 15,400 Isaac Gym on Robotiq 2F-85): https://github.com/Lab-CORO/TactileDataset *(currently awaiting their WD MyCloud NAS to come back online)*.
  - Real elastomer indentation benchmark (Frontiers in Robotics and AI, 2025): https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1639524/full.
- **NVIDIA Isaac Sim / PhysX 5 Linux GPU Evaluation**
  - Script: `benchmarks/compare_vs_isaac.py` (run on a Linux host with an NVIDIA RTX GPU to populate the 3rd simulator column directly into `ultibench_results.json`).
