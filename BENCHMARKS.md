# UltiBench and Curated Real-World Simulator Benchmarks

Goal: compare **Ultisim**, **MuJoCo 4.0.1**, and **NVIDIA Isaac Sim (PhysX 5)** on both **physical similarity to reality (%)** and **wall-clock speed**, using strictly held-out real hardware trajectories plus canonical independent physics-engine stress tests.

## 1. Active in UltiBench v0.1 (`benchmarks/ultibench.py`, 112 held-out tests)

- **MIT Push Planar Friction & Stick-Slip (60 unseen real trials)**
  - Source: https://mcube.mit.edu/push-dataset/ (Yu et al., IROS 2016)
  - Protocol: Friction `(mu_table, mu_pusher)` fit on 20 disjoint train pushes (`s in {0.0, 0.2, 0.4, 0.6, 0.8}`, `rep=0000`), evaluated on 60 completely unseen contact positions (`s in {0.1, 0.3, 0.5, 0.7, 0.9, 1.0}`, `rep=0001..0002`).
  - Metric: SE(2) Motion Similarity (%) combining translation and edge rotation (`R = 45 mm`).
- **Real UR12e + Robotiq 2F-140 Gripper-on-Bolt Dynamics (30 unseen real episodes)**
  - Source: https://huggingface.co/datasets/w3joe/reality-check-dataset (`bolt_to_tray` real hardware episodes)
  - Protocol: Calibrate gripper stop / servo parameters on 15 disjoint train episodes, evaluate open-loop commanded-vs-measured opening trajectories on 30 unseen episodes (MuJoCo runs the actual `rc_engine` `2f140.xml` tendon model).
  - Metric: Normalized trajectory Motion Similarity (%).
- **Static Friction Hold / Zero-Creep Test (12 leaning M24x70 bolt tilts, 60 s idle)**
  - Source: Reality Check real PLA-on-steel observation (`tabletop.py:136`) and canonical Erez-Tassa-Todorov (ICRA 2015) Coulomb friction test.
  - Metric: Static Hold Similarity (%) against `0.00 deg` real drift over 1,200 control steps (`+2` to `+20 deg` past tip-over).
- **Closed-Loop Parallel Linkage + Elastomer Pad Compliance (10 asymmetric edge loads, 5-50 N)**
  - Source: Robotiq 2F-140 fingertip pinch behavior (`2f140.xml:187`) + Gent-Lindley bonded silicone pad continuum compliance.
  - Metric: 50% parallel-pad kinematics similarity + 50% silicone elastomer deformation similarity (kinematics-only reported separately too).

## 2. Downloaded locally, queued for UltiBench v0.2

- **Real Cylindrical and Hexagonal Peg-in-Hole Insertion Contact Dynamics**
  - Source: https://zenodo.org/records/22802802 (`data/real_peg_hex_insertion.zip`, 172 MB, `cylinder_peg` and `hexagon_peg` real episodes).
  - Tests: Tight-clearance concave contact, chamfer guidance, and jamming/wedging prediction.
- **Real Copper Rings 6-Axis Force-Torque Insertion (Franka Panda + ATI Nano25)**
  - Source: https://zenodo.org/records/6364950 (`data/copper_rings_insertion.zip`, 12 MB, 300 real attempts across -3 to +3 mm offsets).
  - Tests: Predicted vs real 6-axis contact wrench `[Fx, Fy, Fz, Mx, My, Mz]` and Cartesian compliance trajectories.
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
