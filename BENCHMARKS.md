# UltiBench and Curated Real-World Simulator Benchmarks

Goal: compare **Ultisim**, **MuJoCo 4.0.1**, and **NVIDIA Isaac Sim (PhysX 5)** on both **physical similarity to reality (%)** and **wall-clock speed**, using strictly held-out real hardware trajectories plus canonical independent physics-engine stress tests.

## 1. Active in UltiBench v0.2 (`benchmarks/ultibench.py`, 379 unsubsampled held-out tests)

Selection rule: exclude benchmarks saturated on legacy simulators (`MuJoCo >= 95%`), prioritize low legacy simulator scores first, then keep real-world tasks with strong remaining headroom for Ultisim too.

- **Real MIT Push Planar Friction & Stick-Slip (191 unseen real trials, zero subsampling)**
  - Source: https://mcube.mit.edu/push-dataset/ (Yu et al., IROS 2016)
  - Protocol: Friction `(mu_table, mu_pusher)` fit on 20 disjoint train pushes (`s in {0.0, 0.2, 0.4, 0.6, 0.8}`, `rep=0000`), evaluated on **all 191** unseen `rep=0001` pushes across `s in {0.1, 0.3, 0.5, 0.7, 0.9, 1.0}`.
  - Score: **Ultisim 69.4% (1.8 ms)** vs **MuJoCo 67.4% (4.0 ms)**.
- **Real Franka Copper Ring Insertion (120 hard +/-2..3 mm misaligned trials on unseen slots 2, 3, 4)**
  - Source: https://zenodo.org/records/6364950 (Franka Panda + ATI Nano25 6-axis force-torque)
  - Protocol: Impedance & hole geometry calibrated strictly on `slot 1` (24 diverse attempts), evaluated on **all 120** hard misaligned attempts across unseen physical slots `2, 3, 4` (60% 3D contact trajectory similarity + 40% real ATI Nano25 normal force similarity).
  - Score: **Ultisim 65.4% (0.11 ms)** vs **MuJoCo 64.1% (2.73 ms)**.
- **Real UR12e + Robotiq 2F-140 Gripper-on-Bolt Dynamics (46 unseen real episodes, zero subsampling)**
  - Source: https://huggingface.co/datasets/w3joe/reality-check-dataset (`bolt_to_tray` real hardware episodes)
  - Protocol: Calibrate on first 15 disjoint train episodes, evaluate on **all 46** remaining valid unseen episodes (MuJoCo runs the actual `rc_engine` `2f140.xml` tendon model).
  - Score: **Ultisim 84.1%** vs **MuJoCo 77.6%**.
- **Static Friction Hold / Zero-Creep Test (12 leaning M24x70 bolt tilts, 60 s idle)**
  - Source: Reality Check real PLA-on-steel observation (`tabletop.py:136`) and canonical Erez-Tassa-Todorov (ICRA 2015) Coulomb friction test.
  - Kept because MuJoCo is far from saturated (**57.6%** vs **Ultisim 99.8%**, 17x faster).
- **Closed-Loop Parallel Linkage + Elastomer Pad Compliance (10 asymmetric edge loads, 5-50 N)**
  - Source: Robotiq 2F-140 fingertip pinch behavior (`2f140.xml:187`) + Gent-Lindley bonded silicone pad continuum compliance.
  - Score: **Ultisim 87.9%** vs **MuJoCo 25.3%**.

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
