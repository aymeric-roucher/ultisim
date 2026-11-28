# UltiBench: ultisim vs MuJoCo 4.0.1 against real ground truth

Every simulator is fitted on the train split only, MuJoCo is reported both with its defaults and tuned on the
same train split, both simulators get the same geometry, and standoff is reported next to penetration.

## Results (`benchmarks/ultibench.py`, Apple M4, numbers copied from `benchmarks/ultibench_results.md`)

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

Speeds were measured with the five cases running in parallel next to other jobs, so they are indicative only.

### Which ultisim wins survive fair tuning

- Survive: `ur12e_gripper` (but it compares an actuator model against a linkage model, see the case notes);
  `copper_rings` on position RMSE (0.91 vs 1.12 mm); `mit_push` on median error (1.31 vs 1.67 mm) and the UltiBench
  similarity score (68.6 vs 67.2 %); `leaning_bolt` on the test angles (0.034 vs 0.126 deg); zero penetration
  everywhere (ultisim's gaps are positive standoffs of 0.14 to 0.69 mm instead).
- Do not survive: `mit_push` RMSE (4.54 vs 2.04 mm): ultisim fails on 4 of 191 pushes by 25 to 40 mm, all
  steep pushes (push angle |t| >= 1.1 rad, or face i=1), which MuJoCo handles. `peg_hex_real`: tuned MuJoCo is
  better on position (1.94 vs 2.60 mm) and contact force (2.98 vs 3.69 N); only orientation favours ultisim
  (0.46 vs 1.01 deg); MuJoCo reaches ultisim's train accuracy at 15x ultisim's speed. `copper_rings` on the
  fitted objective (similarity 69.9 vs 65.9 %) and normal force (1.80 vs 2.25 N), where tuned MuJoCo wins.
  `leaning_bolt` holdout angles: tuned MuJoCo (noslip, 0.5 ms, stiff solref) holds at zero drift, ultisim
  drifts 0.13 deg.
- Fitted values on a grid edge (recorded in `fitted`): MuJoCo's pusher friction goes to the lowest value
  (0.005 or below) on `mit_push`; on `copper_rings` both simulators hit the stiffest lateral impedance and the
  highest friction, and MuJoCo the smallest hole radius. Those optima may lie outside the grids.
- Versus UltiBench v0.2 (single untuned MuJoCo configuration, 3x4 friction grid, MuJoCo pusher friction combined
  by max with the table's, a different hole and bolt geometry for MuJoCo, analytic pinch): the v0.2 headline
  margins on bolt creep and pinch are gone or not measurements.

## How UltiBench is run

One command reproduces every number below (about 30 min on an Apple M4, cases run in parallel processes):

```bash
cargo build --release --bin ultisim_bench
env -u PYTHONPATH .venv/bin/python benchmarks/ultibench.py   # writes benchmarks/ultibench_results.{json,md}
```

- Splits are fixed in `benchmarks/ultibench_splits.json` (made once with `--make-splits`, seed 0, never rewritten).
  Every simulator fits only on `train`; `test` and `holdout` are scored once at the end.
- Three columns per case. **MuJoCo default**: MuJoCo 4.0.1's own solver defaults (timestep 2 ms, Euler,
  pyramidal cone, impratio 1, no noslip, solref 0.02 1, solimp 0.9 0.95 0.001, condim 3) with the physical
  parameters (friction, impedance, hole size) fitted on train by the same search ultisim gets. **MuJoCo tuned**:
  the solver settings (timestep, integrator, cone, impratio, noslip iterations, solref, solimp, condim) and the
  physical parameters tuned together on train by coordinate descent. **ultisim**: its default solver settings,
  physical parameters fitted on train by the same search.
- The friction search is a 13-point log grid from 0.02 to 3.0 per coefficient, refined twice around the optimum;
  whether the optimum sits on the coarse grid's edge is recorded in `fitted.on_boundary`.
- Same geometry on both sides: bolt = the cell's hex head prism + shank collider; copper-ring hole = the same
  chamfered bore (48 convex sectors in MuJoCo, offset by the probe sphere's radius); peg = the dataset's own
  socket and tool meshes in MuJoCo, sampled points and an analytic hex pocket in ultisim (see gaps).
- Standoff is reported next to penetration: `min_gap_mm` (negative = penetration), `median_contact_gap_mm`
  (resting gap while pushing), `rest_gap_*_mm` (resting gap to each surface at the end).
- Speed is compared only on the same scene: the speed table takes the fastest MuJoCo setting the tuner tried
  whose train score is at least as good as ultisim's.
- `--ultisim-options '{"key": value}'` forwards options to the ultisim binary as `key=value`; each mode applies
  the keys it knows (`profile`, `d_hat`, `kappa`, `newton_iters`, `eps_v` where supported) and panics on any
  other key, so an ablation never runs with an option silently ignored. Other tracks register cases by adding a
  module with `CASES` (and `SPLIT_MAKERS`) to `CASE_MODULES` in `benchmarks/ultibench.py`.

## Cases

| Case | Ground truth | Train | Test | Holdout |
|---|---|---|---|---|
| `mit_push` | real (MIT Push rect1 plywood) | 40 pushes, rep 0, s in {0,.2,.4,.6,.8} | all 191 valid rep 1 pushes, s in {.1,...,1} | 40 rep 2 pushes, test s values |
| `copper_rings` | real (Franka + ATI Nano25) | 24 slot 1 attempts | 120 hard (+-2, +-3 mm) attempts, slots 2-4 | 72 +-1 mm attempts, slots 2-4 |
| `peg_hex_real` | real (arm + hex peg + F/T) | 8 episodes of the pack's hexagon sysid split | test_25k episodes 0-24 | test_25k episodes 25-49 |
| `ur12e_gripper` | real (UR12e + 2F-140) | first 15 valid bolt_to_tray episodes | the other 46 | none |
| `leaning_bolt` | analytic (Coulomb static equilibrium) | +8 deg past tip-over | +3, +20 deg | +5, +14 deg |

Notes per case:
- `peg_hex_real` (new, https://zenodo.org/records/22802802, arXiv 2509.12151): the arm is admittance controlled,
  so the tool moves as a damper under the commanded wrench (`F_cmd = c v`, c = 927 N s/m and 13.0 N m s/rad,
  least squares on the contact-free calibration split `cylinder_peg/sysid_no_con_10k`, gravity compensated).
  Both simulators replay 10-record open-loop windows from each recorded state under the recorded commanded
  wrench and are scored on the tool pose 10 records later and on the contact force against the measured F/T
  force. Dataset finding: the pack's `timestep` column says 100 Hz but `q[t+1] - q[t] = 0.098 s x qvel`
  (correlation 0.99), so records are about 10 Hz; positions are trusted. Recorded poses sit up to 0.5 mm inside
  the MuJoCo socket meshes; ultisim cannot start inside its barrier, so each start pose is projected out by a
  small rigid move (reported: `max_start_shift_mm`, `max_start_turn_deg`).
- `copper_rings` (UltiBench v0.2 protocol): no ring or slot CAD is published, so the ring is a point under
  fitted Cartesian impedance in a fitted chamfered hole. Each slot's hole centre comes from its 0-offset attempts
  (geometric calibration only, never scored). Offsets 0 and +-1 mm insert; +-2 and +-3 mm stall 4 to 6 mm high
  (median depths per slot measured from the data).
- `ur12e_gripper`: NOT a like-for-like physics comparison. The ultisim side is a fitted 5-parameter rate-limited
  actuator model; MuJoCo runs the cell's 2f140.xml tendon linkage with a fitted part-stop opening. "MuJoCo
  default" here is the cell's XML settings. The cell track replaces this with real-episode replay cases.
- `leaning_bolt`: analytic truth, not a measurement. With mu 1.2 (the cell's PART_FRICTION) a static equilibrium
  exists at every tested lean, so the exact answer is zero drift.

## Relabelled: unit tests, not comparisons against reality

These stay in `cargo test --release` (`tests/physics_suite.rs`) and are not in the UltiBench table:
- Robotiq 2F-140 edge pinch: the pad tilt is held by a hard constraint and the compression reference is an
  analytic formula; UltiBench v0.2 scored MuJoCo's deformation term as zero by construction (rigid pad), so the
  v0.2 "87.9% vs 25.3%" was not a measurement.
- Zero slip in the pinch, chamfer / hex pocket descent, adjoint vs finite differences: unit tests.
- Coupled ABD + FEM micro-scene throughput: one body and one pad; it was compared with MuJoCo's full cell, a
  different scene. Same-scene speed is in the speed table above.

## Datasets inspected

- MIT Push rect1 (https://mcube.mit.edu/push-dataset/): all a=0, v=20; 35,130 pushes, 352 per rep.
- Copper rings (https://zenodo.org/records/6364950): 300 attempts, 4 slots x 13 offsets, pose + reference pose
  + raw and tool-frame F/T; no geometry, no success label (depth separates success from stall).
- Real peg pack (https://zenodo.org/records/22802802): cylinder, hexagon and square pegs, MuJoCo abstract and
  full-robot models per split; episodes are pickled dicts (loaded with a whitelist unpickler).
- ContactBench Isaac (https://huggingface.co/datasets/EXOKERN/contactbench-forge-peginsert-v0.1.1): Isaac Lab
  simulation, not reality; usable only as a cross-simulator reference.
- IndustRealKit (https://github.com/NVlabs/industrealkit): CAD with real print clearances, no trajectories.

## External canonical benchmarks to integrate next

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
