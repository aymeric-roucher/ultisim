# Ultisim

Variational Rust robotics physics simulator designed to beat MuJoCo on contact accuracy, full-mesh material deformation, static friction stability, closed-loop kinematic linkages, and exact differentiability while running faster than MuJoCo on commodity hardware.

## UltiBench v0.2: Speed vs Accuracy Pareto Frontier and Paired Advantage (347 Real Recordings + 22 `[analytic]` Physics Checks)

### 1. Aggregate Pareto frontier (`fast -> balanced -> accurate -> ultra`)

![UltiBench v0.2: Speed vs Accuracy Pareto Frontier](assets/ultibench_pareto.png)

### 2. Paired per-trial advantage: Ultisim vs MuJoCo 4.0.1

![Ultisim vs MuJoCo 4.0.1: Paired Per-Trial Advantage](assets/ultibench_vs_mujoco_scatter.png)

### 3. Paired per-trial advantage: Ultisim vs Isaac Sim (PhysX 5)

![Ultisim vs Isaac Sim (PhysX 5): Paired Per-Trial Advantage](assets/ultibench_vs_isaac_scatter.png)

See [BENCHMARKS.md](BENCHMARKS.md) for the full curated benchmark list (active, downloaded, and planned external benchmarks) and strict legacy-saturation filtering rules.

### Detailed category breakdown (Ultisim vs MuJoCo 4.0.1)

![Ultisim vs MuJoCo 4.0.1: Wall Duration vs Physical Error by Category](assets/scatter_duration_vs_perf.svg)

Measured on Apple M4 (`benchmarks/ultibench.py`, `benchmarks/compare_vs_mujoco.py`, raw data in `benchmarks/ultibench_results.json` and `benchmarks/results_ultisim_vs_mujoco.json`):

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

## Reality Check cell replay against the real UR12e + 2F-140 (`benchmarks/real_reality_check.py`)

`cargo build --release --bin ultisim_bench && env -u PYTHONPATH .venv/bin/python benchmarks/real_reality_check.py`
writes `benchmarks/results_real_reality_check.json`. Each real episode replays the measured joints and the real gripper
command in ultisim (`src/arm.rs` UR12e kinematics, `src/gripper.rs` exact 2F-140 four-bar loop and identified drive,
`src/replay.rs` friction hold) and in MuJoCo with the organisers' rc_engine cell (stock and tuned). Fitted only on the
episodes of UltiBench v0.2's 25 train recordings (main f796890); test = its test recordings (tray bolt M30 and nut M30
groups). The pads sit 5.67 mm further out per side than the URDF, so the open stop gives Robotiq's 140 mm. The part
identity, pose and table support are estimated from the real trace (the data has no object poses or forces).
`--world` adds the coupled World replay (`replay::replay_episode_world`): kinematic fingers posed by the measured joints
and the drive, elastomer finite-element pads, the real part mesh on the table, the drive stalling on World pad forces.

| Test, 14 episodes (Apple M4 laptop) | Real | ultisim | MuJoCo stock | MuJoCo tuned |
|---|---:|---:|---:|---:|
| Opening RMSE (mm of pad gap) | 0 | **1.53** | 9.84 | 4.57 |
| Stopping width MAE (mm) | 0 | **0.73** | 9.02 | 1.08 |
| Close / open timing MAE (ms) | 0 | **35 / 28** | 225 / 431 | 82 / 161 |
| Grasp held until release (agreement) | all held | 1.00 | 0.92 | 1.00 |


## Spread: predicted outcome distributions, calibrated on train only (`benchmarks/spread.py`)

`cargo build --release --bin ultisim_bench && env -u PYTHONPATH .venv/bin/python benchmarks/spread.py` writes
`benchmarks/results_spread.json` (one file per regime in `benchmarks/results_spread/`, each with its hardware block).
Parameters are fitted separately on every training episode; the set of fits is the between-episode population,
sampled per held-out episode (pushes and ring insertions fork one World snapshot per sample). Measured on the Apple
M4 laptop under load, test splits only:

| Held-out | ultisim spread | point ultisim | point + train residuals | MuJoCo spread |
|---|---:|---:|---:|---:|
| Copper rings seated, Brier (225 attempts; base rate 0.242) | **0.115** | 0.164 | n/a | not run |
| Copper rings depth, 50 / 90 % coverage | 0.18 / 0.39 | 0 / 0 | 0.32 / 0.83 | not run |
| MIT Push final x, 50 / 90 % coverage (191) | 0.27 / 0.37 | 0 / 0 | 0.56 / 0.88 | 0.09 / 0.12 |
| UR12e stop width, 50 / 90 % coverage (12 grasps) | 0.17 / 0.75 | 0 / 0 | 0.17 / 0.17 | 0 / 0 |
| UR12e close timing, 50 / 90 % coverage | 0.58 / 0.92 | 0 / 0 | 0.50 / 0.92 | 0 / 0.08 |

These numbers come from the track/spread code (before the 140 mm pad position and the continuous pocket distance
fields); they were not re-run on our branch.

## Throughput for data generation (`src/batch.rs`, `render/`, `benchmarks/results_throughput.json`)

Hardware: laptop, Apple M4 (4 performance + 6 efficiency cores, 10-core GPU, 24 GB, macOS 26.5), all 10
threads, shared with other sessions. The load average was 20 to 90 during the run (logged next to every section in
the results file), so laptop wall times are noisy and only ratios measured inside one interleaved run are
trusted. Headline speed comes from the exclusive Modal A10G pass (`benchmarks/modal_job.toml`, results in
`benchmarks/results_throughput_a10g.json` once the runner has run it); the two hardware blocks are never mixed in
one ratio. Reproduce with `benchmarks/run_throughput.py`.

- **Persistent thread pool** (`batch::Pool`): workers live as long as the batch; a worker panic is re-raised in
  the caller. Bare dispatch of 10 empty jobs: 16 us minimum and 106 us of CPU with the pool, against 74 us and
  307 us when threads are spawned per step. Closed loop (one dispatch per 50 ms step) against open loop on the
  leaning bolt, CPU time (load-proof): 1.21x with the pool vs 1.52x spawning at 64 environments, 1.07x vs 1.09x
  at 4096. Wall-time ratios at load 50 swing both ways (spawned threads get fresh scheduler priority), so they
  are recorded but not used. Results stay bitwise identical.
- **World environments in the batch** (`batch::WorldBatch`): each environment is a `WorldState` (positions,
  velocities, time, step size, barrier stiffness, friction anchors, kinematic targets, stats); the scene's
  static data is shared. Bitwise equal to advancing each World alone, with exact fork and restore. State per
  environment: 524 bytes (leaning bolt), 887 bytes (bolt in hole), constant in N. Up to 11x the one-thread
  serial rate at 64 environments (leaning bolt, 42 k control steps/s). Gap: the World fails
  (LineSearchFailed at dt_min) on 5 of 24 bolt-in-hole starts jittered by 1.5 mm, serial too, so the batch tests
  and the loop use starts that run.
- **Arm posed by ultisim** (`arm::arm_body_poses`): all 11 rigid arm bodies, base_link_inertia to the gripper
  base, match MuJoCo to 9e-16 m on 20 random joint vectors (unit test), and the renderer's poses match the baked
  MuJoCo poses to 5e-5 mm over all 68 frames (`ultisim_render check_arm`; the bake rounds to 1e-7). Gripper
  linkage bodies follow the gripper base with their baked relative pose (gripper.rs is not wired to them).
- **One loop for physics and cameras** (`ultisim_render loop`): World batch on the pool, arm kinematics, 3
  cameras at 640x360 with RGB + depth read back every 50 ms. 64 environments: 408 images/s with shadows and
  547 without (leaning bolt), 347 and 491 (bolt in hole); rendering is about 95% of the time. rc_engine's own
  `env.step` with its 3 cameras at 640x360: 46 images/s for one environment (MuJoCo physics alone: 478 control
  steps/s). Not like for like on physics: rc_engine steps the whole model with arm dynamics, ultisim steps one
  part per environment with the arm prescribed.
- **Lights and shadows**: the renderer now uses MuJoCo's lights (headlight, scene lights, Blinn specular with
  MuJoCo's shininess) and one shadow map per shadow-casting light per environment, the box starting at the light
  position like MuJoCo's directional lights. Mean absolute error at 640x360 over 18 images (6 frames x 3
  cameras), in grey levels:

| shading | vs MuJoCo | vs real frames (MuJoCo vs real: 50.8) |
| --- | --- | --- |
| legacy two-light shade | 17.0 | 56.8 |
| MuJoCo lights, no shadows | 8.3 | 49.9 |
| MuJoCo lights, shadows 1024 / 2048 / 4096 px | 6.9 / 6.9 / 6.8 | 51.8 / 51.9 / 51.9 |

  Shadows bring ultisim closer to MuJoCo and slightly further from the real frames (the real cell is lit by
  diffuse room light, not one hard key light). The table keeps one mean colour where MuJoCo samples its wood
  texture, the main remaining difference.

Ablation (speedup against the unoptimised reference in the same interleaved run, accuracy cost against it):

| optimisation | speedup | accuracy cost |
| --- | --- | --- |
| threads, dynamic chunks, SoA (leaning bolt, 256 envs) | 5.7x | none, bitwise |
| persistent pool vs spawn per step | 1.26x less CPU at 64 envs; wall not resolvable at load 50 | none, bitwise |
| open loop (whole episode in one dispatch) | 1.3x over closed loop | no per-step actions |
| Newton iterations cut to a third | 1.1x (leaning), 1.8x (hole) | not bitwise; hole offset 0.083 -> 0.038 mm, creep 0.023 -> 0.024 deg |
| WorldBatch vs serial Worlds (64 envs) | 11x (leaning), 6.9x (hole) | none, bitwise |
| indexed meshes + one pass per atlas (renderer) | 8x (previous run) | 0.0004 grey levels |
| shadow maps on (loop, 64 envs) | 0.75x (leaning), 0.71x (hole) | MAE vs MuJoCo 8.3 -> 6.9, vs real 49.9 -> 51.9 |
| MuJoCo lights instead of legacy shade | no measurable cost | MAE vs MuJoCo 17.0 -> 8.3, vs real 56.8 -> 49.9 |
| 5 mm decimation | 1.8x (previous run) | MAE vs MuJoCo 6.9 -> 12.0 |

## Fidelity to the real camera frames (`benchmarks/real_fidelity.py`, `benchmarks/results_real_fidelity.json`)

Goal: images close to the REAL camera frames (closeness to MuJoCo does not count). Split: the shared split
`capture/eval_frames/manifest.json` (written by `benchmarks/eval_frames.py`; held out when episode < 59 and
episode % 4 == 1). Tuning used 25 train frames (one per third train episode), and the scores are on all 45
held-out frames, 3 cameras each, at 640x360. Metrics: mean absolute error (MAE, grey levels), SSIM on luma,
and blurred-gradient error (luma blurred with sigma 2, mean |gradient| difference). Laptop: Apple M4, load
average 4 to 22 during the run. Images per second are for one `dump` process including start-up, so they are
indicative only.

| config (held-out) | MAE | SSIM | gradient error | images/s |
| --- | --- | --- | --- | --- |
| MuJoCo as rc_engine renders it | 52.3 | 0.371 | 2.96 | |
| ultisim, previous default (MuJoCo lights, shadows) | 53.0 | 0.451 | 3.12 | 205 |
| all levers on | 42.6 | 0.488 | 2.86 | 128 |
| all levers, minus photoreal's calibrated side cameras | 43.3 | 0.480 | 2.89 | 80 |
| all levers, minus the real tabletop texture | 40.9 | 0.511 | 2.89 | 166 |
| all levers, minus fitted light intensities | 43.9 | 0.481 | 2.82 | 144 |
| all levers, minus fitted camera response | 50.5 | 0.433 | 3.44 | 140 |
| all levers, minus shadows | 42.6 | 0.487 | 2.86 | 143 |
| all levers, minus 2x2 supersampling | 42.7 | 0.484 | 2.86 | 247 |
| **selected on train (new default)** | **41.0** | **0.506** | **2.88** | 334 |

The selected config keeps a lever only when removing it raises the train error by more than 0.1 levels. It
uses calibrated side cameras, fitted light intensities and a fitted camera response, with no table texture,
no shadows and no supersampling. It beats MuJoCo on held-out frames by 11.3 grey levels, by 0.135 in SSIM and
slightly on the gradient error. It is now the default: `benchmarks/real_fit.json` is applied by
`export_render_scene.py` (`--no-real-fit` turns it off), and shadow maps are off by default.

Limits, seen on the contact sheets:
- The win is partly a move toward the mean. The fit sets the key and fill lights to zero and keeps ambient and
  headlight.
- The wrist response hits its bounds (black level 0.08, saturation 1.6), so wrist images are flatter and greyer
  than real.
- The real tabletop (photoreal's back-projected texture) adds the right structure (gradient error 2.86 against
  2.89 without it) but raises MAE. Its colours are camera display values, not albedo, and fixture-coloured
  texels are dropped, which leaves holes.
- The real frames contain people, hands and cables that neither renderer has; the Huber loss limits their pull
  on the fit.

## Compatibility with photoreal (`/Users/aymeric/Documents/Code/DAVE/photoreal`, read only)

- Same world frame: MuJoCo world, z up, metres, table top at z = 0, quaternions (w, x, y, z), UR base at
  z = 0.187. Same body, geom and camera names (both come from rc_engine).
- Unit test `photoreal_scene_export_agrees_with_ultisim` checks four things:
  - photoreal's `web/assets/scene` export loads with our reader (`render/src/lib.rs`, `photoreal` module);
  - it has 54 geoms and the cameras left, right and wrist;
  - its right camera matches the rc_engine pose;
  - ultisim's arm kinematics at the joint state of its first real replay frame match its MuJoCo body poses within
    2e-5 m.
- ultisim episodes in photoreal's `states*.json` format: `ULTISIM_STATES_OUT=<file> ultisim_render loop ...`
  writes environment 0 for photoreal's `moving` body list, matched by name. Its viewer loads states from its own
  `web/assets/scene` folder, so playing the file means copying it there; that is photoreal's call.
- Camera response: the fit starts from photoreal's colour stage (`web/src/camera_model.js`: gain, saturation,
  black) and uses the same formula on linear light. It is refitted on real train frames because photoreal's
  numbers were fitted against its own path tracer.
- Side cameras: from photoreal's `corrections.json` (silhouette fit). The wrist mount stays the organisers', as
  photoreal recommends.
- Gaps:
  - Geometry is still read from our own bake of the rc_engine model, not from photoreal's `meshes.bin`. Both come
    from the same MuJoCo model, so the shapes are identical, but its materials (physically based, textures) are
    not used.
  - Shared formats agreed with the photoreal session (format_version, names as keys, `measured/cameras.json`,
    `lights.json`, `camera_model.json`) will be adopted as they land.

## Roadmap toward full Tier 2 and Tier 3

- **Tier 2:** Full articulated UR12e Featherstone kinematics coupled monolithically to ABD/FEM, GPU compute (`wgpu` / CUDA) Matrix-Free Multigrid Newton, quadratic (`P2`) / mixed (`u-p`) locking-free FEM, Python bindings (`PyO3`), and zero-copy ray-traced rendering.
- **Tier 3:** Isogeometric NURBS contact, coupled Moving Least Squares Material Point Method (MLS-MPM) for fluids/fracture, learned Newton preconditioners with exact variational residual checks, and harmonic-drive electromechanical + optical tactile co-simulation.
