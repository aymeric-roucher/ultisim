# Results against real recordings

## UltiBench, full test splits (`benchmarks/ultibench_results_modal.json`, 29 Nov 2026)

ultisim and MuJoCo 4.0.1: main **c6c66e0**, one Modal CPU-only container (32 CPUs reserved, AMD family 25 model 1, no GPU), fits contended, every latency measured alone on one pinned core. Isaac Sim 6.2: `benchmarks/ultibench_isaac_part.json`, one Modal A10G container (8 CPUs), six cases on 6e58db5 with two tuning rounds, the gripper case rerun on 997efc4 with one. All fits on train only. Full tables: `benchmarks/ultibench_results_modal.md`; charts: `assets/ultibench_*.png`.

Test error (holdout in parentheses), lower is better, best test value in bold. "n/a": no coupled-solver scene for the case.

| Case | ultisim, default solvers | ultisim, coupled solver (World) | MuJoCo default | MuJoCo tuned | Isaac default | Isaac tuned |
|---|---:|---:|---:|---:|---:|---:|
| mit_push (mm) | **1.51** (1.44) | **1.5** (1.35) | 2.04 (1.74) | 2.04 (1.74) | 1.94 (1.76) | 1.88 (13.7) |
| copper_rings (mm) | 1.11 (1.8) | 1.11 (1.8) | 1.12 (1.42) | 1.75 (2.32) | 1.1 (1.21) | **0.977** (2.04) |
| ur12e_gripper (normalised opening) | **0.016** (0.019) | n/a | 0.0494 (0.0526) | 0.0501 (0.0532) | 0.0487 (0.0519) | 0.0486 (0.0518) |
| silicone_biaxial (force RMSE / RMS force) | **0.182** | n/a | 1.29 | 1.29 | 0.255 | 0.261 |
| peg_hex_real (mm) | 2.14 (1.97) | 2.14 (1.97) | 2.51 (2.46) | 1.94 (1.82) | **1.87** (1.64) | **1.87** (1.64) |
| leaning_bolt (deg over 60 s) | **3.46e-06** (2.24e-07) | **3.46e-06** (2.24e-07) | 54.3 (56.4) | 0.126 (2.25e-10) | 0.00568 (1.95e-05) | 0.00666 (9.34e-07) |

Median milliseconds per test trial, one pinned core (Isaac: one Kit server on the A10G host):

| Case | ultisim, default solvers | ultisim, coupled solver (World) | MuJoCo default | MuJoCo tuned | Isaac default | Isaac tuned |
|---|---:|---:|---:|---:|---:|---:|
| mit_push | 10.6 | 1.47e+03 | 9.28 | 9.84 | 136 | 431 |
| copper_rings | 1.7 | 1.71 | 29.1 | 97.1 | 351 | 1.56e+03 |
| ur12e_gripper | 13.1 | n/a | 75.3 | 110 | 2.16e+03 | 7.85e+03 |
| silicone_biaxial | 51.8 | n/a | 34.7 | 37.1 | 17.5 | 53.3 |
| peg_hex_real | 1.23e+03 | 1.25e+03 | 476 | 836 | 251 | 250 |
| leaning_bolt | 160 | 161 | 407 | 1.97e+03 | 6.97e+03 | 1.39e+04 |

- ultisim has the lowest test error on the push, the gripper, the silicone stretch and the leaning bolt (analytic truth). Isaac Sim is lowest on the hex peg (1.87 mm against our 2.14) and, tuned, on the copper ring test (0.977 against 1.11), where its holdout is worse than ours (2.04 against 1.80).
- The coupled solver now matches the default push solver in accuracy (1.50 against 1.51 mm) but is about 140 times slower (1.47 s against 10.6 ms per push). Its friction fit needed 68 minutes on 32 cores: 15 of the 273 grid points (the last dispatched, so presumably the highest table frictions) took 35 to 45 minutes each for 40 pushes, a solver defect to investigate.
- Hex peg: driving the peg at the controlled point instead of its centre of mass brought us from 2.60 to 2.14 mm; tuned MuJoCo (1.94, penetrating up to 1.3 mm) and Isaac (1.87) are still ahead. Our peg trials take 1.23 s each in this run against 19 to 34 ms in the 65c5be9 run: a slowdown to investigate.
- Copper ring holdout: MuJoCo default (1.42) and Isaac default (1.21) beat ours (1.80).
- Gripper: the case now covers the three Reality Check tasks with the part width given to every simulator (kit value for the tray bolt and nut, real stall for the undocumented fixture bolt and small parts); test = nuts, fixture bolts, small tray parts, holdout = 31 policy-rollout recordings. On the push holdout, Isaac tuned scores 13.7 mm: its tuned setting does not transfer.
- Batched pushes on 8 pinned cores: ultisim default 133,600 control steps per second, MuJoCo 158,800, coupled solver 539. GPU, 1024 free boxes: mujoco-warp 3.17 million steps per second, Isaac PhysX 233,700.

The sections below were measured earlier, on main 65c5be9 (`benchmarks/results_full_eval.json`), and are not refreshed by this run.

## Real UR12e + 2F-140 replay (`benchmarks/real_reality_check.py`)

Split: main's 25 / 36 recordings, giving 21 train / 14 test / 24 holdout episodes. Same pad geometry for all but MuJoCo stock. Cells: test (holdout).

| | our branch: fitted-drive gripper | vanilla: 8-DOF gripper, one fitted stop | vanilla: 8-DOF gripper, stop from part width | our branch: World, FEM pads | MuJoCo stock | MuJoCo tuned |
|---|---:|---:|---:|---:|---:|---:|
| Opening RMSE, mm | 1.53 (1.69) | 8.79 (6.4) | 2.29 (2.96) | 2.03 (1.85) | 9.84 (9.26) | 4.57 (7) |
| Stop width MAE, mm | 0.725 (0.865) | 15.8 (7.69) | 1.05 (0.851) | 2.42 (1.66) | 9.02 (8.6) | 1.08 (3.66) |
| Close timing MAE, ms | 35.1 (63.9) | 242 (129) | 46.9 (70) | 47 (87.9) | 225 (243) | 82.4 (197) |
| Open timing MAE, ms | 27.5 (28) | 3.27e+03 (1.54e+03) | 963 (297) | 66 (38.4) | 431 (501) | 161 (472) |
| Grasp held, agreement | 1 (1) | 1 (1) | 1 (1) | 1 (1) | 0.917 (0.826) | 1 (0.913) |
| Episodes with no result | 0 (0) | 0 (0) | 0 (0) | 3 / 14 (6 / 24) | 0 (0) | 0 (0) |

- The fitted-drive gripper is best on every row but one (holdout stop width, 8-DOF with the part width).
- The World replay fails on 9 of 38 episodes (Newton not converged at the minimum step in 8, part overlapping a pad at its estimated pose in 1). Its numbers cover only the completed episodes, where the fitted-drive gripper scores 1.56 (1.63) mm RMSE. Pad modulus: 3 and 10 MPa fail 5 of 6 train episodes, so the fit is the grid top, 30 MPa.

## Outcome spread (`benchmarks/spread.py`), test splits

| | sampled spread | point + train residuals | MuJoCo spread |
|---|---:|---:|---:|
| Copper rings seated, Brier (base rate 0.242; point 0.164) | 0.115 | n/a | not run |
| Copper rings depth, 50 / 90 % coverage | 0.18 / 0.39 | 0.32 / 0.83 | not run |
| MIT Push final x | 0.27 / 0.37 | 0.56 / 0.88 | 0.09 / 0.12 |
| UR12e stop width | 0.17 / 0.75 | 0.17 / 0.17 | 0.00 / 0.00 |
| UR12e close timing | 0.58 / 0.92 | 0.50 / 0.92 | 0.08 / 0.17 |

Unchanged to two digits by the pad and pocket fixes. The sampled intervals are too narrow; point plus train residuals is better calibrated.

## Modal cost

Measured from the container times saved with the results: about 3.5 dollars (merged cases and parity 1.2, World replay 1.0, World push fit 1.3). Not measured: one merged run lost in the network outage (at most 1.6) and three push-fit launches cut by connection losses (at most 7.2 if all 56 containers were busy for all 61 minutes; the final fit needed 10 container-hours in total, so about 1.3 is more likely). Best estimate 6 to 7 dollars, upper bound 12.3 dollars, budget 20. No GPU was used. The Modal billing page is the authority.

