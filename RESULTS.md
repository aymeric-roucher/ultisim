# Results against real recordings

Measured on main **65c5be9** (git tree of `src/` e16c31462179), 28-29 Nov 2026. Later commits are not in these numbers; "vanilla (with solver fixes)" is the legacy per-scene solvers of that commit, track/bughunt fixes included (since deleted except the planar push); "our branch" is the coupled World solver and the other new code. Every fit uses the train split only. Data: `benchmarks/results_full_eval.json`.

Hardware: merged benchmark on Modal, one CPU container per case (8 CPUs, 16 GB, AMD family 25 model 1, no GPU); inside a case every simulator is timed one after the other on the same pinned core. World replay: one Modal container per episode (2 CPUs, 4 GB). Other replay columns and the spread: Apple M4 laptop at load average 12 to 100 (wall times indicative only). The same unit (leaning bolt) gives the same accuracy on laptop and Modal to 1e-10.

## Merged benchmark, full test splits

Test (holdout), lower is better. Gap: minimum contact gap in mm, negative = penetration. Failed: test trials with no finite result. Isaac Sim: pending.

| Case | Simulator | Error | Gap mm | Failed | ms per trial | Isaac |
|---|---|---:|---:|---:|---:|---|
| mit_push (pos_rmse_mm, mm) | vanilla (with solver fixes) | **1.51 (1.44)** | 0.0112 | 0 / 191 | 11.5 | pending |
| mit_push (pos_rmse_mm, mm) | our branch (World) | 1.77 (1.34) | 0.000457 | 0 / 191 | 2.9e+03 | pending |
| mit_push (pos_rmse_mm, mm) | MuJoCo default | 2.04 (1.74) | -0.999 | 0 / 191 | 10.2 | pending |
| mit_push (pos_rmse_mm, mm) | MuJoCo tuned | 2.04 (1.74) | -0.999 | 0 / 191 | 10.6 | pending |
| copper_rings (pos_rmse_mm, mm) | vanilla (with solver fixes) | 1.36 (2.36) | 0.497 | 0 / 120 | 0.107 | pending |
| copper_rings (pos_rmse_mm, mm) | our branch (World) | **1.11 (1.8)** | 0.00018 | 0 / 120 | 2.09 | pending |
| copper_rings (pos_rmse_mm, mm) | MuJoCo default | 1.12 (1.42) | -0.582 | 0 / 120 | 30.4 | pending |
| copper_rings (pos_rmse_mm, mm) | MuJoCo tuned | 1.75 (2.32) | -0.387 | 0 / 120 | 97.1 | pending |
| ur12e_gripper (opening_rmse, normalised opening) | vanilla (with solver fixes) | **0.057** | n/a | 0 / 36 | 13.2 | pending |
| ur12e_gripper (opening_rmse, normalised opening) | MuJoCo default | 0.0729 | n/a | 0 / 36 | 74.7 | pending |
| ur12e_gripper (opening_rmse, normalised opening) | MuJoCo tuned | 0.0719 | n/a | 0 / 36 | 122 | pending |
| silicone_biaxial (force_rel_rmse, force RMSE / RMS force) | vanilla (with solver fixes) | **0.182** | n/a | 0 / 15 | 53 | pending |
| silicone_biaxial (force_rel_rmse, force RMSE / RMS force) | MuJoCo default | 1.29 | n/a | 0 / 15 | 35.2 | pending |
| silicone_biaxial (force_rel_rmse, force RMSE / RMS force) | MuJoCo tuned | 1.29 | n/a | 0 / 15 | 36.2 | pending |
| peg_hex_real (pos_err_mm, mm after 10 records (~1 s)) | vanilla (with solver fixes) | 2.6 (2.36) | 0.000281 | 0 / 25 | 19.1 | pending |
| peg_hex_real (pos_err_mm, mm after 10 records (~1 s)) | our branch (World) | 2.59 (2.36) | 1.64e-05 | 0 / 25 | 34.3 | pending |
| peg_hex_real (pos_err_mm, mm after 10 records (~1 s)) | MuJoCo default | 2.51 (2.46) | -2.51 | 0 / 25 | 9.75 | pending |
| peg_hex_real (pos_err_mm, mm after 10 records (~1 s)) | MuJoCo tuned | **1.94 (1.82)** | -1.34 | 0 / 25 | 18.6 | pending |
| leaning_bolt (drift_deg, deg over 60 s, ANALYTIC) | vanilla (with solver fixes) | 0.0503 (0.0867) | 0.435 | 0 / 2 | 56.1 | pending |
| leaning_bolt (drift_deg, deg over 60 s, ANALYTIC) | our branch (World) | **3.46e-06 (2.24e-07)** | 0.012 | 0 / 2 | 1.24e+03 | pending |
| leaning_bolt (drift_deg, deg over 60 s, ANALYTIC) | MuJoCo default | 54.3 (56.4) | -0.363 | 0 / 2 | 407 | pending |
| leaning_bolt (drift_deg, deg over 60 s, ANALYTIC) | MuJoCo tuned | 0.126 (2.25e-10) | -0.00246 | 0 / 2 | 2.03e+03 | pending |

- MuJoCo wins the hex peg (tuned 1.94 mm against 2.59) and the copper ring holdout (1.42 against 1.80); the copper ring test is a tie (1.114 against 1.116).
- MuJoCo penetrates up to 2.5 mm; ours keep a positive gap everywhere.
- The World is slow on MIT Push: 2.9 s per push against 11.5 ms (vanilla) and 10 ms (MuJoCo). Its friction fit (273 grid points) ran outside the case container, 10 container-hours.
- The vanilla push fit sits on its grid edge at an unphysical table friction of 8.5; both MuJoCo push fits put the pusher friction on the lower edge.
- Leaning bolt: before the solver fixes vanilla scored 0.034 (0.131) deg, an ARTIFACT of dropped Newton steps. After them it still ends 6 % (test), 65 % (holdout) of idle steps unconverged. The World has none.
- No World scene for the UR12e gripper case and the silicone stretch.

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

