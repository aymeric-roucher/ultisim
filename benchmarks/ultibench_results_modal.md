Hardware: CPU-only run, unknown {'vendor_id': 'AuthenticAMD', 'cpu family': '25', 'model': '1', 'model name': 'unknown', 'stepping': 'unknown', 'cpu MHz': '3089.423'} (48 usable of 48 logical CPUs), GPU None, Linux 4.19.0-gvisor, MuJoCo 4.0.1, CPU pinning True.

Isaac and GPU batches: A10G container, unknown {'vendor_id': 'GenuineIntel', 'cpu family': '6', 'model': '106', 'model name': 'unknown', 'stepping': 'unknown', 'cpu MHz': '3300.000'}, GPU NVIDIA A10, 23028 MiB, 620.70.06, 8 cores reserved, separate host.

Startup: ultisim:default_process_ms 2.8, ultisim:world_process_ms 3.43, mujoco_python_import_ms 266, ultisim_cargo_build_s 18.8, isaac_kit_boot_s 30.6

Test split value (holdout in parentheses); lower is better. Latency: median per-trial wall time on the test split, exclusive, one pinned core.

### mit_push: pos_rmse_mm [mm]

MIT Push rect1 plywood, real ABB pushes (https://mcube.mit.edu/push-dataset/)

| Simulator | pos_rmse_mm | pos_median_mm | yaw_rmse_deg | similarity_pct | min_gap_mm | median_contact_gap_mm | latency ms | ctrl_steps_per_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ultisim:default | 1.51 (1.44) | 1.25 | 1.77 | 71.8 | 0.0112 | 0.0154 | 10.6 | 20,520 |
| ultisim:world | 1.5 (1.35) | 1.23 | 1.73 | 72.1 | 0.0005 | 0.00274 | 1.47e+03 | 166 |
| mujoco_default | 2.04 (1.74) | 1.67 | 1.88 | 67.2 | -0.999 | -0.302 | 9.28 | 26,141 |
| mujoco_tuned | 2.04 (1.74) | 1.67 | 1.87 | 67.2 | -0.999 | -0.358 | 9.84 | 24,112 |
| isaac_default | 1.94 (1.76) | 1.37 | 1.56 | 69.5 | -0.00341 | -0.000835 | 136 | 1.76e+03 |
| isaac_tuned | 1.88 (13.7) | 1.29 | 1.55 | 70.2 | -0.000525 | 7.55e-05 | 431 | 558 |

### copper_rings: pos_rmse_mm [mm]

real Franka + ATI Nano25 copper ring insertion (https://zenodo.org/records/6364950)

| Simulator | pos_rmse_mm | fz_rmse_N | similarity_pct | min_gap_mm | latency ms | ctrl_steps_per_s |
|---|---:|---:|---:|---:|---:|---:|
| ultisim:default | 1.11 (1.8) | 2.07 | 68 | 0.00018 | 1.7 | 68,621 |
| ultisim:world | 1.11 (1.8) | 2.07 | 68 | 0.00018 | 1.71 | 68,515 |
| mujoco_default | 1.12 (1.42) | 2.18 | 67 | -0.582 | 29.1 | 4.92e+03 |
| mujoco_tuned | 1.75 (2.32) | 1.8 | 69.9 | -0.387 | 97.1 | 1.31e+03 |
| isaac_default | 1.1 (1.21) | 2.13 | 67.4 | nan | 351 | 391 |
| isaac_tuned | 0.977 (2.04) | 2.27 | 65.5 | nan | 1.56e+03 | 88 |

### ur12e_gripper: opening_rmse [normalised opening]

real UR12e + Robotiq 2F-140, the three Reality Check tasks (https://huggingface.co/datasets/w3joe/reality-check-dataset)

| Simulator | opening_rmse | similarity_pct | rmse_tray_bolt | rmse_nut | rmse_fixture_bolt | rmse_tray_small_part | latency ms | ctrl_steps_per_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ultisim:default | 0.016 (0.019) | 94.8 | nan | 0.0188 | 0.0161 | 0.00968 | 13.1 | 18,696 |
| ultisim:world | no World scene for this case |
| mujoco_default | 0.0494 (0.0526) | 83.9 | nan | 0.058 | 0.0465 | 0.037 | 75.3 | 3.04e+03 |
| mujoco_tuned | 0.0501 (0.0532) | 83.7 | nan | 0.0591 | 0.0472 | 0.0368 | 110 | 2.16e+03 |
| isaac_default | 0.0487 (0.0519) | 84.2 | nan | 0.0572 | 0.046 | 0.0358 | 2.16e+03 | 112 |
| isaac_tuned | 0.0486 (0.0518) | 84.2 | nan | 0.0571 | 0.0459 | 0.0358 | 7.85e+03 | 31 |

### silicone_biaxial: force_rel_rmse [force RMSE / RMS force]

real silicone biaxial stretch, 5 materials (https://zenodo.org/records/15187640)

| Simulator | force_rel_rmse | similarity_pct | n_diverged | latency ms | points_per_s |
|---|---:|---:|---:|---:|---:|
| ultisim:default | 0.182 | 81.8 | 0 | 51.8 | 310 |
| ultisim:world | no World scene for this case |
| mujoco_default | 1.29 | 34.7 | 0 | 34.7 | 456 |
| mujoco_tuned | 1.29 | 34.8 | 0 | 37.1 | 430 |
| isaac_default | 0.255 | 74.5 | 0 | 17.5 | 803 |
| isaac_tuned | 0.261 | 73.9 | 0 | 53.3 | 303 |

### peg_hex_real: pos_err_mm [mm after 10 records (~1 s)]

real arm, hex peg into hex socket, 0.88 mm clearance (https://zenodo.org/records/22802802)

| Simulator | pos_err_mm | rot_err_deg | force_rmse_N | force_rmse_contact_N | min_gap_mm | max_start_shift_mm | latency ms | window_steps_per_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ultisim:default | 2.14 (1.97) | 0.337 | 3 | 3.54 | 1.69e-05 | 0.436 | 1.23e+03 | 402 |
| ultisim:world | 2.14 (1.97) | 0.337 | 3 | 3.54 | 1.69e-05 | 0.436 | 1.25e+03 | 403 |
| mujoco_default | 2.51 (2.46) | 1.18 | 3.03 | 3.6 | -2.51 | 0 | 476 | 1.09e+03 |
| mujoco_tuned | 1.94 (1.82) | 1.01 | 2.55 | 2.98 | -1.34 | 0 | 836 | 605 |
| isaac_default | 1.87 (1.64) | 0.988 | 2.6 | 3.01 | nan | 0 | 251 | 39.8 |
| isaac_tuned | 1.87 (1.64) | 0.989 | 2.62 | 3.04 | nan | 0 | 250 | 39.9 |

### leaning_bolt (ANALYTIC truth, not measured): drift_deg [deg over 60 s]

ANALYTIC: Coulomb static equilibrium of the cell's M24x70 PLA bolt (mu 1.2) leaning on the fixture

| Simulator | drift_deg | tip_slide_mm | min_gap_mm | rest_gap_table_mm | rest_gap_wall_mm | latency ms | sim_s_per_wall_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| ultisim:default | 3.46e-06 (2.24e-07) | 5.96e-06 | 0.012 | 0.0138 | 0.0159 | 160 | 375 |
| ultisim:world | 3.46e-06 (2.24e-07) | 5.96e-06 | 0.012 | 0.0138 | 0.0159 | 161 | 372 |
| mujoco_default | 54.3 (56.4) | 63.8 | -0.363 | -0.254 | -1.11e-08 | 407 | 148 |
| mujoco_tuned | 0.126 (2.25e-10) | 0.118 | -0.00246 | -4.7e-06 | -8.1e-07 | 1.97e+03 | 30.5 |
| isaac_default | 0.00568 (1.95e-05) | 0.203 | -0.114 | -3.22e-05 | -0.00296 | 6.97e+03 | 8.6 |
| isaac_tuned | 0.00666 (9.34e-07) | 0.423 | -0.00568 | 9.18e-05 | -0.00286 | 13,941 | 4.3 |

Speed at matched train accuracy (exclusive, same core): fastest MuJoCo tuner setting whose train score is at least as good as ultisim's, re-measured.

| Case | ultisim | speed key | ultisim speed | best MuJoCo speed at that accuracy |
|---|---|---|---:|---:|
| mit_push | ultisim:default | ctrl_steps_per_s | 19,484 | none of 51 reached it |
| mit_push | ultisim:world | ctrl_steps_per_s | 172 | none of 51 reached it |
| copper_rings | ultisim:default | ctrl_steps_per_s | 52,550 | none of 125 reached it |
| copper_rings | ultisim:world | ctrl_steps_per_s | 53,037 | none of 125 reached it |
| ur12e_gripper | ultisim:default | ctrl_steps_per_s | 18,213 | none of 71 reached it |
| silicone_biaxial | ultisim:default | points_per_s | 311 | none of 9 reached it |
| peg_hex_real | ultisim:default | window_steps_per_s | 393 | 2.89e+03 |
| peg_hex_real | ultisim:world | window_steps_per_s | 393 | 2.89e+03 |
| leaning_bolt | ultisim:default | sim_s_per_wall_s | 370 | 48.1 |
| leaning_bolt | ultisim:world | sim_s_per_wall_s | 373 | 47.8 |

Batched throughput (exclusive): 1024 envs, control steps per second.

| Simulator | backend | env ctrl steps/s | scene |
|---|---|---:|---|
| ultisim:default | CPU, 8 pinned processes | 133,599 | mit_push test trials |
| ultisim:world | CPU, 8 pinned processes | 539 | mit_push test trials |
| mujoco_default | CPU, 8 pinned processes | 158,790 | mit_push test trials |
| mujoco_tuned | CPU, 8 pinned processes | 156,736 | mit_push test trials |
| mujoco_warp_gpu | mujoco-warp 3.12.0 on GPU, CUDA graph | 3,168,153 | 1024 free boxes on a plane |
| isaac_physx_gpu | PhysX 5 GPU (Isaac Sim 6.2) | 233,693 | 1024 free boxes on a plane |
