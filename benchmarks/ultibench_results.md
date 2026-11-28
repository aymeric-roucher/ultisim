Test split value, holdout in parentheses; secondary test metrics below each value. Lower is better.

| Case | Metric | MuJoCo default | MuJoCo tuned | ultisim | Best on test |
|---|---|---:|---:|---:|---|
| mit_push | pos_rmse_mm [mm] | 2.07 (1.76)<br>yaw_rmse_deg 1.87<br>similarity_pct 66.9<br>median_contact_gap_mm -0.302 | 2 (1.77)<br>yaw_rmse_deg 1.92<br>similarity_pct 67.3<br>median_contact_gap_mm -0.589 | 4.84 (5.14)<br>yaw_rmse_deg 4.3<br>similarity_pct 68.5<br>median_contact_gap_mm 0.144 | mujoco_tuned |
| peg_hex_real | pos_err_mm [mm after 10 records (~1 s)] | 2.51 (2.46)<br>rot_err_deg 1.18<br>force_rmse_N 3.03<br>force_rmse_contact_N 3.6<br>max_start_shift_mm 0 | 1.95 (1.83)<br>rot_err_deg 1.01<br>force_rmse_N 2.56<br>force_rmse_contact_N 2.99<br>max_start_shift_mm 0 | 2.6 (2.36)<br>rot_err_deg 0.458<br>force_rmse_N 3.12<br>force_rmse_contact_N 3.69<br>max_start_shift_mm 0.624 | mujoco_tuned |
| copper_rings | pos_rmse_mm [mm] | 0.913 (0.827)<br>fz_rmse_N 2.4<br>similarity_pct 64.1<br>min_gap_mm -0.174 | 0.942 (0.861)<br>fz_rmse_N 2.39<br>similarity_pct 64.2<br>min_gap_mm -0.114 | 1.09 (1.42)<br>fz_rmse_N 2.29<br>similarity_pct 65.1<br>min_gap_mm 0.497 | mujoco_default |
| ur12e_gripper | opening_rmse [normalised opening] | 0.0714<br>similarity_pct 77.6 | 0.0712<br>similarity_pct 77.7 | 0.0486<br>similarity_pct 85 | ultisim |
| leaning_bolt (analytic truth, not measured) | drift_deg [deg over 60 s] | 54.3 (56.4)<br>tip_slide_mm 63.8<br>rest_gap_table_mm -0.254<br>rest_gap_wall_mm -6.41e-09<br>min_gap_mm -0.363 | 0.126 (2.23e-10)<br>tip_slide_mm 0.118<br>rest_gap_table_mm -4.7e-06<br>rest_gap_wall_mm -8.1e-07<br>min_gap_mm -0.00246 | 0.0338 (0.131)<br>tip_slide_mm 0.0674<br>rest_gap_table_mm 0.687<br>rest_gap_wall_mm 0.635<br>min_gap_mm 0.435 | ultisim |

Speed on the same scene at matched train accuracy (fastest MuJoCo setting tried by the tuner whose train score is at least as good as ultisim's):

| Case | Speed unit | ultisim | MuJoCo at ultisim's accuracy |
|---|---|---:|---:|
| mit_push | ctrl_steps_per_s | 72,414 | none of 51 settings reached it |
| leaning_bolt | sim_s_per_wall_s | 2.08e+03 | 131 |
| peg_hex_real | window_steps_per_s | 1.22e+03 | 4.45e+03 |
| copper_rings | ctrl_steps_per_s | 207,032 | none of 102 settings reached it |
