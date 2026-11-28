use std::io::{self, BufRead};
use std::time::Instant;

use ultisim::{PrecisionProfile, SimWorld};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("summary");
    let mut prof_name = "balanced";
    for w in args.windows(2) {
        if w[0] == "--profile" {
            prof_name = w[1].as_str();
        }
    }
    let prof = PrecisionProfile::from_name(prof_name);

    match mode {
        "summary" => {
            let t0 = Instant::now();
            let lean8 = SimWorld::run_leaning_bolt_with_profile(8.0, 60.0, 0.05, prof);
            let lean20 = SimWorld::run_leaning_bolt_with_profile(20.0, 60.0, 0.05, prof);
            let lean_s = t0.elapsed().as_secs_f64();

            let pinch50 = SimWorld::run_parallel_pad_pinch_with_profile(50.0, prof);
            let hole = SimWorld::run_hole_insertion_test(false);
            let hex = SimWorld::run_hole_insertion_test(true);
            let bench = SimWorld::benchmark_throughput(4000, 8);

            println!(
                "{{\
                \"leaning_bolt_8deg\": {{\"drift_deg\": {:.6}, \"min_clearance_mm\": {:.4}}},\
                \"leaning_bolt_20deg\": {{\"drift_deg\": {:.6}, \"min_clearance_mm\": {:.4}}},\
                \"leaning_bolt_steps_per_sec\": {:.1},\
                \"pinch_50N\": {{\"pad_tilt_deg\": {:.6}, \"compression_mm\": {:.4}, \"bulge_mm\": {:.4}, \"bolt_slip_mm\": {:.5}, \"min_gap_mm\": {:.4}}},\
                \"chamfer_hole\": {{\"min_gap_mm\": {:.4}, \"radial_err_mm\": {:.4}, \"depth_mm\": {:.4}}},\
                \"hex_pocket\": {{\"min_gap_mm\": {:.4}, \"radial_err_mm\": {:.4}, \"depth_mm\": {:.4}}},\
                \"coupled_single_core_steps_per_sec\": {:.1},\
                \"coupled_multi_core_steps_per_sec\": {:.1},\
                \"threads\": {}\
                }}",
                lean8.drift_deg,
                lean8.min_clearance_m * 1e3,
                lean20.drift_deg,
                lean20.min_clearance_m * 1e3,
                2400.0 / lean_s.max(1e-9),
                pinch50.pad_tilt_deg,
                pinch50.max_pad_compression_mm,
                pinch50.lateral_bulge_mm,
                pinch50.bolt_slip_mm,
                pinch50.min_contact_gap_m * 1e3,
                hole.0 * 1e3,
                hole.1,
                hole.2,
                hex.0 * 1e3,
                hex.1,
                hex.2,
                bench.single_core_steps_per_sec,
                bench.multi_core_steps_per_sec,
                bench.threads_used
            );
        }
        "mit_push" => {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                let nums: Vec<f64> = line
                    .split_whitespace()
                    .map(|s| s.parse::<f64>().unwrap())
                    .collect();
                if nums.len() < 9 {
                    continue;
                }
                let obj_xy = [nums[0], nums[1]];
                let obj_th = nums[2];
                let dt = nums[3];
                let mu_table = nums[4];
                let mu_pusher = nums[5];
                let n = nums[6] as usize;
                let mut tips = Vec::with_capacity(n);
                for k in 0..n {
                    tips.push([nums[7 + 2 * k], nums[7 + 2 * k + 1]]);
                }
                let t0 = Instant::now();
                let res = SimWorld::run_planar_push_with_profile(
                    obj_xy,
                    obj_th,
                    &tips,
                    dt,
                    [0.045, 0.045],
                    0.837,
                    0.00475,
                    mu_table,
                    mu_pusher,
                    prof,
                );
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                println!(
                    "{:.8} {:.8} {:.8} {:.8e} {:.2} {:.4}",
                    res.final_xy[0],
                    res.final_xy[1],
                    res.final_theta,
                    res.min_gap_m,
                    res.steps_per_sec,
                    wall_ms
                );
            }
        }
        "leaning_sweep" => {
            for &lean in &[
                2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0,
            ] {
                let t0 = Instant::now();
                let res = SimWorld::run_leaning_bolt_with_profile(lean, 60.0, 0.05, prof);
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                println!(
                    "{:.1} {:.4} {:.6} {:.4}",
                    lean,
                    wall_ms,
                    res.drift_deg,
                    res.min_clearance_m * 1e3
                );
            }
        }
        "pinch_sweep" => {
            for &force in &[5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0] {
                let t0 = Instant::now();
                let res = SimWorld::run_parallel_pad_pinch_with_profile(force, prof);
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                println!(
                    "{:.1} {:.4} {:.6} {:.4} {:.4}",
                    force,
                    wall_ms,
                    res.pad_tilt_deg,
                    res.max_pad_compression_mm,
                    res.lateral_bulge_mm
                );
            }
        }
        "gripper_replay" => {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                let nums: Vec<f64> = line
                    .split_whitespace()
                    .map(|s| s.parse::<f64>().unwrap())
                    .collect();
                if nums.len() < 9 {
                    continue;
                }
                let g0 = nums[0];
                let dt = nums[1];
                let v_close = nums[2];
                let v_open = nums[3];
                let part_stop = nums[4];
                let pad_comp = nums[5];
                let lag = nums[6].round() as usize;
                let n = nums[7] as usize;
                let cmds = &nums[8..8 + n];
                let res = SimWorld::run_gripper_8dof_with_profile(
                    g0, cmds, dt, v_close, v_open, part_stop, pad_comp, lag, prof,
                );
                let vals: Vec<String> = res.openings.iter().map(|v| format!("{v:.6}")).collect();
                println!("{:.4} {}", res.wall_ms, vals.join(" "));
            }
        }
        "biaxial_elastomer" => {
            // Stdin line: length_m thickness_m youngs_modulus poisson N dx0 dy0 dx1 dy1 ...
            // Stdout line: wall_ms fx0 fy0 fx1 fy1 ...
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                let nums: Vec<f64> = line
                    .split_whitespace()
                    .map(|s| s.parse::<f64>().unwrap())
                    .collect();
                if nums.len() < 7 {
                    continue;
                }
                let length_m = nums[0];
                let thickness_m = nums[1];
                let e_mod = nums[2];
                let nu = nums[3];
                let n = nums[4] as usize;
                let mut dxs = Vec::with_capacity(n);
                let mut dys = Vec::with_capacity(n);
                for k in 0..n {
                    dxs.push(nums[5 + 2 * k]);
                    dys.push(nums[6 + 2 * k]);
                }
                let res = SimWorld::run_biaxial_elastomer_with_profile(
                    length_m,
                    thickness_m,
                    e_mod,
                    nu,
                    &dxs,
                    &dys,
                    prof,
                );
                let mut out = Vec::with_capacity(1 + 2 * n);
                out.push(format!("{:.4}", res.wall_ms));
                for (fx, fy) in res.force_x.iter().zip(&res.force_y) {
                    out.push(format!("{fx:.5} {fy:.5}"));
                }
                println!("{}", out.join(" "));
            }
        }
        "insertion_replay" => {
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.unwrap();
                let nums: Vec<f64> = line
                    .split_whitespace()
                    .map(|s| s.parse::<f64>().unwrap())
                    .collect();
                if nums.len() < 15 {
                    continue;
                }
                let x0 = [nums[0], nums[1], nums[2]];
                let dt = nums[3];
                let kp_xy = nums[4];
                let kp_z = nums[5];
                let kd = nums[6];
                let hole_r = nums[7];
                let chamfer_r = nums[8];
                let top_z = nums[9];
                let mu = nums[10];
                let n = nums[11] as usize;
                let mut xref = Vec::with_capacity(n);
                for k in 0..n {
                    xref.push([nums[12 + 3 * k], nums[13 + 3 * k], nums[14 + 3 * k]]);
                }
                let res = SimWorld::run_insertion_replay_with_profile(
                    x0, &xref, dt, kp_xy, kp_z, kd, hole_r, chamfer_r, top_z, mu, prof,
                );
                let mut out = Vec::with_capacity(2 + 4 * n);
                out.push(format!("{:.4}", res.wall_ms));
                out.push(format!("{:.6e}", res.min_gap_m));
                for (p, fz) in res.positions.iter().zip(&res.contact_fz) {
                    out.push(format!("{:.6} {:.6} {:.6} {:.4}", p[0], p[1], p[2], fz));
                }
                println!("{}", out.join(" "));
            }
        }
        other => panic!("unknown mode: {other}"),
    }
}
