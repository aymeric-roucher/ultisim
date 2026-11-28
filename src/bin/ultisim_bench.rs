use std::io::{self, BufRead};
use std::time::Instant;

use ultisim::scene;
use ultisim::world::SolverOptions;
use ultisim::SimWorld;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("summary");

    match mode {
        "summary" => {
            let t0 = Instant::now();
            let lean8 = SimWorld::run_leaning_bolt_test(8.0, 60.0, 0.05);
            let lean20 = SimWorld::run_leaning_bolt_test(20.0, 60.0, 0.05);
            let lean_s = t0.elapsed().as_secs_f64();

            let pinch50 = SimWorld::run_parallel_pad_pinch_test(50.0);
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
            // Reads one trajectory per stdin line:
            // obj_x obj_y obj_th dt mu_table mu_pusher N tip_x0 tip_y0 tip_x1 tip_y1 ...
            // Prints: final_x final_y final_th min_gap_m steps_per_sec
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
                let res = SimWorld::run_planar_push(
                    obj_xy,
                    obj_th,
                    &tips,
                    dt,
                    [0.045, 0.045],
                    0.837,
                    0.00475,
                    mu_table,
                    mu_pusher,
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
            // Sweeps 12 leaning angles past tip-over (60 s idle, 1200 steps at 20 Hz)
            for &lean in &[
                2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0,
            ] {
                let t0 = Instant::now();
                let res = SimWorld::run_leaning_bolt_test(lean, 60.0, 0.05);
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
            // Sweeps 10 asymmetric fingertip edge pinch loads (5..50 N)
            for &force in &[5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0] {
                let t0 = Instant::now();
                let res = SimWorld::run_parallel_pad_pinch_test(force);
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
            // Stdin line: g0 dt v_close v_open part_stop pad_compliance lag_steps N cmd0 cmd1 ...
            // Stdout line: wall_ms g_pred0 g_pred1 ...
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
                let res = SimWorld::run_gripper_replay(
                    g0, cmds, dt, v_close, v_open, part_stop, pad_comp, lag,
                );
                let vals: Vec<String> = res.openings.iter().map(|v| format!("{v:.6}")).collect();
                println!("{:.4} {}", res.wall_ms, vals.join(" "));
            }
        }
        "world" => {
            // ultisim_bench world <scene> [key=value solver options...]
            // scenes: lean:<deg>, hole, hex, drop, pinch:<mu>:<squeeze_mm>, push (stdin like mit_push)
            let scene = args.get(2).expect("world needs a scene name").as_str();
            let opts = SolverOptions::from_kv(&args[3..]);
            match scene {
                s if s.starts_with("lean:") => {
                    let parts: Vec<f64> = s[5..].split(':').map(|v| v.parse().expect("lean:<deg>[:<seconds>]")).collect();
                    let r = scene::world_leaning_bolt(parts[0], *parts.get(1).unwrap_or(&60.0), opts);
                    println!(
                        "{{\"initial_tilt_deg\": {:e}, \"drift_deg\": {:e}, \"rest_gap_max_m\": {:e}, \"min_gap_m\": {:e}, \"steps\": {}, \"newton_iters\": {}, \"wall_s\": {:e}}}",
                        r.initial_tilt_deg, r.drift_deg, r.rest_gap_max_m, r.min_gap_m, r.steps, r.newton_iters, r.wall_s
                    );
                }
                "hole" | "hex" => {
                    let r = scene::world_hole_insertion(scene == "hex", opts);
                    println!(
                        "{{\"depth_mm\": {:e}, \"radial_err_mm\": {:e}, \"rest_gap_max_m\": {:e}, \"min_gap_m\": {:e}, \"wall_s\": {:e}}}",
                        r.depth_mm, r.radial_err_mm, r.rest_gap_max_m, r.min_gap_m, r.wall_s
                    );
                }
                "drop" => {
                    let r = scene::world_drop_episode(opts);
                    let pts: Vec<String> = r.samples.iter().map(|p| format!("[{:e},{:e},{:e}]", p[0], p[1], p[2])).collect();
                    println!(
                        "{{\"wall_s\": {:e}, \"steps\": {}, \"coarse_steps\": {}, \"samples\": [{}]}}",
                        r.wall_s, r.steps, r.coarse_steps, pts.join(",")
                    );
                }
                s if s.starts_with("pinch") => {
                    let parts: Vec<f64> = s.split(':').skip(1).map(|v| v.parse().expect("pinch:<mu>:<squeeze_mm>")).collect();
                    let r = scene::world_pinch(parts[0], parts[1] * 1e-3, opts);
                    println!(
                        "{{\"normal_force_n\": {:e}, \"bolt_slip_mm\": {:e}, \"bolt_tilt_deg\": {:e}, \"max_pad_compression_mm\": {:e}, \"min_gap_m\": {:e}, \"min_tet_volume\": {:e}, \"wall_s\": {:e}}}",
                        r.normal_force_n, r.bolt_slip_mm, r.bolt_tilt_deg, r.max_pad_compression_mm, r.min_gap_m, r.min_tet_volume, r.wall_s
                    );
                }
                "push" => {
                    // Same stdin protocol and output columns as `mit_push`, plus newton iterations and steps.
                    let stdin = io::stdin();
                    for line in stdin.lock().lines() {
                        let line = line.unwrap();
                        let nums: Vec<f64> = line.split_whitespace().map(|s| s.parse::<f64>().unwrap()).collect();
                        if nums.len() < 9 {
                            continue;
                        }
                        let n = nums[6] as usize;
                        let tips: Vec<[f64; 2]> = (0..n).map(|k| [nums[7 + 2 * k], nums[8 + 2 * k]]).collect();
                        let t0 = Instant::now();
                        let (res, stats) = scene::world_planar_push(
                            [nums[0], nums[1]], nums[2], &tips, nums[3], [0.045, 0.045], 0.837, 0.00475, nums[4], nums[5], opts,
                        );
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        println!(
                            "{:.8} {:.8} {:.8} {:.8e} {:.2} {:.4} {} {}",
                            res.final_xy[0], res.final_xy[1], res.final_theta, res.min_gap_m, res.steps_per_sec, wall_ms,
                            stats.newton_iters, stats.steps
                        );
                    }
                }
                "push_grad" => {
                    // stdin: x0 y0 th0 dt mu_t mu_p kappa gx gy gth d_norm n tips...; options as for push.
                    // Prints: e de/dmu_t de/dmu_p x y th newton steps wall_ms (e = 1 - similarity).
                    let mode = match std::env::var("LAG_MODE").as_deref() {
                        Ok("frozen") => ultisim::world::LagMode::Frozen,
                        Ok("differentiated") | Err(_) => ultisim::world::LagMode::Differentiated,
                        Ok(other) => panic!("unknown LAG_MODE {other:?}"),
                    };
                    let stdin = io::stdin();
                    for line in stdin.lock().lines() {
                        let line = line.unwrap();
                        let nums: Vec<f64> = line.split_whitespace().map(|s| s.parse::<f64>().unwrap()).collect();
                        if nums.len() < 14 {
                            continue;
                        }
                        let n = nums[11] as usize;
                        let tips: Vec<[f64; 2]> = (0..n).map(|k| [nums[12 + 2 * k], nums[13 + 2 * k]]).collect();
                        let t0 = Instant::now();
                        let (e, g, f, stats) = scene::world_push_grad(
                            [nums[0], nums[1]], nums[2], &tips, nums[3], nums[4], nums[5], nums[6], [nums[7], nums[8], nums[9]], nums[10], opts, mode,
                        );
                        println!(
                            "{:.10e} {:.10e} {:.10e} {:.8} {:.8} {:.8} {} {} {:.2}",
                            e, g[0], g[1], f[0], f[1], f[2], stats.newton_iters, stats.steps, t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                }
                other => panic!("unknown world scene {other:?}"),
            }
        }
        other => panic!("unknown mode: {other}"),
    }
}
