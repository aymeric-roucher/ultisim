use std::collections::BTreeMap;
use std::io::{self, BufRead};
use std::time::Instant;

use ultisim::batch::{AbdBatch, AbdScene, BatchConfig, Layout, SceneKind};
use ultisim::gripper::DriveParams;
use ultisim::replay::{drive_only_replay, replay_episode, replay_episode_world, Frame, GapTable, PartPhysics, PartWindow, WorldReplayParams};
use ultisim::scene;
use ultisim::world::SolverOptions;
use ultisim::{AffineBody, ContactGeometry, FrictionParams, IpcParams, Mat3, PrecisionProfile, SimWorld, Vec3};

/// UltiBench options: `key=value` args after the mode. Each mode takes the keys it applies and panics on any
/// other key, so an ablation can never silently run with an option ignored.
struct Options(BTreeMap<String, String>);

impl Options {
    fn parse(args: &[String]) -> Self {
        let mut map = BTreeMap::new();
        for a in args {
            let (k, v) = a.split_once('=').unwrap_or_else(|| panic!("option must be key=value: {a}"));
            map.insert(k.to_string(), v.to_string());
        }
        Options(map)
    }
    fn take_f64(&mut self, key: &str, default: f64) -> f64 {
        self.0.remove(key).map_or(default, |v| v.parse().unwrap_or_else(|_| panic!("{key}={v}: not a number")))
    }
    fn take_str(&mut self, key: &str, default: &str) -> String {
        self.0.remove(key).unwrap_or_else(|| default.to_string())
    }
    fn finish(self, mode: &str) {
        assert!(self.0.is_empty(), "mode {mode} does not apply options {:?}", self.0.keys().collect::<Vec<_>>());
    }
}

fn parse_line(line: &str) -> Vec<f64> {
    line.split_whitespace().map(|s| s.parse::<f64>().unwrap()).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("summary");
    // `world` and `real_replay_world` read their own arguments (a scene name, World solver options).
    let raw_args = matches!(mode, "world" | "real_replay_world");
    let mut opts = Options::parse(if raw_args { &[] } else { args.get(2..).unwrap_or(&[]) });
    // Precision profile (main's `--profile NAME`), given here as the option `profile=NAME`.
    let prof = PrecisionProfile::from_name(&opts.take_str("profile", "balanced"));

    match mode {
        "summary" => {
            opts.finish(mode);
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
            // Reads one trajectory per stdin line:
            // obj_x obj_y obj_th dt mu_table mu_pusher N tip_x0 tip_y0 tip_x1 tip_y1 ...
            // Prints: final_x final_y final_th min_gap_m median_contact_gap_m steps_per_sec wall_ms
            opts.finish(mode);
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
                    "{:.8} {:.8} {:.8} {:.8e} {:.8e} {:.2} {:.4}",
                    res.final_xy[0],
                    res.final_xy[1],
                    res.final_theta,
                    res.min_gap_m,
                    res.median_contact_gap_m,
                    res.steps_per_sec,
                    wall_ms
                );
            }
        }
        "leaning_sweep" => {
            opts.finish(mode);
            // Sweeps 12 leaning angles past tip-over (60 s idle, 1200 steps at 20 Hz)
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
            opts.finish(mode);
            // Sweeps 10 asymmetric fingertip edge pinch loads (5..50 N)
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
            opts.finish(mode);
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
            // scenes: lean:<deg>, hole, hex, drop, pinch:<mu>:<squeeze_mm>, push (stdin like mit_push),
            // leaning_body (stdin like the legacy leaning_body mode)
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
                        "{{\"wall_s\": {:e}, \"steps\": {}, \"coarse_steps\": {}, \"newton_iters\": {}, \"samples\": [{}]}}",
                        r.wall_s, r.steps, r.coarse_steps, r.newton_iters, pts.join(",")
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
                s if s.starts_with("seat:") => {
                    // seat:bolt | seat:nut, optional :analytic (analytic rim field instead of the real fixture mesh).
                    let mut it = s[5..].split(':');
                    let seat = match it.next() {
                        Some("bolt") => scene::FixtureSeat::BoltM16Bore,
                        Some("nut") => scene::FixtureSeat::NutM24Pocket,
                        other => panic!("seat:<bolt|nut>[:analytic], got {other:?}"),
                    };
                    let analytic = match it.next() {
                        None => false,
                        Some("analytic") => true,
                        other => panic!("seat: unknown suffix {other:?}"),
                    };
                    print_seat(&scene::world_fixture_seat(seat, analytic, opts));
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
                            "{:.8} {:.8} {:.8} {:.8e} {:.2} {:.4} {} {} {:.8e}",
                            res.final_xy[0], res.final_xy[1], res.final_theta, res.min_gap_m, res.steps_per_sec, wall_ms,
                            stats.newton_iters, stats.steps, res.median_contact_gap_m
                        );
                    }
                }
                "leaning_body" => {
                    // Same stdin line as the legacy `leaning_body` mode (table z = 0, wall x = 0; body frame at the
                    // centre of mass, j = second moments): px py pz r00..r22 mass jx jy jz mu_s mu_k dt duration_s
                    // settle_steps N x0 y0 z0 ... The World adapts its own steps; dt only sets the settle time.
                    // Stdout line: wall_ms min_gap_m q_settled(12) q_final(12) newton_iters
                    let stdin = io::stdin();
                    for line in stdin.lock().lines() {
                        let v = parse_line(&line.unwrap());
                        let rot = Mat3([[v[3], v[4], v[5]], [v[6], v[7], v[8]], [v[9], v[10], v[11]]]);
                        let n = v[21] as usize;
                        let pts: Vec<Vec3> = (0..n).map(|k| Vec3::new(v[22 + 3 * k], v[23 + 3 * k], v[24 + 3 * k])).collect();
                        let settle_s = v[20] * v[18];
                        let t0 = Instant::now();
                        let r = scene::world_leaning_body(Vec3::new(v[0], v[1], v[2]), rot, v[12], [v[13], v[14], v[15]], v[16], v[17], settle_s, v[19], pts, opts);
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        let fmt = |q: &[f64; 12]| q.iter().map(|x| format!("{x:.10e}")).collect::<Vec<_>>().join(" ");
                        println!("{wall_ms:.4} {:.8e} {} {} {}", r.2, fmt(&r.0), fmt(&r.1), r.3);
                    }
                }
                other => panic!("unknown world scene {other:?}"),
            }
        }
        "legacy_seat" => {
            // M16 bolt into the real fixture bore on the legacy fixed-kappa stepper (vanilla's contact model).
            let d_hat = opts.take_f64("d_hat", 1.5e-3);
            let kappa = opts.take_f64("kappa", 2.0e4);
            let mu = opts.take_f64("mu", 0.45);
            opts.finish(mode);
            print_seat(&scene::legacy_fixture_seat_bolt(d_hat, kappa, mu));
        }
        "gripper_8dof" => {
            // Vanilla's 8-DOF gripper (ported, per-frame part stop). Stdin line:
            // g0 dt v_close v_open pad_compliance lag N cmd0..cmdN-1 stop0..stopN-1. Stdout: wall_ms openings.
            opts.finish(mode);
            for line in io::stdin().lock().lines() {
                let v = parse_line(&line.expect("stdin read failed"));
                let n = v[6] as usize;
                assert_eq!(v.len(), 7 + 2 * n, "gripper_8dof: expected {n} commands and {n} stops");
                let r = SimWorld::run_gripper_8dof(v[0], &v[7..7 + n], &v[7 + n..], v[1], v[2], v[3], v[4], v[5] as usize, prof);
                let vals: Vec<String> = r.openings.iter().map(|o| format!("{o:.7}")).collect();
                println!("{:.4} {}", r.wall_ms, vals.join(" "));
            }
        }
        "gripper_drive" => {
            // Identified drive, opening only, part always between the pads when width > 0. Stdin line:
            // delay v_close v_open accel stroke squeeze substeps fps opening0 N cmd0..cmdN-1 width0..widthN-1.
            // Stdout: wall_ms openings.
            opts.finish(mode);
            for line in io::stdin().lock().lines() {
                let v = parse_line(&line.expect("stdin read failed"));
                let n = v[9] as usize;
                assert_eq!(v.len(), 10 + 2 * n, "gripper_drive: expected {n} commands and {n} widths");
                let p = DriveParams { delay_s: v[0], v_close: v[1], v_open: v[2], accel: v[3], stroke_m: v[4], squeeze_m: v[5], force_n: 0.0 };
                let t0 = Instant::now();
                let open = drive_only_replay(&v[10..10 + n], &v[10 + n..], v[7], p, v[8], v[6] as usize);
                let vals: Vec<String> = open.iter().map(|o| format!("{o:.7}")).collect();
                println!("{:.4} {}", t0.elapsed().as_secs_f64() * 1e3, vals.join(" "));
            }
        }
        "linkage" => {
            // 2F-140 pad poses as a function of the drive state. Stdin: one pad gap (m) per line.
            // Stdout: driver_angle mid_xyz right_pad_xyz left_pad_xyz right_pad_normal_xyz loop_residual
            // (gripper base frame; gaps beyond the linkage's open gap clamp to fully open).
            let table = GapTable::new();
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let gap: f64 = line.expect("stdin read failed").trim().parse().expect("gap must be a number");
                let st = table.state(gap);
                let mut cols = vec![st.driver];
                cols.extend(st.pad_midpoint().0);
                cols.extend(st.pads[0].pos.0);
                cols.extend(st.pads[1].pos.0);
                cols.extend(st.pads[0].rot.col(2).0);
                cols.push(st.residual);
                let txt: Vec<String> = cols.iter().map(|c| format!("{c:.9e}")).collect();
                println!("{}", txt.join(" "));
            }
        }
        "real_replay_world" => {
            // Coupled World replay of the Reality Check cell (benchmarks/real_reality_check.py --world).
            // Args: [key=value solver options]. One episode per line:
            // part_mesh delay v_close v_open accel stroke force_n pad_e mu table_z density spacing substeps opening0 W N
            // then W windows of: start end x y z yaw, then N frames of: q0..q5 cmd part_width.
            // Stdout per episode: wall_ms world_s world_frames world_steps, N openings, N held flags.
            let opts = SolverOptions::from_kv(&args[2..]);
            let table = GapTable::new();
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.expect("stdin read failed");
                let mut tok = line.split_whitespace();
                let mesh_name = tok.next().expect("real_replay_world: part mesh name").to_string();
                let v: Vec<f64> = tok.map(|s| s.parse::<f64>().unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))).collect();
                assert!(v.len() >= 15, "real_replay_world: header too short");
                let p = DriveParams { delay_s: v[0], v_close: v[1], v_open: v[2], accel: v[3], stroke_m: v[4], squeeze_m: 0.0, force_n: v[5] };
                let wp = WorldReplayParams { pad_e: v[6], mu: v[7], table_z: v[8], part_density: v[9], part_spacing: v[10], opts };
                let (substeps, opening0, nw, n) = (v[11] as usize, v[12], v[13] as usize, v[14] as usize);
                assert_eq!(v.len(), 15 + 6 * nw + 8 * n, "real_replay_world: expected {nw} windows and {n} frames");
                let windows: Vec<PartWindow> = (0..nw)
                    .map(|i| {
                        let r = &v[15 + 6 * i..21 + 6 * i];
                        PartWindow { start: r[0] as usize, end: r[1] as usize, pos: Vec3([r[2], r[3], r[4]]), rot: Mat3::rot_z(r[5]) }
                    })
                    .collect();
                let o = 15 + 6 * nw;
                let frames: Vec<Frame> = (0..n)
                    .map(|k| {
                        let r = &v[o + 8 * k..o + 8 * k + 8];
                        Frame { q: [r[0], r[1], r[2], r[3], r[4], r[5]], cmd: r[6], part_width: r[7], part_pos: Vec3::ZERO, supported: false }
                    })
                    .collect();
                let mesh = scene::rc_asset_mesh(&mesh_name);
                let t0 = Instant::now();
                let out = replay_episode_world(&frames, 20.0, p, &mesh, &windows, wp, opening0, substeps, &table);
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut cols = vec![format!("{wall_ms:.4}"), format!("{:.4}", out.world_s), out.world_frames.to_string(), out.world_steps.to_string()];
                cols.extend(out.opening.iter().map(|o| format!("{o:.7}")));
                cols.extend(out.held.iter().map(|&h| if h { "1".to_string() } else { "0".to_string() }));
                println!("{}", cols.join(" "));
            }
        }
        "real_replay" => {
            // Reality Check real-episode replay (benchmarks/real_reality_check.py). One episode per line:
            // delay v_close v_open accel stroke squeeze force_n mass mu half_height substeps opening0 want_tips N
            // then N frames of: q0..q5 cmd part_width part_x part_y part_z supported(0/1).
            // Stdout per episode: wall_ms, N openings, N held flags, then 3N fingertip coordinates if requested.
            let table = GapTable::new();
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.expect("stdin read failed");
                let v: Vec<f64> = line
                    .split_whitespace()
                    .map(|s| s.parse::<f64>().unwrap_or_else(|e| panic!("bad number {s:?}: {e}")))
                    .collect();
                assert!(v.len() >= 14, "real_replay: header too short");
                let p = DriveParams {
                    delay_s: v[0],
                    v_close: v[1],
                    v_open: v[2],
                    accel: v[3],
                    stroke_m: v[4],
                    squeeze_m: v[5],
                    force_n: v[6],
                };
                let part = PartPhysics { mass: v[7], mu: v[8], half_height: v[9] };
                let (substeps, opening0, want_tips, n) = (v[10] as usize, v[11], v[12] > 0.5, v[13] as usize);
                assert_eq!(v.len(), 14 + 12 * n, "real_replay: expected {n} frames of 12 values");
                let frames: Vec<Frame> = (0..n)
                    .map(|k| {
                        let r = &v[14 + 12 * k..26 + 12 * k];
                        Frame {
                            q: [r[0], r[1], r[2], r[3], r[4], r[5]],
                            cmd: r[6],
                            part_width: r[7],
                            part_pos: Vec3([r[8], r[9], r[10]]),
                            supported: r[11] > 0.5,
                        }
                    })
                    .collect();
                let t0 = Instant::now();
                let out = replay_episode(&frames, 20.0, p, part, opening0, substeps, &table, want_tips);
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut cols = vec![format!("{wall_ms:.4}")];
                cols.extend(out.opening.iter().map(|o| format!("{o:.7}")));
                cols.extend(out.held.iter().map(|&h| if h { "1".to_string() } else { "0".to_string() }));
                for t in &out.fingertip {
                    cols.extend(t.0.iter().map(|c| format!("{c:.7}")));
                }
                println!("{}", cols.join(" "));
            }
        }

        "throughput_batch" => throughput_batch(),
        "ultibench_leaning_batch" => ultibench_leaning_batch(),
        "leaning_body" => {
            // A rigid part given as surface sample points resting on the table (z = 0, +z) and leaning on a wall
            // (x = 0, +x). Stdin line: px py pz r00 r01 r02 r10 r11 r12 r20 r21 r22 mass jx jy jz mu_s mu_k dt
            // duration_s settle_steps N x0 y0 z0 ... (body frame at the centre of mass; j = second moments
            // of mass along the body axes, the ABD mass weights). Stdout line:
            // wall_ms min_clearance_m q_settled(12) q_final(12)
            let d_hat = opts.take_f64("d_hat", 8.0e-4);
            let kappa = opts.take_f64("kappa", 5.0e4);
            let newton = opts.take_f64("newton_iters", 10.0) as usize;
            let eps_v = opts.take_f64("eps_v", 1.0e-6);
            opts.finish(mode);
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let v = parse_line(&line.unwrap());
                let rot = Mat3([[v[3], v[4], v[5]], [v[6], v[7], v[8]], [v[9], v[10], v[11]]]);
                let (mass, j, mu_s, mu_k, dt, duration) = (v[12], [v[13], v[14], v[15]], v[16], v[17], v[18], v[19]);
                let settle = v[20] as usize;
                let n = v[21] as usize;
                let pts: Vec<Vec3> = (0..n).map(|k| Vec3::new(v[22 + 3 * k], v[23 + 3 * k], v[24 + 3 * k])).collect();
                let mut body = AffineBody::new(Vec3::new(v[0], v[1], v[2]), rot, mass, j, 3.0e-5, 2.0e9, pts);
                let geoms = [
                    ContactGeometry::Plane { point: Vec3::ZERO, normal: Vec3::new(0.0, 0.0, 1.0) },
                    ContactGeometry::Plane { point: Vec3::ZERO, normal: Vec3::new(1.0, 0.0, 0.0) },
                ];
                let ipc = IpcParams { d_hat, kappa };
                let friction = FrictionParams { mu_static: mu_s, mu_kinetic: mu_k, v_stribeck: 0.01, eps_v };
                let gravity = Vec3::new(0.0, 0.0, -9.81);
                let t0 = Instant::now();
                let mut min_c = f64::INFINITY;
                for _ in 0..settle {
                    min_c = min_c.min(body.step_ipc(&geoms, ipc, friction, gravity, dt, 16));
                }
                let q_settled = body.q;
                for _ in 0..(duration / dt).round() as usize {
                    min_c = min_c.min(body.step_ipc(&geoms, ipc, friction, gravity, dt, newton));
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let fmt = |q: &[f64; 12]| q.iter().map(|x| format!("{x:.10e}")).collect::<Vec<_>>().join(" ");
                println!("{wall_ms:.4} {min_c:.8e} {} {}", fmt(&q_settled), fmt(&body.q));
            }
        }
        "peg_rollout" => {
            // Open-loop window replay of an admittance-controlled peg (Zenodo 22802802) against a hex pocket and the
            // table plane. Stdin line: cx cy top_z depth inradius yaw table_z | p(3) R(9 row-major) v(3) w(3) (world,
            // at the centre of mass) | mass jx jy jz c_lin c_ang mu dt H | H x (fx fy fz tx ty tz) | N x (x y z)
            // body-frame points. Stdout line: wall_ms min_clearance_m start_shift_m start_turn_deg p_final(3) A_final(9)
            // then H x contact force on the body (3, world), implied by the step's momentum balance.
            let d_hat = opts.take_f64("d_hat", 2.0e-4);
            let kappa = opts.take_f64("kappa", 1.0e4);
            let newton = opts.take_f64("newton_iters", 16.0) as usize;
            let eps_v = opts.take_f64("eps_v", 1.0e-4);
            opts.finish(mode);
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let v = parse_line(&line.unwrap());
                let geoms = [
                    ContactGeometry::HexPocket { center_xy: [v[0], v[1]], top_z: v[2], depth: v[3], inradius: v[4], yaw: v[5] },
                    ContactGeometry::Plane { point: Vec3::new(0.0, 0.0, v[6]), normal: Vec3::new(0.0, 0.0, 1.0) },
                ];
                let o = 7;
                let rot = Mat3([[v[o + 3], v[o + 4], v[o + 5]], [v[o + 6], v[o + 7], v[o + 8]], [v[o + 9], v[o + 10], v[o + 11]]]);
                let vel = Vec3::new(v[o + 12], v[o + 13], v[o + 14]);
                let w = Vec3::new(v[o + 15], v[o + 16], v[o + 17]);
                let o2 = o + 18;
                let (mass, j) = (v[o2], [v[o2 + 1], v[o2 + 2], v[o2 + 3]]);
                let (c_lin, c_ang, mu, dt) = (v[o2 + 4], v[o2 + 5], v[o2 + 6], v[o2 + 7]);
                let h = v[o2 + 8] as usize;
                let ow = o2 + 9;
                let op = ow + 6 * h;
                let n = v[op] as usize;
                let pts: Vec<Vec3> = (0..n).map(|k| Vec3::new(v[op + 1 + 3 * k], v[op + 2 + 3 * k], v[op + 3 + 3 * k])).collect();
                let mut body = AffineBody::new(Vec3::new(v[o], v[o + 1], v[o + 2]), rot, mass, j, 1.0e-5, 1.0e9, pts);
                body.q_dot[0..3].copy_from_slice(&vel.0);
                for c in 0..3 {
                    body.q_dot[3 + 3 * c..6 + 3 * c].copy_from_slice(&w.cross(rot.col(c)).0);
                }
                body.lin_damping = c_lin;
                body.ang_damping = c_ang;
                let ipc = IpcParams { d_hat, kappa };
                let friction = FrictionParams { mu_static: mu, mu_kinetic: mu, v_stribeck: 0.01, eps_v };
                let t0 = Instant::now();
                // A recorded start pose can sit inside ultisim's rigid analytic pocket by a fraction of a mm (sensor
                // and geometry error; a tilted peg wedged between opposite walls). Project it out with small rigid
                // moves (translation plus rotation about the centre of mass) until every point clears 0.5 d_hat,
                // and report the total translation and rotation.
                let mut shift = Vec3::ZERO;
                let mut turn = 0.0_f64;
                for _ in 0..400 {
                    let q = body.q;
                    let a = AffineBody::mat_a(&q);
                    let mut dp = Vec3::ZERO;
                    let mut dth = Vec3::ZERO;
                    let mut n_bad = 0usize;
                    for &lp in &body.sample_points {
                        let r = a.mul_vec(lp);
                        for g in &geoms {
                            let (d, n) = g.signed_distance_and_normal(AffineBody::world_point(&q, lp));
                            if d < 0.5 * d_hat {
                                let push = n * (0.5 * d_hat - d);
                                dp = dp + push;
                                dth = dth + r.cross(push) * (1.0 / r.norm_sq().max(1e-12));
                                n_bad += 1;
                            }
                        }
                    }
                    if n_bad == 0 {
                        break;
                    }
                    let k = 0.5 / n_bad as f64;
                    let (dp, dth) = (dp * k, dth * k);
                    let ang = dth.norm();
                    if ang > 1e-15 {
                        let u = dth * (1.0 / ang);
                        let ux = Mat3([[0.0, -u.0[2], u.0[1]], [u.0[2], 0.0, -u.0[0]], [-u.0[1], u.0[0], 0.0]]);
                        let rot = Mat3::IDENTITY + ux * ang.sin() + ux.mul_mat(ux) * (1.0 - ang.cos());
                        let a_new = rot.mul_mat(a);
                        for c in 0..3 {
                            body.q[3 + 3 * c..6 + 3 * c].copy_from_slice(&a_new.col(c).0);
                        }
                    }
                    for i in 0..3 {
                        body.q[i] += dp.0[i];
                    }
                    shift = shift + dp;
                    turn += ang;
                }
                let mut min_c = body.min_clearance(&body.q.clone(), &geoms);
                if min_c <= 0.0 {
                    println!("infeasible {min_c:.6e}");
                    continue;
                }
                let mut forces = Vec::with_capacity(3 * h);
                for k in 0..h {
                    let f = Vec3::new(v[ow + 6 * k], v[ow + 6 * k + 1], v[ow + 6 * k + 2]);
                    body.ext_force = f;
                    body.ext_torque = Vec3::new(v[ow + 6 * k + 3], v[ow + 6 * k + 4], v[ow + 6 * k + 5]);
                    let p_prev = AffineBody::pos(&body.q);
                    let v_prev = Vec3::new(body.q_dot[0], body.q_dot[1], body.q_dot[2]);
                    min_c = min_c.min(body.step_ipc(&geoms, ipc, friction, Vec3::ZERO, dt, newton));
                    let dp = AffineBody::pos(&body.q) - p_prev;
                    let fc = (dp - v_prev * dt) * (mass / (dt * dt)) + dp * (c_lin / dt) - f;
                    forces.extend_from_slice(&fc.0);
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let vals: Vec<String> = body.q.iter().chain(forces.iter()).map(|x| format!("{x:.9e}")).collect();
                println!("{wall_ms:.4} {min_c:.8e} {:.6e} {:.6e} {}", shift.norm(), turn.to_degrees(), vals.join(" "));
            }
        }
        "insertion_replay" => {
            opts.finish(mode);
            // Stdin line: x0 y0 z0 dt kp_xy kp_z kd hole_r chamfer_r top_z mu N xr0 yr0 zr0 ...
            // Stdout line: wall_ms min_gap_m x0 y0 z0 fz0 x1 y1 z1 fz1 ...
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

fn print_seat(r: &scene::WorldSeatResult) {
    println!(
        "{{\"seat_depth_mm\": {:e}, \"floor_clearance_mm\": {:e}, \"lateral_mm\": {:e}, \"tilt_deg\": {:e}, \"rest_gap_max_m\": {:e}, \"min_gap_m\": {:e}, \"support_ratio\": {:e}, \"speed\": {:e}, \"wall_s\": {:e}, \"steps\": {}, \"newton_iters\": {}}}",
        r.seat_depth_mm, r.floor_clearance_mm, r.lateral_mm, r.tilt_deg, r.rest_gap_max_m, r.min_gap_m, r.support_ratio, r.speed, r.wall_s, r.steps, r.newton_iters
    );
}

/// Tilt of the body's local z axis from world z, degrees.
fn tilt_deg(q: &[f64; 12]) -> f64 {
    let n = (q[9] * q[9] + q[10] * q[10] + q[11] * q[11]).sqrt();
    (q[11] / n).clamp(-1.0, 1.0).acos().to_degrees()
}

struct Run {
    env_steps_per_s: f64,
    bytes_per_env: usize,
    /// Per step, per env: (x, y, z, tilt_deg).
    traj: Vec<Vec<[f64; 4]>>,
    final_q: Vec<[f64; 12]>,
    min_clearance_m: f64,
}

/// Step `n` environments `steps` times; `per_dispatch` steps are run per thread dispatch.
/// Median throughput of `REPEATS` identical runs (macOS may place a run on efficiency cores).
const REPEATS: usize = 5;

fn run_batch(kind: SceneKind, n: usize, cfg: BatchConfig, steps: usize, per_dispatch: usize, record: bool) -> Run {
    let mut runs: Vec<Run> = (0..REPEATS).map(|_| run_batch_once(kind, n, cfg, steps, per_dispatch, record)).collect();
    for r in &runs[1..] {
        assert_eq!(r.final_q, runs[0].final_q, "batch run is not deterministic");
    }
    runs.sort_by(|a, b| a.env_steps_per_s.total_cmp(&b.env_steps_per_s));
    runs.swap_remove(REPEATS / 2)
}

fn run_batch_once(kind: SceneKind, n: usize, cfg: BatchConfig, steps: usize, per_dispatch: usize, record: bool) -> Run {
    let mut batch = AbdBatch::new(AbdScene::new(kind), n, cfg, 1000);
    let mut traj = Vec::new();
    let mut min_clr = f64::INFINITY;
    let mut secs = 0.0;
    let mut done = 0;
    while done < steps {
        let k = per_dispatch.min(steps - done);
        let t0 = Instant::now();
        batch.step_n(k);
        secs += t0.elapsed().as_secs_f64();
        done += k;
        min_clr = batch.clearance.iter().fold(min_clr, |a, &b| a.min(b));
        if record {
            traj.push((0..n).map(|i| { let q = batch.q(i); [q[0], q[1], q[2], tilt_deg(&q)] }).collect());
        }
    }
    Run {
        env_steps_per_s: (n * steps) as f64 / secs,
        bytes_per_env: batch.bytes_per_env(),
        traj,
        final_q: (0..n).map(|i| batch.q(i)).collect(),
        min_clearance_m: min_clr,
    }
}

fn traj_diff(a: &Run, b: &Run) -> (f64, f64) {
    let (mut dp, mut dt) = (0.0f64, 0.0f64);
    for (sa, sb) in a.traj.iter().zip(&b.traj) {
        for (x, y) in sa.iter().zip(sb) {
            let d = ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt();
            dp = dp.max(d);
            dt = dt.max((x[3] - y[3]).abs());
        }
    }
    (dp * 1e3, dt)
}

/// Physical metric against known ground truth for each scene.
/// Chamfer hole: mean final radial offset of the seated part from the hole axis (mm, real = 0: the
/// chamfer centres the part). Leaning bolt: mean |tilt change| over the run (deg, real = 0: a
/// resting bolt does not creep).
fn ground_truth_metric(kind: SceneKind, r: &Run) -> f64 {
    let n = r.final_q.len() as f64;
    match kind {
        SceneKind::ChamferHole { .. } => {
            r.final_q.iter().map(|q| (q[0] * q[0] + q[1] * q[1]).sqrt() * 1e3).sum::<f64>() / n
        }
        SceneKind::LeaningBolt { .. } => {
            let first = &r.traj[4];
            let last = r.traj.last().unwrap();
            first.iter().zip(last).map(|(a, b)| (a[3] - b[3]).abs()).sum::<f64>() / n
        }
    }
}

fn throughput_batch() {
    let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let scenes: [(&str, SceneKind, usize, usize); 2] = [
        ("chamfer_hole", SceneKind::ChamferHole { jitter_m: 0.0015 }, 16, 80),
        ("leaning_bolt", SceneKind::LeaningBolt { lean_deg: 8.0, jitter_deg: 3.0 }, 10, 1200),
    ];
    let mut out = Vec::new();
    for &(name, kind, newton, steps) in &scenes {
        let fast = BatchConfig { threads: max_threads, layout: Layout::Soa, max_newton: newton, chunk: 8 };
        let reference = BatchConfig { threads: 1, layout: Layout::Aos, max_newton: newton, chunk: 0 };

        // 1. Scaling with N (fast config, closed loop: one dispatch per step).
        let scale_steps = steps.min(200);
        let mut scaling = Vec::new();
        for &n in &[1usize, 4, 16, 64, 256, 1024, 4096] {
            let r = run_batch(kind, n, fast, scale_steps, 1, false);
            let r1 = run_batch(kind, n.min(256), reference, scale_steps, 1, false);
            scaling.push(format!(
                "{{\"n_envs\": {n}, \"env_steps_per_s\": {:.1}, \"bytes_per_env\": {}, \"total_state_bytes\": {}, \"reference_single_thread_env_steps_per_s\": {:.1}, \"reference_n_envs\": {}, \"reference_bytes_per_env\": {}}}",
                r.env_steps_per_s, r.bytes_per_env, r.bytes_per_env * n, r1.env_steps_per_s, n.min(256), r1.bytes_per_env
            ));
        }

        // 2. Ablation: full trajectories, same seeds, accuracy against the unoptimised reference.
        let n_ab = 256;
        let ref_run = run_batch_once(kind, n_ab, reference, steps, 1, true);
        let shortcut_newton = (newton / 3).max(2);
        let variants: Vec<(&str, &str, BatchConfig, usize)> = vec![
            ("reference", "threads=1, AoS, no chunking, 1 step per dispatch", reference, 1),
            ("full_fast", "all optimisations on", fast, 1),
            ("full_fast_minus_threads", "remove: threads -> 1", BatchConfig { threads: 1, ..fast }, 1),
            ("full_fast_minus_soa", "remove: SoA -> AoS", BatchConfig { layout: Layout::Aos, ..fast }, 1),
            ("full_fast_minus_dynamic_chunks", "remove: dynamic 8-env chunks -> one static chunk per thread", BatchConfig { chunk: 0, ..fast }, 1),
            ("reference_plus_threads", "add: threads (static chunks)", BatchConfig { threads: max_threads, ..reference }, 1),
            ("reference_plus_threads_dynamic", "add: threads with dynamic chunks", BatchConfig { threads: max_threads, chunk: 8, ..reference }, 1),
            ("reference_plus_soa", "add: SoA", BatchConfig { layout: Layout::Soa, ..reference }, 1),
            ("full_fast_open_loop", "extra: whole episode in one dispatch (open loop, no per-step sync)", fast, steps),
            ("full_fast_shortcut_newton", "extra shortcut: max Newton iterations cut to a third", BatchConfig { max_newton: shortcut_newton, ..fast }, 1),
        ];
        let ref_metric = ground_truth_metric(kind, &ref_run);
        // Interleave repeats across variants so drifting background load hits every variant alike.
        let mut reps: Vec<Vec<Run>> = variants.iter().map(|_| Vec::new()).collect();
        for _ in 0..REPEATS {
            for (j, &(_, _, cfg, per_dispatch)) in variants.iter().enumerate() {
                reps[j].push(run_batch_once(kind, n_ab, cfg, steps, per_dispatch, per_dispatch == 1));
            }
        }
        let medians: Vec<Run> = reps.into_iter().map(|mut v| {
            v.sort_by(|a, b| a.env_steps_per_s.total_cmp(&b.env_steps_per_s));
            v.swap_remove(REPEATS / 2)
        }).collect();
        let ref_speed = medians[0].env_steps_per_s;
        let mut rows = Vec::new();
        for ((label, what, cfg, per_dispatch), r) in variants.into_iter().zip(medians) {
            let (dp, dt) = if per_dispatch == 1 { traj_diff(&r, &ref_run) } else { (f64::NAN, f64::NAN) };
            let final_dp = r.final_q.iter().zip(&ref_run.final_q).map(|(a, b)| {
                ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt() * 1e3
            }).fold(0.0f64, f64::max);
            let bitwise = r.final_q == ref_run.final_q;
            let metric = if per_dispatch == 1 { format!("{:.6}", ground_truth_metric(kind, &r)) } else { "null".into() };
            rows.push(format!(
                "{{\"variant\": \"{label}\", \"what\": \"{what}\", \"threads\": {}, \"layout\": \"{:?}\", \"chunk\": {}, \"max_newton\": {}, \"steps_per_dispatch\": {per_dispatch}, \"env_steps_per_s\": {:.1}, \"speedup_vs_reference\": {:.3}, \"bytes_per_env\": {}, \"bitwise_equal_final_state\": {bitwise}, \"max_traj_pos_diff_mm\": {}, \"max_traj_tilt_diff_deg\": {}, \"max_final_pos_diff_mm\": {:.6e}, \"ground_truth_metric\": {metric}, \"min_clearance_mm\": {:.4}}}",
                cfg.threads, cfg.layout, cfg.chunk, cfg.max_newton, r.env_steps_per_s, r.env_steps_per_s / ref_speed,
                r.bytes_per_env,
                if dp.is_nan() { "null".to_string() } else { format!("{dp:.6e}") },
                if dt.is_nan() { "null".to_string() } else { format!("{dt:.6e}") },
                final_dp, r.min_clearance_m * 1e3
            ));
        }
        let gt_name = match kind {
            SceneKind::ChamferHole { .. } => "mean final radial offset from hole axis, mm (ground truth 0: chamfer centres the part)",
            SceneKind::LeaningBolt { .. } => "mean |tilt change| from step 5 to end over 60 s idle, deg (real bolt: 0)",
        };
        out.push(format!(
            "\"{name}\": {{\"steps\": {steps}, \"dt_s\": {}, \"scaling_steps\": {scale_steps}, \"scaling\": [{}], \"ablation_n_envs\": {n_ab}, \"ground_truth_metric\": \"{gt_name}\", \"reference_ground_truth_metric\": {ref_metric:.6}, \"ablation\": [{}]}}",
            AbdScene::new(kind).dt, scaling.join(", "), rows.join(", ")
        ));
    }
    println!("{{\"threads_available\": {max_threads}, \"timing\": \"median of {REPEATS} runs, wall time of step calls only\", {}}}", out.join(", "));
}

/// UltiBench regime 4 (leaning M24x70 bolt, 12 tilts, 60 s idle, real drift 0) run through the batch,
/// per physics config, scored with UltiBench's formula: similarity = 100 * max(0, 1 - |drift| / 10 deg).
/// Same protocol as `SimWorld::run_leaning_bolt_test` (5 settle steps at 16 Newton iterations, then 1200
/// steps at 10); the reference config must reproduce it bit for bit.
fn ultibench_leaning_batch() {
    let tilts = [2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0];
    let max_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let configs = [
        ("reference", BatchConfig { threads: 1, layout: Layout::Aos, max_newton: 10, chunk: 0 }),
        ("full_fast", BatchConfig { threads: max_threads, layout: Layout::Soa, max_newton: 10, chunk: 1 }),
        ("full_fast_shortcut_newton", BatchConfig { threads: max_threads, layout: Layout::Soa, max_newton: 3, chunk: 1 }),
    ];
    let mut rows = Vec::new();
    for (label, cfg) in configs {
        let kind = SceneKind::LeaningBolt { lean_deg: 0.0, jitter_deg: 0.0 };
        let mut batch = AbdBatch::new(AbdScene::new(kind), tilts.len(), BatchConfig { max_newton: 16, ..cfg }, 0);
        for (i, &lean) in tilts.iter().enumerate() {
            let q = AbdScene::new(SceneKind::LeaningBolt { lean_deg: lean, jitter_deg: 0.0 }).initial_q(0);
            let mut st = batch.snapshot(i);
            st.q = q;
            batch.restore(i, &st);
        }
        let t0 = Instant::now();
        batch.step_n(5);
        let init: Vec<f64> = (0..tilts.len()).map(|i| tilt_deg(&batch.q(i))).collect();
        batch.cfg.max_newton = cfg.max_newton;
        batch.step_n(1200);
        let wall = t0.elapsed().as_secs_f64();
        let drift: Vec<f64> = (0..tilts.len()).map(|i| (tilt_deg(&batch.q(i)) - init[i]).abs()).collect();
        if label == "reference" {
            for (&lean, &d) in tilts.iter().zip(&drift) {
                let want = SimWorld::run_leaning_bolt_test(lean, 60.0, 0.05).drift_deg;
                assert!((d - want).abs() < 1e-12, "batch reference drifts {d} at {lean} deg, serial {want}");
            }
        }
        let sim: Vec<f64> = drift.iter().map(|d| 100.0 * (1.0 - d / 10.0).max(0.0)).collect();
        rows.push(format!(
            "{{\"variant\": \"{label}\", \"threads\": {}, \"layout\": \"{:?}\", \"max_newton_after_settle\": {}, \"wall_s\": {wall:.4}, \"mean_similarity_pct\": {:.4}, \"mean_drift_deg\": {:.6}, \"drift_deg\": [{}]}}",
            cfg.threads, cfg.layout, cfg.max_newton,
            sim.iter().sum::<f64>() / sim.len() as f64,
            drift.iter().sum::<f64>() / drift.len() as f64,
            drift.iter().map(|d| format!("{d:.6}")).collect::<Vec<_>>().join(", ")
        ));
    }
    println!("{{\"regime\": \"UltiBench 4: leaning M24x70 bolt, 12 tilts +2..+20 deg, 60 s idle, real drift 0\", \"metric\": \"similarity_pct = 100 * max(0, 1 - |drift_deg| / 10), UltiBench formula\", \"rows\": [{}]}}", rows.join(", "));
}
