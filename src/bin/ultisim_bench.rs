use std::collections::BTreeMap;
use std::io::{self, BufRead};
use std::time::Instant;

use ultisim::batch::{AbdBatch, AbdScene, BatchConfig, Layout, SceneKind};
use ultisim::gripper::DriveParams;
use ultisim::replay::{
    replay_episode, replay_episode_world, Frame, GapTable, PartPhysics, PartWindow,
    WorldReplayParams,
};
use ultisim::scene::{self, PushSample, RingParams, RingSample};
use ultisim::world::SolverOptions;
use ultisim::{
    AffineBody, ContactGeometry, FrictionParams, IpcParams, Mat3, PrecisionProfile, SimWorld, Vec3,
};

/// UltiBench options: `key=value` args after the mode. Each mode takes the keys it applies and panics on any
/// other key, so an ablation can never silently run with an option ignored.
struct Options(BTreeMap<String, String>);

impl Options {
    fn parse(args: &[String]) -> Self {
        let mut map = BTreeMap::new();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if a == "--profile" && i + 1 < args.len() {
                map.insert("profile".to_string(), args[i + 1].clone());
                i += 2;
                continue;
            }
            let (k, v) = a
                .split_once('=')
                .unwrap_or_else(|| panic!("option must be key=value: {a}"));
            map.insert(k.to_string(), v.to_string());
            i += 1;
        }
        Options(map)
    }
    fn take_f64(&mut self, key: &str, default: f64) -> f64 {
        self.0.remove(key).map_or(default, |v| {
            v.parse()
                .unwrap_or_else(|_| panic!("{key}={v}: not a number"))
        })
    }
    fn take_str(&mut self, key: &str, default: &str) -> String {
        self.0.remove(key).unwrap_or_else(|| default.to_string())
    }
    fn finish(self, mode: &str) {
        assert!(
            self.0.is_empty(),
            "mode {mode} does not apply options {:?}",
            self.0.keys().collect::<Vec<_>>()
        );
    }
}

fn parse_line(line: &str) -> Vec<f64> {
    line.split_whitespace()
        .map(|s| s.parse::<f64>().unwrap())
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("summary");
    // These modes read their own arguments (a scene name, World SolverOptions key=value pairs, batch sizes).
    let raw_args = matches!(
        mode,
        "world" | "real_replay_world" | "spread_ring" | "spread_push" | "leaning_batch"
    );
    let mut opts = Options::parse(if raw_args {
        &[]
    } else {
        args.get(2..).unwrap_or(&[])
    });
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
                let res = SimWorld::run_gripper_8dof_with_profile(
                    g0, cmds, dt, v_close, v_open, part_stop, pad_comp, lag, prof,
                );
                let vals: Vec<String> = res.openings.iter().map(|v| format!("{v:.6}")).collect();
                println!("{:.4} {}", res.wall_ms, vals.join(" "));
            }
        }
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
                let (mass, j, mu_s, mu_k, dt, duration) =
                    (v[12], [v[13], v[14], v[15]], v[16], v[17], v[18], v[19]);
                let settle = v[20] as usize;
                let n = v[21] as usize;
                let pts: Vec<Vec3> = (0..n)
                    .map(|k| Vec3::new(v[22 + 3 * k], v[23 + 3 * k], v[24 + 3 * k]))
                    .collect();
                let mut body = AffineBody::new(
                    Vec3::new(v[0], v[1], v[2]),
                    rot,
                    mass,
                    j,
                    3.0e-5,
                    2.0e9,
                    pts,
                );
                let geoms = [
                    ContactGeometry::Plane {
                        point: Vec3::ZERO,
                        normal: Vec3::new(0.0, 0.0, 1.0),
                    },
                    ContactGeometry::Plane {
                        point: Vec3::ZERO,
                        normal: Vec3::new(1.0, 0.0, 0.0),
                    },
                ];
                let ipc = IpcParams { d_hat, kappa };
                let friction = FrictionParams {
                    mu_static: mu_s,
                    mu_kinetic: mu_k,
                    v_stribeck: 0.01,
                    eps_v,
                };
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
                let fmt = |q: &[f64; 12]| {
                    q.iter()
                        .map(|x| format!("{x:.10e}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                println!(
                    "{wall_ms:.4} {min_c:.8e} {} {}",
                    fmt(&q_settled),
                    fmt(&body.q)
                );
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
                let PegLine { geoms, pos, rot, vel, w, mass, j, c_lin, c_ang, mu, dt, wrenches, pts } = parse_peg_line(&parse_line(&line.unwrap()));
                let h = wrenches.len();
                let mut body = AffineBody::new(pos, rot, mass, j, 1.0e-5, 1.0e9, pts);
                body.q_dot[0..3].copy_from_slice(&vel.0);
                for c in 0..3 {
                    body.q_dot[3 + 3 * c..6 + 3 * c].copy_from_slice(&w.cross(rot.col(c)).0);
                }
                body.lin_damping = c_lin;
                body.ang_damping = c_ang;
                let ipc = IpcParams { d_hat, kappa };
                let friction = FrictionParams {
                    mu_static: mu,
                    mu_kinetic: mu,
                    v_stribeck: 0.01,
                    eps_v,
                };
                let t0 = Instant::now();
                let (shift, turn) = project_out_of_contact(&mut body.q, &body.sample_points, &geoms, d_hat);
                let mut min_c = body.min_clearance(&body.q.clone(), &geoms);
                if min_c <= 0.0 {
                    println!("infeasible {min_c:.6e}");
                    continue;
                }
                let mut forces = Vec::with_capacity(3 * h);
                for &(f, torque) in &wrenches {
                    body.ext_force = f;
                    body.ext_torque = torque;
                    let p_prev = AffineBody::pos(&body.q);
                    let v_prev = Vec3::new(body.q_dot[0], body.q_dot[1], body.q_dot[2]);
                    min_c = min_c.min(body.step_ipc(&geoms, ipc, friction, Vec3::ZERO, dt, newton));
                    let dp = AffineBody::pos(&body.q) - p_prev;
                    let fc = (dp - v_prev * dt) * (mass / (dt * dt)) + dp * (c_lin / dt) - f;
                    forces.extend_from_slice(&fc.0);
                }
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let vals: Vec<String> = body
                    .q
                    .iter()
                    .chain(forces.iter())
                    .map(|x| format!("{x:.9e}"))
                    .collect();
                println!(
                    "{wall_ms:.4} {min_c:.8e} {:.6e} {:.6e} {}",
                    shift.norm(),
                    turn.to_degrees(),
                    vals.join(" ")
                );
            }
        }
        "biaxial_elastomer" => {
            // Stdin line: length_m thickness_m youngs_modulus poisson N dx0 dy0 dx1 dy1 ...
            // Stdout line: wall_ms fx0 fy0 fx1 fy1 ...
            opts.finish(mode);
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
        "world" => {
            // ultisim_bench world <scene> [key=value solver options...]
            // scenes: lean:<deg>, hole, hex, drop, pinch:<mu>:<squeeze_mm>, seat:<bolt|nut>[:analytic], push (stdin
            // like mit_push), push_grad, leaning_body (rigid part given by surface samples on a table against a
            // wall), insertion_replay and peg_rollout (stdin and stdout of the legacy modes of the same name)
            let scene = args.get(2).expect("world needs a scene name").as_str();
            let opts = SolverOptions::from_kv(&args[3..]);
            match scene {
                s if s.starts_with("lean:") => {
                    let parts: Vec<f64> = s[5..]
                        .split(':')
                        .map(|v| v.parse().expect("lean:<deg>[:<seconds>]"))
                        .collect();
                    let r =
                        scene::world_leaning_bolt(parts[0], *parts.get(1).unwrap_or(&60.0), opts);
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
                    let pts: Vec<String> = r
                        .samples
                        .iter()
                        .map(|p| format!("[{:e},{:e},{:e}]", p[0], p[1], p[2]))
                        .collect();
                    println!(
                        "{{\"wall_s\": {:e}, \"steps\": {}, \"coarse_steps\": {}, \"newton_iters\": {}, \"samples\": [{}]}}",
                        r.wall_s, r.steps, r.coarse_steps, r.newton_iters, pts.join(",")
                    );
                }
                s if s.starts_with("pinch") => {
                    let parts: Vec<f64> = s
                        .split(':')
                        .skip(1)
                        .map(|v| v.parse().expect("pinch:<mu>:<squeeze_mm>"))
                        .collect();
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
                "insertion_replay" => {
                    // Stdin and stdout of the legacy `insertion_replay` mode (copper ring case).
                    let mut opts = opts;
                    opts.multi_fidelity = None;
                    for line in io::stdin().lock().lines() {
                        let nums = parse_line(&line.expect("stdin read failed"));
                        let n = nums[11] as usize;
                        assert_eq!(nums.len(), 12 + 3 * n, "world insertion_replay: expected {n} reference points");
                        let xref: Vec<[f64; 3]> = (0..n).map(|k| [nums[12 + 3 * k], nums[13 + 3 * k], nums[14 + 3 * k]]).collect();
                        let res = scene::world_insertion_replay(
                            [nums[0], nums[1], nums[2]], &xref, nums[3], nums[4], nums[5], nums[6], nums[7], nums[8], nums[9], nums[10], opts,
                        );
                        let mut out = vec![format!("{:.4}", res.wall_ms), format!("{:.6e}", res.min_gap_m)];
                        for (p, fz) in res.positions.iter().zip(&res.contact_fz) {
                            out.push(format!("{:.6} {:.6} {:.6} {:.4}", p[0], p[1], p[2], fz));
                        }
                        println!("{}", out.join(" "));
                    }
                }
                "peg_rollout" => {
                    // Stdin and stdout of the legacy `peg_rollout` mode (hex peg case). The start pose is
                    // projected out of contact to 0.5 d_hat of the World's own d_hat.
                    let mut opts = opts;
                    opts.multi_fidelity = None;
                    for line in io::stdin().lock().lines() {
                        let p = parse_peg_line(&parse_line(&line.expect("stdin read failed")));
                        let mut q = [0.0; 12];
                        q[0..3].copy_from_slice(&p.pos.0);
                        for c in 0..3 {
                            q[3 + 3 * c..6 + 3 * c].copy_from_slice(&p.rot.col(c).0);
                        }
                        let t0 = Instant::now();
                        let (shift, turn) = project_out_of_contact(&mut q, &p.pts, &p.geoms, opts.d_hat);
                        let start_gap = p
                            .pts
                            .iter()
                            .flat_map(|&lp| p.geoms.iter().map(move |g| g.signed_distance_and_normal(AffineBody::world_point(&q, lp)).0))
                            .fold(f64::INFINITY, f64::min);
                        if start_gap <= 0.0 {
                            println!("infeasible {start_gap:.6e}");
                            continue;
                        }
                        let [pocket, table] = p.geoms;
                        let ContactGeometry::Plane { point, .. } = table else { unreachable!("parse_peg_line gives the table plane") };
                        let pose = ultisim::world::Pose::new(AffineBody::mat_a(&q), AffineBody::pos(&q));
                        let r = scene::world_peg_rollout(pocket, point.0[2], pose, p.vel, p.w, p.mass, p.j, p.c_lin, p.c_ang, p.mu, p.dt, &p.wrenches, p.pts, opts);
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        let vals: Vec<String> = r.q_final.iter().copied().chain(r.contact_forces.iter().flat_map(|f| f.0)).map(|x| format!("{x:.9e}")).collect();
                        println!("{wall_ms:.4} {:.8e} {:.6e} {:.6e} {}", r.min_gap_m, shift.norm(), turn.to_degrees(), vals.join(" "));
                    }
                }
                "push" => {
                    // Stdin protocol of `mit_push`. Stdout: final_x final_y final_th min_gap_m steps_per_sec wall_ms
                    // newton_iters steps median_contact_gap_m (NaN if the pusher never came within d_hat).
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
                        let n = nums[6] as usize;
                        let tips: Vec<[f64; 2]> =
                            (0..n).map(|k| [nums[7 + 2 * k], nums[8 + 2 * k]]).collect();
                        let t0 = Instant::now();
                        let (res, stats) = scene::world_planar_push(
                            [nums[0], nums[1]],
                            nums[2],
                            &tips,
                            nums[3],
                            [0.045, 0.045],
                            0.837,
                            0.00475,
                            nums[4],
                            nums[5],
                            opts,
                        );
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        println!(
                            "{:.8} {:.8} {:.8} {:.8e} {:.2} {:.4} {} {} {:.8e}",
                            res.final_xy[0], res.final_xy[1], res.final_theta, res.min_gap_m, res.steps_per_sec, wall_ms,
                            stats.newton_iters, stats.steps, res.median_contact_gap_m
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
                        let nums: Vec<f64> = line
                            .split_whitespace()
                            .map(|s| s.parse::<f64>().unwrap())
                            .collect();
                        if nums.len() < 14 {
                            continue;
                        }
                        let n = nums[11] as usize;
                        let tips: Vec<[f64; 2]> = (0..n)
                            .map(|k| [nums[12 + 2 * k], nums[13 + 2 * k]])
                            .collect();
                        let t0 = Instant::now();
                        let (e, g, f, stats) = scene::world_push_grad(
                            [nums[0], nums[1]],
                            nums[2],
                            &tips,
                            nums[3],
                            nums[4],
                            nums[5],
                            nums[6],
                            [nums[7], nums[8], nums[9]],
                            nums[10],
                            opts,
                            mode,
                        );
                        println!(
                            "{:.10e} {:.10e} {:.10e} {:.8} {:.8} {:.8} {} {} {:.2}",
                            e,
                            g[0],
                            g[1],
                            f[0],
                            f[1],
                            f[2],
                            stats.newton_iters,
                            stats.steps,
                            t0.elapsed().as_secs_f64() * 1e3
                        );
                    }
                }
                "leaning_body" => {
                    // Stdin line (table z = 0, wall x = 0; body frame at the centre of mass, j = second moments):
                    // px py pz r00..r22 mass jx jy jz mu_s mu_k dt duration_s settle_steps N x0 y0 z0 ...
                    // The World adapts its own steps; dt only sets the settle time.
                    // Stdout line: wall_ms min_gap_m q_settled(12) q_final(12) newton_iters
                    let stdin = io::stdin();
                    for line in stdin.lock().lines() {
                        let v: Vec<f64> = line
                            .unwrap()
                            .split_whitespace()
                            .map(|s| s.parse::<f64>().unwrap())
                            .collect();
                        let rot =
                            Mat3([[v[3], v[4], v[5]], [v[6], v[7], v[8]], [v[9], v[10], v[11]]]);
                        let n = v[21] as usize;
                        let pts: Vec<Vec3> = (0..n)
                            .map(|k| Vec3::new(v[22 + 3 * k], v[23 + 3 * k], v[24 + 3 * k]))
                            .collect();
                        let settle_s = v[20] * v[18];
                        let t0 = Instant::now();
                        let r = scene::world_leaning_body(
                            Vec3::new(v[0], v[1], v[2]),
                            rot,
                            v[12],
                            [v[13], v[14], v[15]],
                            v[16],
                            v[17],
                            settle_s,
                            v[19],
                            pts,
                            opts,
                        );
                        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                        let fmt = |q: &[f64; 12]| q.iter().map(|x| format!("{x:.10e}")).collect::<Vec<_>>().join(" ");
                        println!("{wall_ms:.4} {:.8e} {} {} {}", r.2, fmt(&r.0), fmt(&r.1), r.3);
                    }
                }
                other => panic!("unknown world scene {other:?}"),
            }
        }
        "linkage" => {
            // 2F-140 pad poses as a function of the drive state. Stdin: one pad gap (m) per line.
            // Stdout: driver_angle mid_xyz right_pad_xyz left_pad_xyz right_pad_normal_xyz loop_residual
            // (gripper base frame; gaps beyond the linkage's open gap clamp to fully open).
            let table = GapTable::new();
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let gap: f64 = line
                    .expect("stdin read failed")
                    .trim()
                    .parse()
                    .expect("gap must be a number");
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
                let mesh_name = tok
                    .next()
                    .expect("real_replay_world: part mesh name")
                    .to_string();
                let v: Vec<f64> = tok
                    .map(|s| {
                        s.parse::<f64>()
                            .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
                    })
                    .collect();
                assert!(v.len() >= 15, "real_replay_world: header too short");
                let p = DriveParams {
                    delay_s: v[0],
                    v_close: v[1],
                    v_open: v[2],
                    accel: v[3],
                    stroke_m: v[4],
                    squeeze_m: 0.0,
                    force_n: v[5],
                };
                let wp = WorldReplayParams {
                    pad_e: v[6],
                    mu: v[7],
                    table_z: v[8],
                    part_density: v[9],
                    part_spacing: v[10],
                    opts,
                };
                let (substeps, opening0, nw, n) =
                    (v[11] as usize, v[12], v[13] as usize, v[14] as usize);
                assert_eq!(
                    v.len(),
                    15 + 6 * nw + 8 * n,
                    "real_replay_world: expected {nw} windows and {n} frames"
                );
                let windows: Vec<PartWindow> = (0..nw)
                    .map(|i| {
                        let r = &v[15 + 6 * i..21 + 6 * i];
                        PartWindow {
                            start: r[0] as usize,
                            end: r[1] as usize,
                            pos: Vec3([r[2], r[3], r[4]]),
                            rot: Mat3::rot_z(r[5]),
                        }
                    })
                    .collect();
                let o = 15 + 6 * nw;
                let frames: Vec<Frame> = (0..n)
                    .map(|k| {
                        let r = &v[o + 8 * k..o + 8 * k + 8];
                        Frame {
                            q: [r[0], r[1], r[2], r[3], r[4], r[5]],
                            cmd: r[6],
                            part_width: r[7],
                            part_pos: Vec3::ZERO,
                            supported: false,
                        }
                    })
                    .collect();
                let mesh = scene::rc_asset_mesh(&mesh_name);
                let t0 = Instant::now();
                let out = replay_episode_world(
                    &frames, 20.0, p, &mesh, &windows, wp, opening0, substeps, &table,
                );
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut cols = vec![
                    format!("{wall_ms:.4}"),
                    format!("{:.4}", out.world_s),
                    out.world_frames.to_string(),
                    out.world_steps.to_string(),
                ];
                cols.extend(out.opening.iter().map(|o| format!("{o:.7}")));
                cols.extend(
                    out.held
                        .iter()
                        .map(|&h| if h { "1".to_string() } else { "0".to_string() }),
                );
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
                    .map(|s| {
                        s.parse::<f64>()
                            .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
                    })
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
                let part = PartPhysics {
                    mass: v[7],
                    mu: v[8],
                    half_height: v[9],
                };
                let (substeps, opening0, want_tips, n) =
                    (v[10] as usize, v[11], v[12] > 0.5, v[13] as usize);
                assert_eq!(
                    v.len(),
                    14 + 12 * n,
                    "real_replay: expected {n} frames of 12 values"
                );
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
                let out = replay_episode(
                    &frames, 20.0, p, part, opening0, substeps, &table, want_tips,
                );
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let mut cols = vec![format!("{wall_ms:.4}")];
                cols.extend(out.opening.iter().map(|o| format!("{o:.7}")));
                cols.extend(
                    out.held
                        .iter()
                        .map(|&h| if h { "1".to_string() } else { "0".to_string() }),
                );
                for t in &out.fingertip {
                    cols.extend(t.0.iter().map(|c| format!("{c:.7}")));
                }
                println!("{}", cols.join(" "));
            }
        }

        "spread_ring" => {
            // Guarded ring insertion spread (benchmarks/spread.py). One attempt per stdin line:
            // start_height hold_s dt K then K samples of
            // clearance chamfer floor_depth mu kp_xy kp_z kd f_stop v_down offset_x offset_y.
            // Stdout per attempt: wall_ms, then K x (depth_m peak_fz_n final_x final_y min_gap_m).
            let mut opts = SolverOptions::from_kv(&args[2..]);
            opts.multi_fidelity = None;
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.expect("stdin read failed");
                let v: Vec<f64> = line
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<f64>()
                            .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
                    })
                    .collect();
                let k = v[3] as usize;
                assert_eq!(
                    v.len(),
                    4 + 11 * k,
                    "spread_ring: expected {k} samples of 11 values"
                );
                let samples: Vec<RingSample> = (0..k)
                    .map(|i| {
                        let s = &v[4 + 11 * i..15 + 11 * i];
                        RingSample {
                            params: RingParams {
                                clearance: s[0],
                                chamfer: s[1],
                                floor_depth: s[2],
                                mu: s[3],
                                kp_xy: s[4],
                                kp_z: s[5],
                                kd: s[6],
                                f_stop: s[7],
                                v_down: s[8],
                            },
                            offset: [s[9], s[10]],
                        }
                    })
                    .collect();
                let t0 = Instant::now();
                let res = scene::world_ring_insertion_spread(v[0], v[1], v[2], &samples, opts);
                let mut cols = vec![format!("{:.4}", t0.elapsed().as_secs_f64() * 1e3)];
                for r in &res {
                    cols.push(format!(
                        "{:.7e} {:.5} {:.7e} {:.7e} {:.4e}",
                        r.depth_m, r.peak_fz_n, r.final_xy[0], r.final_xy[1], r.min_gap_m
                    ));
                }
                println!("{}", cols.join(" "));
            }
        }
        "spread_push" => {
            // Push spread (benchmarks/spread.py): one scenario per stdin line,
            // obj_x obj_y obj_th dt N tip_x0 tip_y0 ... K then K samples of
            // mu_static mu_kinetic v_stribeck mu_pusher dx dy dtheta (table friction, pusher friction, placement).
            // Stdout per scenario: wall_ms, then K x (final_x final_y final_th min_gap_m). Solver options as key=value args.
            let opts = SolverOptions::from_kv(&args[2..]);
            let stdin = io::stdin();
            for line in stdin.lock().lines() {
                let line = line.expect("stdin read failed");
                let v: Vec<f64> = line
                    .split_whitespace()
                    .map(|s| {
                        s.parse::<f64>()
                            .unwrap_or_else(|e| panic!("bad number {s:?}: {e}"))
                    })
                    .collect();
                let n = v[4] as usize;
                let tips: Vec<[f64; 2]> = (0..n).map(|k| [v[5 + 2 * k], v[6 + 2 * k]]).collect();
                let k_at = 5 + 2 * n;
                let k = v[k_at] as usize;
                assert_eq!(
                    v.len(),
                    k_at + 1 + 7 * k,
                    "spread_push: expected {k} samples of 7 values"
                );
                let samples: Vec<PushSample> = (0..k)
                    .map(|i| {
                        let s = &v[k_at + 1 + 7 * i..k_at + 8 + 7 * i];
                        PushSample {
                            table: FrictionParams {
                                mu_static: s[0],
                                mu_kinetic: s[1],
                                v_stribeck: s[2],
                                eps_v: 2.0e-4,
                            },
                            mu_pusher: s[3],
                            offset: [s[4], s[5], s[6]],
                        }
                    })
                    .collect();
                let t0 = Instant::now();
                let res = scene::world_planar_push_spread(
                    [v[0], v[1]],
                    v[2],
                    &tips,
                    v[3],
                    [0.045, 0.045],
                    0.837,
                    0.00475,
                    &samples,
                    opts,
                );
                let mut cols = vec![format!("{:.4}", t0.elapsed().as_secs_f64() * 1e3)];
                for r in &res {
                    cols.push(format!(
                        "{:.8} {:.8} {:.8} {:.6e}",
                        r.final_xy[0], r.final_xy[1], r.final_theta, r.min_gap_m
                    ));
                }
                println!("{}", cols.join(" "));
            }
        }
        "throughput_batch" => throughput_batch(),
        "ultibench_leaning_batch" => ultibench_leaning_batch(),
        "pool_ablation" => pool_ablation(),
        "world_batch" => world_batch(),
        "leaning_batch" => leaning_batch(args[2].parse().unwrap(), args[3].parse().unwrap()),
        other => panic!("unknown mode: {other}"),
    }
}

/// Tilt of the body's local z axis from world z, degrees.
/// One stdin line of `peg_rollout` (legacy mode and World scene; the layout is in the legacy mode's comment).
struct PegLine {
    /// Hex socket, then the table plane.
    geoms: [ContactGeometry; 2],
    pos: Vec3,
    rot: Mat3,
    vel: Vec3,
    w: Vec3,
    mass: f64,
    j: [f64; 3],
    c_lin: f64,
    c_ang: f64,
    mu: f64,
    dt: f64,
    /// Per record: commanded (force, torque), world frame, at the centre of mass.
    wrenches: Vec<(Vec3, Vec3)>,
    pts: Vec<Vec3>,
}

fn parse_peg_line(v: &[f64]) -> PegLine {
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
    let wrenches = (0..h)
        .map(|k| (Vec3::new(v[ow + 6 * k], v[ow + 6 * k + 1], v[ow + 6 * k + 2]), Vec3::new(v[ow + 6 * k + 3], v[ow + 6 * k + 4], v[ow + 6 * k + 5])))
        .collect();
    PegLine { geoms, pos: Vec3::new(v[o], v[o + 1], v[o + 2]), rot, vel, w, mass, j, c_lin, c_ang, mu, dt, wrenches, pts }
}

/// A recorded start pose can sit inside ultisim's rigid analytic pocket by a fraction of a mm (sensor
/// and geometry error; a tilted peg wedged between opposite walls). Project it out with small rigid
/// moves (translation plus rotation about the centre of mass) until every point clears 0.5 d_hat.
/// Returns the total translation and rotation (rad).
fn project_out_of_contact(body_q: &mut [f64; 12], pts: &[Vec3], geoms: &[ContactGeometry], d_hat: f64) -> (Vec3, f64) {
    let mut shift = Vec3::ZERO;
    let mut turn = 0.0_f64;
    for _ in 0..400 {
        let q = *body_q;
        let a = AffineBody::mat_a(&q);
        let mut dp = Vec3::ZERO;
        let mut dth = Vec3::ZERO;
        let mut n_bad = 0usize;
        for &lp in pts {
            let r = a.mul_vec(lp);
            for g in geoms {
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
                body_q[3 + 3 * c..6 + 3 * c].copy_from_slice(&a_new.col(c).0);
            }
        }
        for i in 0..3 {
            body_q[i] += dp.0[i];
        }
        shift = shift + dp;
        turn += ang;
    }
    (shift, turn)
}

fn print_seat(r: &scene::WorldSeatResult) {
    println!(
        "{{\"seat_depth_mm\": {:e}, \"floor_clearance_mm\": {:e}, \"lateral_mm\": {:e}, \"tilt_deg\": {:e}, \"rest_gap_max_m\": {:e}, \"min_gap_m\": {:e}, \"support_ratio\": {:e}, \"speed\": {:e}, \"wall_s\": {:e}, \"steps\": {}, \"newton_iters\": {}}}",
        r.seat_depth_mm, r.floor_clearance_mm, r.lateral_mm, r.tilt_deg, r.rest_gap_max_m, r.min_gap_m, r.support_ratio, r.speed, r.wall_s, r.steps, r.newton_iters
    );
}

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

fn run_batch(
    kind: SceneKind,
    n: usize,
    cfg: BatchConfig,
    steps: usize,
    per_dispatch: usize,
    record: bool,
) -> Run {
    let mut runs: Vec<Run> = (0..REPEATS)
        .map(|_| run_batch_once(kind, n, cfg, steps, per_dispatch, record))
        .collect();
    for r in &runs[1..] {
        assert_eq!(r.final_q, runs[0].final_q, "batch run is not deterministic");
    }
    runs.sort_by(|a, b| a.env_steps_per_s.total_cmp(&b.env_steps_per_s));
    runs.swap_remove(REPEATS / 2)
}

fn run_batch_once(
    kind: SceneKind,
    n: usize,
    cfg: BatchConfig,
    steps: usize,
    per_dispatch: usize,
    record: bool,
) -> Run {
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
            traj.push(
                (0..n)
                    .map(|i| {
                        let q = batch.q(i);
                        [q[0], q[1], q[2], tilt_deg(&q)]
                    })
                    .collect(),
            );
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
            r.final_q
                .iter()
                .map(|q| (q[0] * q[0] + q[1] * q[1]).sqrt() * 1e3)
                .sum::<f64>()
                / n
        }
        SceneKind::LeaningBolt { .. } => {
            let first = &r.traj[4];
            let last = r.traj.last().unwrap();
            first
                .iter()
                .zip(last)
                .map(|(a, b)| (a[3] - b[3]).abs())
                .sum::<f64>()
                / n
        }
    }
}

fn throughput_batch() {
    let max_threads = bench_threads();
    let scenes: [(&str, SceneKind, usize, usize); 2] = [
        (
            "chamfer_hole",
            SceneKind::ChamferHole { jitter_m: 0.0015 },
            16,
            80,
        ),
        (
            "leaning_bolt",
            SceneKind::LeaningBolt {
                lean_deg: 8.0,
                jitter_deg: 3.0,
            },
            10,
            1200,
        ),
    ];
    let mut out = Vec::new();
    for &(name, kind, newton, steps) in &scenes {
        let fast = BatchConfig {
            threads: max_threads,
            layout: Layout::Soa,
            max_newton: newton,
            chunk: 8,
            pool: true,
        };
        let reference = BatchConfig {
            threads: 1,
            layout: Layout::Aos,
            max_newton: newton,
            chunk: 0,
            pool: false,
        };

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
            (
                "reference",
                "threads=1, AoS, no chunking, 1 step per dispatch",
                reference,
                1,
            ),
            ("full_fast", "all optimisations on", fast, 1),
            (
                "full_fast_minus_threads",
                "remove: threads -> 1",
                BatchConfig { threads: 1, ..fast },
                1,
            ),
            (
                "full_fast_minus_soa",
                "remove: SoA -> AoS",
                BatchConfig {
                    layout: Layout::Aos,
                    ..fast
                },
                1,
            ),
            (
                "full_fast_minus_dynamic_chunks",
                "remove: dynamic 8-env chunks -> one static chunk per thread",
                BatchConfig { chunk: 0, ..fast },
                1,
            ),
            (
                "full_fast_minus_pool",
                "remove: persistent thread pool -> threads spawned every step",
                BatchConfig {
                    pool: false,
                    ..fast
                },
                1,
            ),
            (
                "reference_plus_threads",
                "add: threads (static chunks, spawned every step)",
                BatchConfig {
                    threads: max_threads,
                    ..reference
                },
                1,
            ),
            (
                "reference_plus_threads_dynamic",
                "add: threads with dynamic chunks",
                BatchConfig {
                    threads: max_threads,
                    chunk: 8,
                    ..reference
                },
                1,
            ),
            (
                "reference_plus_soa",
                "add: SoA",
                BatchConfig {
                    layout: Layout::Soa,
                    ..reference
                },
                1,
            ),
            (
                "full_fast_open_loop",
                "extra: whole episode in one dispatch (open loop, no per-step sync)",
                fast,
                steps,
            ),
            (
                "full_fast_shortcut_newton",
                "extra shortcut: max Newton iterations cut to a third",
                BatchConfig {
                    max_newton: shortcut_newton,
                    ..fast
                },
                1,
            ),
        ];
        let ref_metric = ground_truth_metric(kind, &ref_run);
        // Interleave repeats across variants so drifting background load hits every variant alike.
        let mut reps: Vec<Vec<Run>> = variants.iter().map(|_| Vec::new()).collect();
        for _ in 0..REPEATS {
            for (j, &(_, _, cfg, per_dispatch)) in variants.iter().enumerate() {
                reps[j].push(run_batch_once(
                    kind,
                    n_ab,
                    cfg,
                    steps,
                    per_dispatch,
                    per_dispatch == 1,
                ));
            }
        }
        let medians: Vec<Run> = reps
            .into_iter()
            .map(|mut v| {
                v.sort_by(|a, b| a.env_steps_per_s.total_cmp(&b.env_steps_per_s));
                v.swap_remove(REPEATS / 2)
            })
            .collect();
        let ref_speed = medians[0].env_steps_per_s;
        let mut rows = Vec::new();
        for ((label, what, cfg, per_dispatch), r) in variants.into_iter().zip(medians) {
            let (dp, dt) = if per_dispatch == 1 {
                traj_diff(&r, &ref_run)
            } else {
                (f64::NAN, f64::NAN)
            };
            let final_dp = r
                .final_q
                .iter()
                .zip(&ref_run.final_q)
                .map(|(a, b)| {
                    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
                        * 1e3
                })
                .fold(0.0f64, f64::max);
            let bitwise = r.final_q == ref_run.final_q;
            let metric = if per_dispatch == 1 {
                format!("{:.6}", ground_truth_metric(kind, &r))
            } else {
                "null".into()
            };
            rows.push(format!(
                "{{\"variant\": \"{label}\", \"what\": \"{what}\", \"threads\": {}, \"layout\": \"{:?}\", \"chunk\": {}, \"pool\": {}, \"max_newton\": {}, \"steps_per_dispatch\": {per_dispatch}, \"env_steps_per_s\": {:.1}, \"speedup_vs_reference\": {:.3}, \"bytes_per_env\": {}, \"bitwise_equal_final_state\": {bitwise}, \"max_traj_pos_diff_mm\": {}, \"max_traj_tilt_diff_deg\": {}, \"max_final_pos_diff_mm\": {:.6e}, \"ground_truth_metric\": {metric}, \"min_clearance_mm\": {:.4}}}",
                cfg.threads, cfg.layout, cfg.chunk, cfg.pool, cfg.max_newton, r.env_steps_per_s, r.env_steps_per_s / ref_speed,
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
    let tilts = [
        2.0, 3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 17.5, 19.0, 20.0,
    ];
    let max_threads = bench_threads();
    let configs = [
        (
            "reference",
            BatchConfig {
                threads: 1,
                layout: Layout::Aos,
                max_newton: 10,
                chunk: 0,
                pool: false,
            },
        ),
        (
            "full_fast",
            BatchConfig {
                threads: max_threads,
                layout: Layout::Soa,
                max_newton: 10,
                chunk: 1,
                pool: true,
            },
        ),
        (
            "full_fast_shortcut_newton",
            BatchConfig {
                threads: max_threads,
                layout: Layout::Soa,
                max_newton: 3,
                chunk: 1,
                pool: true,
            },
        ),
    ];
    let mut rows = Vec::new();
    for (label, cfg) in configs {
        let kind = SceneKind::LeaningBolt {
            lean_deg: 0.0,
            jitter_deg: 0.0,
        };
        let mut batch = AbdBatch::new(
            AbdScene::new(kind),
            tilts.len(),
            BatchConfig {
                max_newton: 16,
                ..cfg
            },
            0,
        );
        for (i, &lean) in tilts.iter().enumerate() {
            let q = AbdScene::new(SceneKind::LeaningBolt {
                lean_deg: lean,
                jitter_deg: 0.0,
            })
            .initial_q(0);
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
        let drift: Vec<f64> = (0..tilts.len())
            .map(|i| (tilt_deg(&batch.q(i)) - init[i]).abs())
            .collect();
        if label == "reference" {
            for (&lean, &d) in tilts.iter().zip(&drift) {
                let want = SimWorld::run_leaning_bolt_test(lean, 60.0, 0.05).drift_deg;
                assert!(
                    (d - want).abs() < 1e-12,
                    "batch reference drifts {d} at {lean} deg, serial {want}"
                );
            }
        }
        let sim: Vec<f64> = drift
            .iter()
            .map(|d| 100.0 * (1.0 - d / 10.0).max(0.0))
            .collect();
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

#[repr(C)]
struct Timeval {
    sec: i64,
    usec: i32,
}
#[repr(C)]
struct Rusage {
    utime: Timeval,
    stime: Timeval,
    rest: [i64; 14],
}
extern "C" {
    fn getrusage(who: i32, usage: *mut Rusage) -> i32;
}

/// User + system CPU seconds of this process so far (all threads).
fn cpu_seconds() -> f64 {
    let mut r = Rusage {
        utime: Timeval { sec: 0, usec: 0 },
        stime: Timeval { sec: 0, usec: 0 },
        rest: [0; 14],
    };
    // SAFETY: plain libc call writing into a correctly sized struct (macOS struct rusage, RUSAGE_SELF = 0).
    let rc = unsafe { getrusage(0, &mut r) };
    assert_eq!(rc, 0, "getrusage failed");
    let tv = |t: &Timeval| t.sec as f64 + t.usec as f64 * 1e-6;
    tv(&r.utime) + tv(&r.stime)
}

/// Closed loop (one dispatch per 50 ms step) with threads spawned per step vs a persistent pool, against
/// open loop (one dispatch per episode). Leaning bolt, 200 steps; minimum wall time of `reps` interleaved
/// runs, plus process CPU time (user + system), which counts thread creation and wake-up work whatever the
/// background load. Then the bare dispatch cost: empty jobs, one per thread.
fn pool_ablation() {
    let threads = bench_threads();
    let kind = SceneKind::LeaningBolt {
        lean_deg: 8.0,
        jitter_deg: 3.0,
    };
    let steps = 200;
    let reps = 7;
    let fast = BatchConfig {
        threads,
        layout: Layout::Soa,
        max_newton: 10,
        chunk: 8,
        pool: true,
    };
    let variants: [(&str, BatchConfig, usize); 3] = [
        (
            "spawn_per_step",
            BatchConfig {
                pool: false,
                ..fast
            },
            1,
        ),
        ("pool_per_step", fast, 1),
        ("open_loop", fast, steps),
    ];
    let mut rows = Vec::new();
    for &n in &[64usize, 256, 1024, 4096] {
        let mut best = [f64::INFINITY; 3];
        let mut cpu = [f64::INFINITY; 3];
        let mut finals: Vec<Vec<[f64; 12]>> = vec![Vec::new(); 3];
        for _ in 0..reps {
            for (j, &(_, cfg, per)) in variants.iter().enumerate() {
                let mut batch = AbdBatch::new(AbdScene::new(kind), n, cfg, 1000);
                let (t0, c0) = (Instant::now(), cpu_seconds());
                let mut done = 0;
                while done < steps {
                    let k = per.min(steps - done);
                    batch.step_n(k);
                    done += k;
                }
                best[j] = best[j].min(t0.elapsed().as_secs_f64());
                cpu[j] = cpu[j].min(cpu_seconds() - c0);
                finals[j] = (0..n).map(|i| batch.q(i)).collect();
            }
        }
        assert!(
            finals[1] == finals[0] && finals[2] == finals[0],
            "pool changed results"
        );
        let fmt: Vec<String> = variants.iter().enumerate().map(|(j, &(name, _, per))| {
            format!(
                "\"{name}\": {{\"dispatches\": {}, \"wall_s\": {:.5}, \"env_steps_per_s\": {:.1}, \"cpu_s\": {:.5}}}",
                steps.div_ceil(per), best[j], (n * steps) as f64 / best[j], cpu[j]
            )
        }).collect();
        rows.push(format!(
            "{{\"n_envs\": {n}, {}, \"wall_spawn_over_open_loop\": {:.3}, \"wall_pool_over_open_loop\": {:.3}, \"cpu_spawn_over_open_loop\": {:.3}, \"cpu_pool_over_open_loop\": {:.3}}}",
            fmt.join(", "), best[0] / best[2], best[1] / best[2], cpu[0] / cpu[2], cpu[1] / cpu[2]
        ));
    }
    // Bare dispatch: `threads` empty jobs, 2000 dispatches; min and median latency per dispatch.
    let pool = ultisim::batch::Pool::new(threads);
    let mut bare = Vec::new();
    for (name, use_pool) in [("spawn", false), ("pool", true)] {
        let mut lat = Vec::with_capacity(2000);
        let c0 = cpu_seconds();
        for _ in 0..2000 {
            let t0 = Instant::now();
            ultisim::batch::dispatch_jobs(
                use_pool.then_some(&pool),
                (0..threads).collect(),
                threads,
                |j: usize| {
                    std::hint::black_box(j);
                },
            );
            lat.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let cpu_us = (cpu_seconds() - c0) / 2000.0 * 1e6;
        lat.sort_by(f64::total_cmp);
        bare.push(format!(
            "\"{name}\": {{\"min_us\": {:.1}, \"median_us\": {:.1}, \"cpu_us_per_dispatch\": {cpu_us:.1}}}",
            lat[0], lat[1000]
        ));
    }
    println!(
        "{{\"scene\": \"leaning bolt, 200 steps of 50 ms\", \"threads\": {threads}, \"timing\": \"minimum of {reps} interleaved runs (wall time and process CPU time of step calls), bitwise equal results\", \"rows\": [{}], \"bare_dispatch_{threads}_empty_jobs\": {{{}}}}}",
        rows.join(", "), bare.join(", ")
    );
}

/// World environments through `WorldBatch` (persistent pool, one env per job), 1 s of simulated time in
/// 50 ms control steps, against advancing the same Worlds one after the other on one thread. Minimum
/// wall time of 3 runs; work counts (World steps, Newton iterations) are summed over environments.
fn world_batch() {
    use ultisim::batch::WorldBatch;
    use ultisim::scene::{hole_insertion_world, leaning_bolt_world};
    use ultisim::world::World;
    let threads = bench_threads();
    let opts = SolverOptions::fast();
    let frac = |e: usize| ((e * 7919) % 1000) as f64 / 999.0 * 2.0 - 1.0;
    let scenes: [(&str, Box<dyn Fn(usize) -> World>); 2] = [
        (
            "leaning_bolt",
            Box::new(move |e| leaning_bolt_world(8.0 + 3.0 * frac(e), opts)),
        ),
        (
            "bolt_in_hole",
            Box::new(move |_| hole_insertion_world(false, [0.0, 0.0], opts)),
        ),
    ];
    let steps = 20;
    let mut out = Vec::new();
    for (name, make) in &scenes {
        let mut rows = Vec::new();
        for &n in &[1usize, 4, 16, 64, 256, 1024] {
            let states: Vec<_> = (0..n).map(|e| make(e).snapshot()).collect();
            let mut best = f64::INFINITY;
            let mut last = None;
            for _ in 0..3 {
                let mut batch = WorldBatch::new(make(0), states.clone(), threads, 1, true);
                let t0 = Instant::now();
                for k in 1..=steps {
                    batch.advance_to(k as f64 * 0.05);
                }
                best = best.min(t0.elapsed().as_secs_f64());
                last = Some(batch);
            }
            let batch = last.unwrap();
            let serial = if n <= 64 {
                let mut s_best = f64::INFINITY;
                let mut equal = true;
                for _ in 0..3 {
                    let t0 = Instant::now();
                    let fin: Vec<_> = (0..n)
                        .map(|e| {
                            let mut w = make(e);
                            for k in 1..=steps {
                                w.advance_to(k as f64 * 0.05);
                            }
                            w.snapshot()
                        })
                        .collect();
                    s_best = s_best.min(t0.elapsed().as_secs_f64());
                    equal &= fin == batch.states;
                }
                format!("\"serial_one_thread_env_steps_per_s\": {:.1}, \"batch_speedup_vs_serial\": {:.2}, \"bitwise_equal_to_serial\": {equal}", (n * steps) as f64 / s_best, s_best / best)
            } else {
                "\"serial_one_thread_env_steps_per_s\": null".into()
            };
            let world_steps: usize = batch.states.iter().map(|s| s.stats.steps).sum();
            let newton: usize = batch.states.iter().map(|s| s.stats.newton_iters).sum();
            rows.push(format!(
                "{{\"n_envs\": {n}, \"wall_s\": {best:.4}, \"env_control_steps_per_s\": {:.1}, \"world_steps\": {world_steps}, \"newton_iters\": {newton}, \"world_steps_per_s\": {:.1}, \"bytes_per_env\": {}, \"total_state_bytes\": {}, {serial}}}",
                (n * steps) as f64 / best, world_steps as f64 / best, batch.bytes_per_env(), batch.bytes_per_env() * n
            ));
        }
        out.push(format!("\"{name}\": [{}]", rows.join(", ")));
    }
    println!(
        "{{\"what\": \"WorldBatch, SolverOptions::fast, 1 s simulated in 50 ms control steps (adaptive inner steps), {threads} threads on the persistent pool\", \"timing\": \"minimum of 3 runs\", {}}}",
        out.join(", ")
    );
}

/// Worker threads: `ULTISIM_THREADS` when set (so every simulator gets the same explicit CPU count),
/// else every core the OS reports.
fn bench_threads() -> usize {
    match std::env::var("ULTISIM_THREADS") {
        Ok(v) => v
            .parse()
            .expect("ULTISIM_THREADS must be a positive integer"),
        Err(_) => std::thread::available_parallelism()
            .expect("available_parallelism")
            .get(),
    }
}

/// Leaning bolt (8 deg +- 3 deg past tip-over), `n` environments for `steps` 50 ms steps on
/// `bench_threads()` threads (pool, SoA, dynamic 8-env chunks; one thread: the serial path). Prints
/// construction time, stepping wall time after the first 5 steps (as the other simulators), and the creep (mean |tilt change| from step 5 to the end).
fn leaning_batch(n: usize, steps: usize) {
    let threads = bench_threads();
    let kind = SceneKind::LeaningBolt {
        lean_deg: 8.0,
        jitter_deg: 3.0,
    };
    let cfg = BatchConfig {
        threads,
        layout: Layout::Soa,
        max_newton: 10,
        chunk: 8,
        pool: threads > 1,
    };
    let t0 = Instant::now();
    let mut batch = AbdBatch::new(AbdScene::new(kind), n, cfg, 1000);
    let init_s = t0.elapsed().as_secs_f64();
    batch.step_n(5);
    let tilt5: Vec<f64> = (0..n).map(|i| tilt_deg(&batch.q(i))).collect();
    let t1 = Instant::now();
    for _ in 5..steps {
        batch.step();
    }
    let wall = t1.elapsed().as_secs_f64();
    let creep = (0..n)
        .map(|i| (tilt_deg(&batch.q(i)) - tilt5[i]).abs())
        .sum::<f64>()
        / n as f64;
    println!(
        "{{\"simulator\": \"ultisim\", \"n_envs\": {n}, \"threads\": {threads}, \"control_steps\": {steps}, \"init_s\": {init_s:.6}, \"wall_s_after_step_5\": {wall:.6}, \"env_steps_per_s\": {:.1}, \"mean_abs_tilt_change_deg\": {creep:.6}}}",
        (n * (steps - 5)) as f64 / wall
    );
}
