use std::collections::BTreeMap;
use std::io::{self, BufRead};
use std::time::Instant;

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
    let mut opts = Options::parse(args.get(2..).unwrap_or(&[]));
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
        other => panic!("unknown mode: {other}"),
    }
}
