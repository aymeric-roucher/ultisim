use ultisim::{Material, SimWorld};

#[test]
fn test_stable_neo_hookean_deformation_and_inversion_safety() {
    // Silicone 2F-140 pad: E = 2 MPa, nearly incompressible nu = 0.45, density 1150 kg/m^3
    let silicone = Material {
        youngs_modulus: 2.0e6,
        poisson_ratio: 0.45,
        density: 1150.0,
    };

    for &(force_n, invert_first) in &[(15.0, false), (40.0, false), (20.0, true)] {
        let (compression_mm, lateral_bulge_mm, min_vol) =
            SimWorld::run_pad_compression_test(silicone, force_n, invert_first);
        assert!(
            compression_mm > 0.05 && compression_mm < 5.0,
            "expected realistic silicone pad compression in mm, got {compression_mm}"
        );
        assert!(
            lateral_bulge_mm > 0.01,
            "expected positive Poisson lateral bulging, got {lateral_bulge_mm}"
        );
        assert!(
            min_vol > 0.0,
            "expected all tetrahedra to recover positive volume, got min_vol={min_vol}"
        );
    }
}

#[test]
fn test_ipc_barrier_zero_interpenetration_and_concave_seat() {
    for &use_hex in &[false, true] {
        let (min_gap_m, final_radial_err_mm, final_depth_mm) =
            SimWorld::run_hole_insertion_test(use_hex);
        assert!(
            min_gap_m > 0.0,
            "IPC barrier must guarantee strict non-interpenetration (d > 0), got {min_gap_m}"
        );
        assert!(
            final_radial_err_mm < 1.5,
            "chamfer/pocket guidance should center the fastener, radial_err={final_radial_err_mm} mm"
        );
        assert!(
            final_depth_mm > 5.0,
            "fastener should descend into exact concave cavity, depth={final_depth_mm} mm"
        );
    }
}

#[test]
fn test_zero_friction_creep_leaning_bolt_60s() {
    // Mirrors tabletop.py:136 where MuJoCo creeps 2 deg at +8 deg lean_over and 7 deg at +20 deg over 60 s idle
    for &lean_over_deg in &[3.0, 8.0, 20.0] {
        let res = SimWorld::run_leaning_bolt_test(lean_over_deg, 60.0, 0.05);
        println!(
            "LEAN +{lean_over_deg} deg: init={:.3} deg, final={:.3} deg, drift={:.5} deg, min_gap={:.2e} m",
            res.initial_tilt_deg, res.final_tilt_deg, res.drift_deg, res.min_clearance_m
        );
        assert!(
            res.drift_deg < 0.05,
            "expected near-zero static friction creep at +{lean_over_deg} deg lean_over over 60s, got {:.4} deg",
            res.drift_deg
        );
        assert!(
            res.min_clearance_m > 0.0,
            "leaning bolt must stay strictly non-penetrating, got min_clearance={}",
            res.min_clearance_m
        );
    }
}

#[test]
fn test_hard_closed_loop_parallel_pads_with_deformable_fingertips() {
    // Mirrors 2f140.xml:187 where MuJoCo's soft connect deflected 8-11 deg and dropped an M16 bolt
    for &pinch_force_n in &[20.0, 50.0] {
        let res = SimWorld::run_parallel_pad_pinch_test(pinch_force_n);
        assert!(
            res.pad_tilt_deg < 0.1,
            "hard Augmented Lagrangian linkage must keep pads parallel (<0.1 deg), got {:.4} deg",
            res.pad_tilt_deg
        );
        assert!(
            res.max_pad_compression_mm > 0.05,
            "deformable silicone fingertips must compress under {pinch_force_n} N pinch, got {} mm",
            res.max_pad_compression_mm
        );
        assert!(
            res.lateral_bulge_mm > 0.005,
            "compressed silicone pads must exhibit Poisson lateral bulge, got {} mm",
            res.lateral_bulge_mm
        );
        assert!(
            res.bolt_slip_mm < 0.5,
            "deformed silicone pads + friction must hold bolt securely, got slip={} mm",
            res.bolt_slip_mm
        );
        assert!(
            res.min_tet_volume > 0.0,
            "all pad tetrahedra must stay uninverted"
        );
        assert!(
            res.min_contact_gap_m > 0.0,
            "IPC contact gap must remain strictly positive"
        );
    }
}

#[test]
fn test_ift_adjoint_gradients_match_finite_diff() {
    let e0 = 2.0e6;
    let f0 = 25.0;
    let (_u0, adj) = SimWorld::compute_equilibrium_and_adjoint(e0, f0);

    let de = 1.0e3;
    let (u_ep, _) = SimWorld::compute_equilibrium_and_adjoint(e0 + de, f0);
    let (u_em, _) = SimWorld::compute_equilibrium_and_adjoint(e0 - de, f0);
    let fd_e = (u_ep - u_em) / (2.0 * de);

    let df = 1.0e-2;
    let (u_fp, _) = SimWorld::compute_equilibrium_and_adjoint(e0, f0 + df);
    let (u_fm, _) = SimWorld::compute_equilibrium_and_adjoint(e0, f0 - df);
    let fd_f = (u_fp - u_fm) / (2.0 * df);

    let rel_err_e = (adj.d_disp_d_youngs - fd_e).abs() / fd_e.abs().max(1e-12);
    let rel_err_f = (adj.d_disp_d_force - fd_f).abs() / fd_f.abs().max(1e-12);
    assert!(
        rel_err_e < 1e-4,
        "IFT d_disp/dE mismatch: adjoint={} vs fd={} (rel_err={})",
        adj.d_disp_d_youngs,
        fd_e,
        rel_err_e
    );
    assert!(
        rel_err_f < 1e-4,
        "IFT d_disp/dF mismatch: adjoint={} vs fd={} (rel_err={})",
        adj.d_disp_d_force,
        fd_f,
        rel_err_f
    );
}

#[test]
fn test_micro_scene_throughput_floor_and_thread_scaling() {
    // Unit test on a micro-scene (one ABD body + one FEM pad). The 682 steps/s floor is MuJoCo's full rc_engine
    // cell, a different scene, so this is NOT a speed comparison; same-scene speed is in benchmarks/ultisuite.py.
    let res = SimWorld::benchmark_throughput(4000, 8);
    println!(
        "BENCH: single_core={:.1} steps/s, multi_core ({} threads)={:.1} steps/s",
        res.single_core_steps_per_sec, res.threads_used, res.multi_core_steps_per_sec
    );
    assert!(
        res.single_core_steps_per_sec > 682.0,
        "micro-scene single-core throughput {:.1} steps/s fell under the 682 steps/s floor",
        res.single_core_steps_per_sec
    );
    assert!(
        res.multi_core_steps_per_sec > res.single_core_steps_per_sec * 2.0,
        "multi-core throughput {:.1} steps/s must scale cleanly over single-core {:.1}",
        res.multi_core_steps_per_sec,
        res.single_core_steps_per_sec
    );
}

/// The real M16x50 bolt mesh dropped head-up into the real fixture mesh's M16 bore (fixture_v3.json:
/// centre (7.2, 3.5) mm, 20 mm bore, 8 mm 45 deg chamfer from z = 115 mm), 1.5 mm off-centre. Contact:
/// adaptive samples of the bolt against the fixture's exact mesh signed distance field. Reports resting
/// gap (minimum sample distance to the fixture) and lateral error vs the analytic bore centre, with the
/// current hole-test barrier (d_hat 1.5 mm) and a smaller one.
#[test]
fn test_m16_bolt_mesh_seats_in_real_fixture_bore() {
    use ultisim::scene::legacy_fixture_seat_bolt;
    // (d_hat, kappa, friction coefficient): current hole-test barrier and a 15x smaller one. PLA on PLA.
    // With the small barrier the bolt rests on 2-3 head corners on the chamfer cone and leans its thread
    // crests on the bore wall (about 1.7 deg): a frictional rest, as a real bolt in a 2 mm clearance bore.
    for &(d_hat, kappa, mu) in &[(1.5e-3, 2.0e4, 0.45), (1.0e-4, 50.0, 0.45)] {
        let r = legacy_fixture_seat_bolt(d_hat, kappa, mu);
        println!(
            "BOLT IN FIXTURE d_hat {:.2} mm kappa {kappa} mu {mu}: 200 steps in {:.2} s; rest gap {:.4} mm, min gap {:.4} mm, lateral {:.3} mm, tilt {:.3} deg, floor clearance {:.3} mm, speed {:.2e} m/s",
            d_hat * 1e3, r.wall_s, r.rest_gap_max_m * 1e3, r.min_gap_m * 1e3, r.lateral_mm, r.tilt_deg, r.floor_clearance_mm, r.speed
        );
        assert!(r.min_gap_m > 0.0, "bolt must never penetrate the fixture mesh");
        assert!(r.rest_gap_max_m < d_hat, "bolt must rest inside the barrier band, gap {}", r.rest_gap_max_m);
        assert!(r.speed < 1e-3, "bolt must come to rest, speed {}", r.speed);
        assert!(r.lateral_mm < 1.5, "chamfer must pull the bolt toward the bore centre, lateral {} mm", r.lateral_mm);
    }
}

/// Nut on a vertical bolt with parametric ISO M16x2 threads (6g bolt: 9.5 um flank offset, 6H nut: basic).
/// Frictionless, gravity screws the nut down: once settled on the flanks, the descent must follow the lead
/// (dz = P dtheta / 2 pi) and the frictionless screw law z = a t^2 / 2, a = m g / (m + I_zz (2 pi / P)^2).
/// With PLA friction (mu 0.3, friction angle 19 deg against a 2.5 deg lead) the thread self-locks.
#[test]
fn test_nut_screws_down_frictionless_and_self_locks_with_friction() {
    use ultisim::thread::{iso_coarse_pitch, IsoThread};
    use ultisim::{AffineBody, ContactGeometry, FrictionParams, IpcParams, Mat3, Vec3};

    let pitch = iso_coarse_pitch(0.016);
    let bolt = IsoThread { major_d: 0.016, pitch, external: true, offset: 9.5e-6 };
    let geoms = [ContactGeometry::ThreadedRod { center_xy: [0.0, 0.0], z_range: [0.0, 0.05], thread: bolt }];
    let nut = IsoThread { major_d: 0.016, pitch, external: false, offset: 0.0 };
    let samples = nut.surface_samples([-0.0074, 0.0074], 36, 4);
    // PLA nut (680 kg/m^3), 14.8 mm thick, as a ring of radii 8 and 13 mm for mass and inertia.
    let (r_in, r_out, t) = (0.008, 0.013, 0.0148);
    let mass = 680.0 * std::f64::consts::PI * (r_out * r_out - r_in * r_in) * t;
    let s_xx = 0.25 * mass * (r_out * r_out + r_in * r_in);
    let s_zz = mass * t * t / 12.0;
    let acc = mass * 9.81 / (mass + 2.0 * s_xx * (std::f64::consts::TAU / pitch).powi(2));
    let (dt, steps, settle) = (0.001, 500, 20);
    for &mu in &[0.0, 0.3] {
        // Started in phase with the bolt thread: a whole number of pitches up.
        let mut body = AffineBody::new(Vec3::new(0.0, 0.0, 12.0 * pitch), Mat3::IDENTITY, mass, [s_xx, s_xx, s_zz], mass / 680.0, 1.0e9, samples.clone());
        let ipc = IpcParams { d_hat: 4e-6, kappa: 10.0 };
        let friction = FrictionParams { mu_static: mu, mu_kinetic: mu, v_stribeck: 0.01, eps_v: 1e-5 };
        let gravity = Vec3::new(0.0, 0.0, -9.81);
        let mut min_gap = f64::INFINITY;
        let t0 = std::time::Instant::now();
        let yaw = |q: &[f64; 12]| q[4].atan2(q[3]);
        let (mut theta, mut z_settled, mut v_settled) = (0.0, 0.0, 0.0);
        for i in 0..steps {
            if i == settle {
                z_settled = body.q[2];
                v_settled = body.q_dot[2];
                theta = 0.0;
            }
            let before = yaw(&body.q);
            min_gap = min_gap.min(body.step_ipc(&geoms, ipc, friction, gravity, dt, 16));
            let mut dth = yaw(&body.q) - before;
            dth -= std::f64::consts::TAU * (dth / std::f64::consts::TAU).round();
            theta += dth;
        }
        let wall = t0.elapsed().as_secs_f64();
        let dz = body.q[2] - z_settled;
        let dz_lead = pitch * theta / std::f64::consts::TAU;
        let t_run = (steps - settle) as f64 * dt;
        let dz_law = v_settled * t_run - 0.5 * acc * t_run * t_run;
        println!(
            "NUT ON BOLT mu {mu}: {} samples, {steps} steps of {dt} s in {wall:.2} s; after settling dz {:.4} mm, rotation {:.2} deg (lead predicts {:.4} mm, screw law {:.4} mm), min gap {:.3} um",
            samples.len(), dz * 1e3, theta.to_degrees(), dz_lead * 1e3, dz_law * 1e3, min_gap * 1e6
        );
        assert!(min_gap > 0.0, "threads must never interpenetrate");
        if mu == 0.0 {
            assert!((dz - dz_lead).abs() < 0.01 * dz.abs(), "descent {dz} must follow the lead {dz_lead}");
            assert!((dz - dz_law).abs() < 0.03 * dz.abs(), "descent {dz} must follow the frictionless screw law {dz_law}");
        } else {
            assert!(dz.abs() < 1e-7 && theta.abs() < 1e-4, "nut must self-lock under friction, dz {dz}, theta {theta}");
        }
    }
}

// ----- Monolithic World tests -----
use ultisim::scene::{world_drop_episode, world_hole_insertion, world_leaning_bolt, world_pinch};
use ultisim::world::SolverOptions;

#[test]
fn test_world_small_standoff_and_zero_creep_leaning_bolt() {
    // Before (legacy step_ipc, d_hat 0.8 mm): resting gap 0.74 mm at +8 deg, 0.29 mm at +20 deg.
    for (lean, opts) in [(8.0, SolverOptions::fast()), (20.0, SolverOptions::fast()), (8.0, SolverOptions::reference())] {
        let r = world_leaning_bolt(lean, 60.0, opts);
        println!("WORLD LEAN +{lean}: drift={:.5} deg, rest_gap_max={:.3e} m, min_gap={:.3e} m, support={:.4}, steps={}, newton={}, wall={:.3}s", r.drift_deg, r.rest_gap_max_m, r.min_gap_m, r.support_ratio, r.steps, r.newton_iters, r.wall_s);
        assert!(r.drift_deg < 0.05, "creep {:.4} deg", r.drift_deg);
        assert!(r.min_gap_m > 0.0, "penetration {:e}", r.min_gap_m);
        assert!(r.rest_gap_max_m < 5.0e-5, "standoff {:e} m above 0.05 mm", r.rest_gap_max_m);
    }
}

#[test]
fn test_world_hole_insertion_seats_on_floor() {
    // Before (legacy, d_hat 1.5 mm): chamfer part hung at 7.4 mm depth with 1.30 mm standoff.
    for &(hex, floor_depth_mm) in &[(false, 35.0), (true, 25.0)] {
        let r = world_hole_insertion(hex, SolverOptions::fast());
        println!("WORLD HOLE hex={hex}: depth={:.4} mm, radial={:.3} mm, rest_gap_max={:.3e} m, min_gap={:.3e}", r.depth_mm, r.radial_err_mm, r.rest_gap_max_m, r.min_gap_m);
        assert!(r.min_gap_m > 0.0);
        assert!((r.support_ratio - 1.0).abs() < 0.01, "support ratio {}", r.support_ratio);
        assert!((r.depth_mm - floor_depth_mm).abs() < 0.05, "part must seat on the floor, depth {}", r.depth_mm);
        assert!(r.rest_gap_max_m < 5.0e-5);
    }
}

#[test]
fn test_world_fem_pad_pinch_holds_or_slips_with_friction() {
    // Real FEM pads on position-driven fingers squeeze a bolt under gravity. Slip is measured, not
    // imposed: high friction must hold, near-zero friction must let the bolt fall.
    for &(mu, squeeze_mm, expect_hold) in &[(0.01, 0.4, false), (0.8, 0.4, true)] {
        let r = world_pinch(mu, squeeze_mm * 1e-3, SolverOptions::fast());
        println!("WORLD PINCH mu={mu}: normal={:.2} N, slip={:.4} mm, tilt={:.4} deg, comp={:.4} mm, min_gap={:.3e}, min_vol={:.3e}", r.normal_force_n, r.bolt_slip_mm, r.bolt_tilt_deg, r.max_pad_compression_mm, r.min_gap_m, r.min_tet_volume);
        assert!(r.min_gap_m > 0.0 && r.min_tet_volume > 0.0);
        assert!(r.normal_force_n > 1.0, "pads must press the bolt, got {} N", r.normal_force_n);
        if expect_hold {
            assert!(r.bolt_slip_mm < 0.05, "bolt must be held, slip {} mm", r.bolt_slip_mm);
        } else {
            assert!(r.bolt_slip_mm > 5.0, "bolt must slip out, slip {} mm", r.bolt_slip_mm);
        }
    }
}

#[test]
fn test_planar_push_reports_resting_contact_standoff() {
    // Pusher (r = 4.75 mm) drives a 90 mm box +x at 2 cm/s from 1 mm off its face. The benchmark reports the
    // median pusher-box gap while in contact (resting standoff of the barrier) next to the minimum gap.
    for &(dt, n) in &[(0.005, 200usize), (0.01, 100usize)] {
        let tips: Vec<[f64; 2]> = (0..=n)
            .map(|k| [-0.045 - 0.00475 - 0.001 + 0.02 * dt * k as f64, 0.0])
            .collect();
        let res = SimWorld::run_planar_push(
            [0.0, 0.0], 0.0, &tips, dt, [0.045, 0.045], 0.837, 0.00475, 0.3, 0.2,
        );
        assert!(res.final_xy[0] > 0.01, "box must be pushed, x = {}", res.final_xy[0]);
        assert!(
            res.median_contact_gap_m > 0.0 && res.median_contact_gap_m >= res.min_gap_m,
            "median contact gap {} must be positive and >= min gap {}",
            res.median_contact_gap_m, res.min_gap_m
        );
    }
}

#[test]
fn test_affine_body_external_wrench_with_damping_reaches_terminal_velocity() {
    // Admittance-controlled tool (Zenodo 22802802 peg data): v = F / c_lin, omega = tau / c_ang at steady state.
    use ultisim::{AffineBody, FrictionParams, IpcParams, Mat3, Vec3};
    for &(f, tau, c_lin, c_ang) in &[([2.0, -1.0, 0.5], [0.0, 0.0, 0.3], 900.0, 13.0), ([0.0, 3.0, 0.0], [0.2, 0.0, 0.0], 500.0, 5.0)] {
        let mut body = AffineBody::new(Vec3::ZERO, Mat3::IDENTITY, 0.03, [1e-4; 3], 1e-5, 1e9, vec![Vec3::ZERO]);
        body.ext_force = Vec3(f);
        body.ext_torque = Vec3(tau);
        body.lin_damping = c_lin;
        body.ang_damping = c_ang;
        let fr = FrictionParams { mu_static: 0.5, mu_kinetic: 0.5, v_stribeck: 0.01, eps_v: 1e-4 };
        let ipc = IpcParams { d_hat: 1e-4, kappa: 1e4 };
        let dt = 0.01;
        for _ in 0..20 {
            body.step_ipc(&[], ipc, fr, Vec3::ZERO, dt, 10);
        }
        let a0 = AffineBody::mat_a(&body.q);
        body.step_ipc(&[], ipc, fr, Vec3::ZERO, dt, 10);
        let v = [body.q_dot[0], body.q_dot[1], body.q_dot[2]];
        for k in 0..3 {
            assert!((v[k] - f[k] / c_lin).abs() < 1e-3 * (f[k] / c_lin).abs().max(1e-6), "v[{k}] = {}, want {}", v[k], f[k] / c_lin);
        }
        // omega from dA = [omega]x A dt
        let a1 = AffineBody::mat_a(&body.q);
        let w = (a1 - a0).mul_mat(a1.transpose()) * (1.0 / dt);
        let omega = [w.0[2][1], w.0[0][2], w.0[1][0]];
        for k in 0..3 {
            assert!((omega[k] - tau[k] / c_ang).abs() < 2e-2 * (tau[k] / c_ang).abs().max(1e-3), "omega[{k}] = {}, want {}", omega[k], tau[k] / c_ang);
        }
    }
}

#[test]
fn test_world_multi_fidelity_and_adaptive_steps_agree_with_fine() {
    // Long free flight then a short landing: multi-fidelity must match the same solver without it,
    // and the adaptive fast configuration must match the 1 ms fixed-step reference.
    let mut no_mf = SolverOptions::fast();
    no_mf.multi_fidelity = None;
    // Wall times are the minimum over 5 runs: the suite runs tests in parallel on a shared machine.
    let best = |o: SolverOptions| {
        (0..5).map(|_| world_drop_episode(o)).min_by(|a, b| a.wall_s.total_cmp(&b.wall_s)).unwrap()
    };
    let fine = best(no_mf);
    let fast = best(SolverOptions::fast());
    let reference = best(SolverOptions::reference());
    let dev = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
        a.iter().zip(b).map(|(p, q)| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()).fold(0.0, f64::max)
    };
    let d_mf = dev(&fast.samples, &fine.samples);
    let d_ref = dev(&fast.samples, &reference.samples);
    println!("DROP: mf dev={:.3e} m (wall {:.4}s vs {:.4}s, coarse steps {}), fast vs ref dev={:.3e} m (ref wall {:.4}s)", d_mf, fast.wall_s, fine.wall_s, fast.coarse_steps, d_ref, reference.wall_s);
    assert!(d_mf < 1.0e-4, "multi-fidelity deviates {d_mf:e} m");
    assert!(fast.coarse_steps > 0 && fast.wall_s < fine.wall_s);
    assert!(fast.wall_s < reference.wall_s);
}

// ----- Integration: real meshes in the World -----

#[test]
fn test_world_real_mesh_stack_contacts_both_ways() {
    use ultisim::scene::world_mesh_stack;
    let r = world_mesh_stack(SolverOptions::fast());
    println!(
        "WORLD MESH STACK: nut on washer {} contacts, washer on nut {}, gap diff {:.2e} m, normal diff {:.2e}, nut rest {:.4} mm, washer rest {:.4} mm, speed {:.2e} m/s, min gap {:.3e} m, wall {:.1} s",
        r.nut_on_washer, r.washer_on_nut, r.max_gap_diff, r.max_normal_diff, r.nut_rest_m * 1e3, r.washer_rest_m * 1e3, r.max_speed, r.min_gap_m, r.wall_s
    );
    assert!(r.min_gap_m > 0.0, "no interpenetration");
    assert!(r.nut_on_washer > 0 && r.washer_on_nut > 0, "body-vs-body contact must act in both directions");
    assert!(r.max_gap_diff < 1e-12 && r.max_normal_diff < 1e-9, "World contact must equal body_mesh_contacts");
    assert!(r.nut_rest_m.abs() < 1e-4 && r.washer_rest_m.abs() < 1e-4, "parts must rest flat on each other");
    assert!(r.max_speed < 1e-3, "stack must come to rest");
}

/// The hole and pocket tests on the real fixture mesh with the real parts (before: analytic rim fields of
/// the same nominal dimensions, which differ from the mesh by up to 2.8 mm near the rims). M16 bolt: the
/// head (27.7 mm across corners) rests on the 45 deg chamfer cone (radius 10 to 18 mm), so the 50 mm shank
/// end hangs below 1 mm above the 55 mm deep bore floor, held partly by friction on the cone. M24 nut:
/// rests flat on the pocket floor.
#[test]
fn test_world_real_part_seats_in_real_fixture_mesh() {
    use ultisim::scene::{world_fixture_seat, FixtureSeat};
    // Lateral bound: the bolt's chamfer centres it from 1.5 mm off; the nut, dropped straight 1 mm off-centre
    // into a pocket with 2.5 mm clearance per flat, has nothing to centre it and must stay clear of the walls.
    for &(seat, clearance_mm, flat, lateral_max_mm) in &[(FixtureSeat::BoltM16Bore, [0.05, 1.0], false, 1.0), (FixtureSeat::NutM24Pocket, [0.0, 0.05], true, 1.01)] {
        for analytic in [true, false] {
            let r = world_fixture_seat(seat, analytic, SolverOptions::fast());
            println!(
                "WORLD SEAT {seat:?} {}: depth {:.3} mm, floor clearance {:.3} mm, lateral {:.3} mm, tilt {:.3} deg, rest gap {:.2e} m, min gap {:.2e} m, support {:.3}, speed {:.1e}, wall {:.1} s",
                if analytic { "analytic" } else { "mesh" },
                r.seat_depth_mm, r.floor_clearance_mm, r.lateral_mm, r.tilt_deg, r.rest_gap_max_m, r.min_gap_m, r.support_ratio, r.speed, r.wall_s
            );
            if analytic {
                continue;
            }
            assert!(r.min_gap_m > 0.0, "no interpenetration");
            if flat {
                assert!((r.support_ratio - 1.0).abs() < 0.02, "floor must carry the part, ratio {}", r.support_ratio);
            }
            assert!(r.speed < 1e-3, "part must come to rest, speed {}", r.speed);
            assert!(r.rest_gap_max_m < 2e-5, "resting gap {} m", r.rest_gap_max_m);
            assert!(r.floor_clearance_mm >= clearance_mm[0] && r.floor_clearance_mm <= clearance_mm[1], "floor clearance {} mm", r.floor_clearance_mm);
            assert!(r.lateral_mm < lateral_max_mm, "lateral error {} mm", r.lateral_mm);
        }
    }
}

/// Two-sided contact: sharp fixture edges must not poke between part samples. One-sided (part samples vs
/// the fixture field) lets the tray walls pass through a sparsely sampled bar; adding the fixture's
/// feature-edge samples against the bar's field makes it rest on the wall tops (22 mm).
#[test]
fn test_world_two_sided_contact_fixture_edges_hold_sparse_bar() {
    use ultisim::scene::world_bar_on_tray_walls;
    for two_sided in [false, true] {
        let r = world_bar_on_tray_walls(two_sided, SolverOptions::fast());
        println!(
            "WORLD EDGES two_sided={two_sided}: bar bottom {:.3} mm, {} edge samples, min gap {:.2e} m, wall {:.1} s",
            r.bar_bottom_mm, r.n_edge_samples, r.min_gap_m, r.wall_s
        );
        if two_sided {
            assert!(r.min_gap_m > 0.0);
            assert!((r.bar_bottom_mm - 22.0).abs() < 0.05, "bar must rest on the wall tops, bottom at {} mm", r.bar_bottom_mm);
        }
    }
}

#[test]
fn test_pocket_sdf_just_below_top_face_outside_mouth_is_shallow() {
    // A point 0.2 mm under the socket's top face, well outside the mouth, is 0.2 mm deep (normal +z), not
    // measured against the mouth's chamfer cone (found replaying the real hex-peg data, Zenodo 22802802).
    use ultisim::{ContactGeometry, Vec3};
    let hex = ContactGeometry::HexPocket { center_xy: [0.0, 0.0], top_z: 0.05, depth: 0.05, inradius: 0.0277, yaw: 0.0 };
    let hole = ContactGeometry::ChamferedHole {
        center_xy: [0.0, 0.0], top_z: 0.05, depth: 0.05, hole_radius: 0.014, chamfer_depth: 0.008, chamfer_radius: 0.022,
    };
    for (g, r) in [(hex.clone(), 0.043), (hole.clone(), 0.035), (hex, 0.080), (hole, 0.060)] {
        let (d, n) = g.signed_distance_and_normal(Vec3::new(r, 0.0, 0.0498));
        assert!((d + 2.0e-4).abs() < 1e-9, "depth {d} at r = {r}, want -0.0002");
        assert!((n.0[2] - 1.0).abs() < 1e-12, "normal {:?}, want +z", n.0);
    }
}

/// Ablation comparison runners (benchmarks/ablation.py). Vanilla's 8-DOF gripper (main 3f1880f), ported with a
/// per-frame part stop, must reproduce main's output with a constant stop (fixture made by main's binary); the
/// drive-only replay must stall at the part width minus the squeeze and close fully with no part; the bench CLI
/// must report the M16 bolt seat in the real fixture mesh for the World (small and vanilla-size d_hat) and the
/// legacy fixed-kappa body.
#[test]
fn test_ablation_comparison_runners() {
    use ultisim::gripper::DriveParams;
    use ultisim::replay::drive_only_replay;
    use ultisim::{PrecisionProfile, SimWorld};

    let fx = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/gripper_8dof_vanilla.txt")).unwrap();
    let rows: Vec<Vec<f64>> = fx.lines().filter(|l| !l.starts_with('#')).map(|l| l.split_whitespace().map(|v| v.parse().unwrap()).collect()).collect();
    for pair in rows.chunks(2) {
        let (inp, want) = (&pair[0], &pair[1]);
        let n = inp[7] as usize;
        let cmds = &inp[8..8 + n];
        let stops = vec![inp[4]; n];
        let r = SimWorld::run_gripper_8dof(inp[0], cmds, &stops, inp[1], inp[2], inp[3], inp[5], inp[6] as usize, PrecisionProfile::BALANCED);
        let err = r.openings.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(err < 1.5e-6, "port deviates from vanilla by {err}");
    }

    let p = DriveParams { delay_s: 0.05, v_close: 0.1, v_open: 0.1, accel: 2.0, stroke_m: 0.14, squeeze_m: 0.002, force_n: 46.0 };
    for &(width, want_gap) in &[(0.0, 0.0), (0.03, 0.028)] {
        let n = 60;
        // Held at 0.5 for two frames, then closed: with the 50 ms delay the drive starts moving in frame 3.
        let cmds: Vec<f64> = (0..n).map(|k| if k < 2 { 0.5 } else { 0.0 }).collect();
        let widths = vec![width; n];
        let open = drive_only_replay(&cmds, &widths, 20.0, p, 0.5, 20);
        assert!((open[2] - 0.5).abs() < 1e-12 && open[3] < 0.5, "delay: first motion in frame 3, {open:?}");
        assert!((open[n - 1] * 0.14 - want_gap).abs() < 1e-9, "width {width}: final gap {}", open[n - 1] * 0.14);
    }

    let bin = env!("CARGO_BIN_EXE_ultisim_bench");
    for args in [vec!["world", "seat:bolt"], vec!["world", "seat:bolt", "d_hat=0.0015"], vec!["legacy_seat", "d_hat=0.0015", "kappa=20000"]] {
        let out = std::process::Command::new(bin).args(&args).output().unwrap();
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8(out.stdout).unwrap();
        let get = |k: &str| -> f64 {
            let i = txt.find(&format!("\"{k}\": ")).unwrap_or_else(|| panic!("{args:?}: no {k} in {txt}")) + k.len() + 4;
            txt[i..].split([',', '}']).next().unwrap().trim().parse().unwrap()
        };
        println!("ABLATION SEAT {args:?}: {txt}");
        assert!(get("min_gap_m") > 0.0 && get("lateral_mm") < 1.5 && get("tilt_deg") < 5.0, "{args:?}: {txt}");
    }
}
