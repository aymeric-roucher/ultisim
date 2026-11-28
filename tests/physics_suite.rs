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
fn test_throughput_faster_than_mujoco() {
    // MuJoCo 4.0.1 measured at 682 steps/s single-core in tracks/B_data/referee_runs
    let res = SimWorld::benchmark_throughput(4000, 8);
    println!(
        "BENCH: single_core={:.1} steps/s, multi_core ({} threads)={:.1} steps/s",
        res.single_core_steps_per_sec, res.threads_used, res.multi_core_steps_per_sec
    );
    assert!(
        res.single_core_steps_per_sec > 682.0,
        "single-core throughput {:.1} steps/s must beat MuJoCo's 682 steps/s",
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
    use std::path::Path;
    use std::sync::Arc;
    use ultisim::mesh::{sample_surface, MeshSdf, TriMesh};
    use ultisim::{AffineBody, ContactGeometry, FrictionParams, IpcParams, Mat3, Vec3};

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rc");
        let fixture = TriMesh::load_stl(&dir.join("fixture_body.stl")).unwrap().transformed(1e-3, Mat3::IDENTITY, Vec3::ZERO);

    let mut bolt = TriMesh::load_obj(&dir.join("bolt_m16x50.obj")).unwrap();
    assert_eq!(bolt.remove_cancelling_pairs(), 4, "bolt_m16x50.obj carries two zero-volume fins");
    let mp = bolt.mass_properties(680.0); // printed PLA, rc_engine tabletop.PART_DENSITY
    let bolt = bolt.transformed(1.0, Mat3::IDENTITY, -mp.com);
    let samples = sample_surface(&bolt, 2e-3, 1e-3, 30.0);
    let s = mp.second_moment_com;
    let inertia_diag = [s.0[0][0], s.0[1][1], s.0[2][2]];
    let rot = Mat3::rot_y(-std::f64::consts::FRAC_PI_2); // body +x (head) to world +z
    let bore = [7.2e-3, 3.5e-3];
    let offset = 1.5e-3;
    // Lowest point of the bolt (shank end, body x = -30 mm before the COM shift) 3 mm above the top face.
    let z0 = 0.115 + 0.003 + (0.030 + mp.com.0[0]);

    // (d_hat, kappa, friction coefficient): current hole-test barrier and a 15x smaller one. PLA on PLA.
    // With the small barrier the bolt rests on 2-3 head corners on the chamfer cone and leans its thread
    // crests on the bore wall (about 1.7 deg): a frictional rest, as a real bolt in a 2 mm clearance bore.
    for &(d_hat, kappa, mu) in &[(1.5e-3, 2.0e4, 0.45), (1.0e-4, 50.0, 0.45)] {
        let t0 = std::time::Instant::now();
        let geoms = [ContactGeometry::Mesh(Arc::new(MeshSdf::new(fixture.clone(), 1e-3, d_hat).unwrap()))];
        let build_s = t0.elapsed().as_secs_f64();
        let mut body = AffineBody::new(Vec3::new(bore[0] + offset, bore[1], z0), rot, mp.mass, inertia_diag, mp.volume, 1.0e9, samples.clone());
        let ipc = IpcParams { d_hat, kappa };
        let friction = FrictionParams { mu_static: mu, mu_kinetic: mu, v_stribeck: 0.01, eps_v: 1e-4 };
        let gravity = Vec3::new(0.0, 0.0, -9.81);
        let dt = 0.005;
        let t1 = std::time::Instant::now();
        let mut min_gap = f64::INFINITY;
        let steps = 200;
        for _ in 0..steps {
            min_gap = min_gap.min(body.step_ipc(&geoms, ipc, friction, gravity, dt, 16));
        }
        let wall = t1.elapsed().as_secs_f64();
        let rest_gap = body.min_clearance(&body.q, &geoms);
        let p = AffineBody::pos(&body.q);
        let axis = AffineBody::mat_a(&body.q).col(0).normalized();
        // Lateral error of the bolt axis at the bore mouth height vs the analytic bore centre.
        let t = (0.115 - p.0[2]) / axis.0[2];
        let at_mouth = p + axis * t;
        let lateral_mm = ((at_mouth.0[0] - bore[0]).powi(2) + (at_mouth.0[1] - bore[1]).powi(2)).sqrt() * 1e3;
        let tilt_deg = axis.0[2].clamp(-1.0, 1.0).acos().to_degrees();
        let speed = (body.q_dot[0].powi(2) + body.q_dot[1].powi(2) + body.q_dot[2].powi(2)).sqrt();
        let shank_end_z = (p + axis * (-(0.030 + mp.com.0[0]))).0[2];
        println!(
            "BOLT IN FIXTURE d_hat {:.2} mm kappa {kappa} mu {mu}: {} samples, field build {build_s:.2} s, {steps} steps in {wall:.2} s; rest gap {:.4} mm, min gap {:.4} mm, lateral {lateral_mm:.3} mm, tilt {tilt_deg:.3} deg, shank end z {:.3} mm, speed {speed:.2e} m/s",
            d_hat * 1e3, samples.len(), rest_gap * 1e3, min_gap * 1e3, shank_end_z * 1e3
        );
        assert!(min_gap > 0.0, "bolt must never penetrate the fixture mesh");
        assert!(rest_gap < d_hat, "bolt must rest inside the barrier band, gap {rest_gap}");
        assert!(speed < 1e-3, "bolt must come to rest, speed {speed}");
        assert!(lateral_mm < offset * 1e3, "chamfer must pull the bolt toward the bore centre, lateral {lateral_mm} mm");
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

// ----- Spread: forked samples from one World snapshot -----
use ultisim::scene::{world_planar_push, world_planar_push_spread, PushSample};
use ultisim::FrictionParams;

#[test]
fn test_world_push_spread_forks_reproduce_nominal_and_respond_to_samples() {
    // A block pushed 20 mm off its centre line. Every sample forks the same snapshot: the nominal
    // sample must reproduce the single run bitwise, a repeated sample must repeat exactly, and a
    // placement offset or another friction must move the outcome by a physical amount.
    let tips: Vec<[f64; 2]> = (0..41).map(|k| [-0.0505 + 0.0005 * k as f64, 0.02]).collect();
    let (mu_t, mu_p) = (0.25, 0.3);
    let table = |mu_s: f64, ratio: f64, v_s: f64| FrictionParams { mu_static: mu_s, mu_kinetic: mu_s * ratio, v_stribeck: v_s, eps_v: 2.0e-4 };
    let nominal = PushSample { table: table(mu_t, 0.92, 0.015), mu_pusher: mu_p, offset: [0.0; 3] };
    let run = |s: &[PushSample]| {
        world_planar_push_spread([0.0, 0.0], 0.0, &tips, 0.025, [0.045, 0.045], 0.837, 0.00475, s, SolverOptions::fast())
    };
    let (single, _) = world_planar_push([0.0, 0.0], 0.0, &tips, 0.025, [0.045, 0.045], 0.837, 0.00475, mu_t, mu_p, SolverOptions::fast());
    // (sample, minimum change of the final pose from nominal: position mm + 45 mm x yaw rad)
    let cases = [
        (nominal, 0.0),
        (PushSample { offset: [0.001, 0.0, 0.0], ..nominal }, 0.5),
        (PushSample { offset: [0.0, 0.0, 0.03], ..nominal }, 0.3),
        (PushSample { mu_pusher: 0.8, ..nominal }, 0.3),
        (PushSample { table: table(0.6, 0.5, 0.001), ..nominal }, 0.0),
    ];
    let samples: Vec<PushSample> = cases.iter().flat_map(|c| [c.0, c.0]).collect();
    let out = run(&samples);
    assert_eq!(out.len(), samples.len());
    let pose_mm = |a: &ultisim::PlanarPushResult, b: &ultisim::PlanarPushResult| {
        ((a.final_xy[0] - b.final_xy[0]).hypot(a.final_xy[1] - b.final_xy[1]) + 0.045 * (a.final_theta - b.final_theta).abs()) * 1e3
    };
    for (i, (_, min_change)) in cases.iter().enumerate() {
        let (a, b) = (&out[2 * i], &out[2 * i + 1]);
        assert_eq!((a.final_xy, a.final_theta), (b.final_xy, b.final_theta), "case {i}: forks are not deterministic");
        assert!(a.min_gap_m > 0.0, "case {i}: penetration {:e}", a.min_gap_m);
        let change = pose_mm(a, &single);
        println!("PUSH SPREAD case {i}: change from nominal {change:.4} mm, final {:?} th {:.5}", a.final_xy, a.final_theta);
        if *min_change == 0.0 && i == 0 {
            assert_eq!((a.final_xy, a.final_theta), (single.final_xy, single.final_theta), "nominal fork differs from the single run");
        } else {
            assert!(change > *min_change, "case {i}: outcome moved only {change} mm");
        }
    }
    assert!(pose_mm(&single, &ultisim::PlanarPushResult { final_xy: [0.0, 0.0], final_theta: 0.0, min_gap_m: 0.0, steps_per_sec: 0.0 }) > 10.0, "block must be pushed");
}

use ultisim::scene::{world_ring_insertion_spread, RingParams, RingSample};

#[test]
fn test_world_guarded_ring_insertion_seats_inside_chamfer_rests_outside_jams_on_high_friction() {
    // Impedance-driven ring centre (configuration-space point: hole radius = radial clearance) descends
    // until the contact force reaches f_stop. Inside the chamfer it slides in and seats on the floor;
    // outside it rests on the surface; friction above the 45 deg cone slope holds it on the chamfer.
    let p = RingParams {
        clearance: 0.0005, chamfer: 0.0012, floor_depth: 0.005, mu: 0.2,
        kp_xy: 900.0, kp_z: 900.0, kd: 30.0, f_stop: 6.0, v_down: 0.01,
    };
    #[derive(Debug, PartialEq)]
    enum Seat { Seated, Surface, Jammed }
    let cases = [
        (RingSample { params: p, offset: [0.001, 0.0] }, Seat::Seated),
        (RingSample { params: p, offset: [0.0, -0.0025] }, Seat::Surface),
        (RingSample { params: RingParams { mu: 1.2, ..p }, offset: [0.001, 0.0] }, Seat::Jammed),
    ];
    let samples: Vec<RingSample> = cases.iter().map(|c| c.0).collect();
    let mut opts = SolverOptions::fast();
    opts.multi_fidelity = None;
    let out = world_ring_insertion_spread(0.005, 0.5, 0.02, &samples, opts);
    for ((_, want), o) in cases.iter().zip(&out) {
        println!("RING {want:?}: depth {:.3} mm, peak fz {:.2} N, xy {:?}, min_gap {:.2e}", o.depth_m * 1e3, o.peak_fz_n, o.final_xy, o.min_gap_m);
        assert!(o.min_gap_m > 0.0);
        assert!(o.peak_fz_n >= p.f_stop, "descent must stop on contact force, peak {}", o.peak_fz_n);
        let got = if o.depth_m > p.floor_depth - 0.0005 {
            Seat::Seated
        } else if o.depth_m < 0.0003 {
            Seat::Surface
        } else {
            Seat::Jammed
        };
        assert_eq!(&got, want, "depth {} mm", o.depth_m * 1e3);
    }
}
