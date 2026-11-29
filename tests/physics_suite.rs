use ultisim::{Material, PrecisionProfile, SimWorld};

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
fn test_legacy_leaning_bolt_60s_drift_is_bounded_and_reported() {
    // Legacy AffineBody scene (bolt resting on head vertices). Its former "zero creep" came from Newton steps
    // dropped by a failed line search (every step at +20 deg), which left the bolt frozen. With steps that are
    // taken, the bolt drifts by 0.7 to 1.7 deg in 60 s at the default iteration cap; the result reports how many
    // steps ended above the force residual tolerance. The converged zero-creep test is the World edge-down
    // bolt (test_world_leaning_bolt_rest_does_not_depend_on_newton_start).
    for &lean_over_deg in &[3.0, 8.0, 20.0] {
        let res = SimWorld::run_leaning_bolt_with_profile(lean_over_deg, 60.0, 0.05, PrecisionProfile::BALANCED);
        println!(
            "LEAN +{lean_over_deg} deg: init={:.3} deg, final={:.3} deg, drift={:.5} deg, min_gap={:.2e} m, stalled_steps={}",
            res.initial_tilt_deg, res.final_tilt_deg, res.drift_deg, res.min_clearance_m, res.stalled_steps
        );
        assert!(res.drift_deg < 2.5, "+{lean_over_deg} deg: drift {:.4} deg", res.drift_deg);
        assert!(res.drift_deg > 1e-6, "+{lean_over_deg} deg: exactly zero drift means the steps were dropped");
        assert!(res.min_clearance_m > 0.0, "leaning bolt must stay non-penetrating, got {}", res.min_clearance_m);
    }
}

#[test]
fn test_hard_closed_loop_parallel_pads_with_deformable_fingertips() {
    // Mirrors 2f140.xml:187 where MuJoCo's soft connect deflected 8-11 deg and dropped an M16 bolt
    for &pinch_force_n in &[20.0, 50.0] {
        let res = SimWorld::run_parallel_pad_pinch_with_profile(pinch_force_n, PrecisionProfile::BALANCED);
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

#[test]
fn test_pocket_sdf_just_below_top_face_outside_mouth_is_shallow() {
    // A point 0.2 mm under the socket's top face, well outside the mouth, is 0.2 mm deep (normal +z), not
    // measured against the mouth's chamfer cone (found replaying the real hex-peg data, Zenodo 22802802).
    use ultisim::{ContactGeometry, Vec3};
    let hex = ContactGeometry::HexPocket {
        center_xy: [0.0, 0.0],
        top_z: 0.05,
        depth: 0.05,
        inradius: 0.0277,
        yaw: 0.0,
    };
    let hole = ContactGeometry::ChamferedHole {
        center_xy: [0.0, 0.0],
        top_z: 0.05,
        depth: 0.05,
        hole_radius: 0.014,
        chamfer_depth: 0.008,
        chamfer_radius: 0.022,
    };
    for (g, r) in [
        (hex.clone(), 0.043),
        (hole.clone(), 0.035),
        (hex, 0.080),
        (hole, 0.060),
    ] {
        let (d, n) = g.signed_distance_and_normal(Vec3::new(r, 0.0, 0.0498));
        assert!(
            (d + 2.0e-4).abs() < 1e-9,
            "depth {d} at r = {r}, want -0.0002"
        );
        assert!((n.0[2] - 1.0).abs() < 1e-12, "normal {:?}, want +z", n.0);
    }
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
    let fixture = TriMesh::load_stl(&dir.join("fixture_body.stl"))
        .unwrap()
        .transformed(1e-3, Mat3::IDENTITY, Vec3::ZERO);

    let mut bolt = TriMesh::load_obj(&dir.join("bolt_m16x50.obj")).unwrap();
    assert_eq!(
        bolt.remove_cancelling_pairs(),
        4,
        "bolt_m16x50.obj carries two zero-volume fins"
    );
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
        let geoms = [ContactGeometry::Mesh(Arc::new(
            MeshSdf::new(fixture.clone(), 1e-3, d_hat).unwrap(),
        ))];
        let build_s = t0.elapsed().as_secs_f64();
        let mut body = AffineBody::new(
            Vec3::new(bore[0] + offset, bore[1], z0),
            rot,
            mp.mass,
            inertia_diag,
            mp.volume,
            1.0e9,
            samples.clone(),
        );
        let ipc = IpcParams { d_hat, kappa };
        let friction = FrictionParams {
            mu_static: mu,
            mu_kinetic: mu,
            v_stribeck: 0.01,
            eps_v: 1e-4,
        };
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
        let lateral_mm =
            ((at_mouth.0[0] - bore[0]).powi(2) + (at_mouth.0[1] - bore[1]).powi(2)).sqrt() * 1e3;
        let tilt_deg = axis.0[2].clamp(-1.0, 1.0).acos().to_degrees();
        let speed = (body.q_dot[0].powi(2) + body.q_dot[1].powi(2) + body.q_dot[2].powi(2)).sqrt();
        let shank_end_z = (p + axis * (-(0.030 + mp.com.0[0]))).0[2];
        println!(
            "BOLT IN FIXTURE d_hat {:.2} mm kappa {kappa} mu {mu}: {} samples, field build {build_s:.2} s, {steps} steps in {wall:.2} s; rest gap {:.4} mm, min gap {:.4} mm, lateral {lateral_mm:.3} mm, tilt {tilt_deg:.3} deg, shank end z {:.3} mm, speed {speed:.2e} m/s",
            d_hat * 1e3, samples.len(), rest_gap * 1e3, min_gap * 1e3, shank_end_z * 1e3
        );
        assert!(min_gap > 0.0, "bolt must never penetrate the fixture mesh");
        assert!(
            rest_gap < d_hat,
            "bolt must rest inside the barrier band, gap {rest_gap}"
        );
        assert!(speed < 1e-3, "bolt must come to rest, speed {speed}");
        assert!(
            lateral_mm < offset * 1e3,
            "chamfer must pull the bolt toward the bore centre, lateral {lateral_mm} mm"
        );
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
    let bolt = IsoThread {
        major_d: 0.016,
        pitch,
        external: true,
        offset: 9.5e-6,
    };
    let geoms = [ContactGeometry::ThreadedRod {
        center_xy: [0.0, 0.0],
        z_range: [0.0, 0.05],
        thread: bolt,
    }];
    let nut = IsoThread {
        major_d: 0.016,
        pitch,
        external: false,
        offset: 0.0,
    };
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
        let mut body = AffineBody::new(
            Vec3::new(0.0, 0.0, 12.0 * pitch),
            Mat3::IDENTITY,
            mass,
            [s_xx, s_xx, s_zz],
            mass / 680.0,
            1.0e9,
            samples.clone(),
        );
        let ipc = IpcParams {
            d_hat: 4e-6,
            kappa: 10.0,
        };
        let friction = FrictionParams {
            mu_static: mu,
            mu_kinetic: mu,
            v_stribeck: 0.01,
            eps_v: 1e-5,
        };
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
            assert!(
                (dz - dz_lead).abs() < 0.01 * dz.abs(),
                "descent {dz} must follow the lead {dz_lead}"
            );
            assert!(
                (dz - dz_law).abs() < 0.03 * dz.abs(),
                "descent {dz} must follow the frictionless screw law {dz_law}"
            );
        } else {
            assert!(
                dz.abs() < 1e-7 && theta.abs() < 1e-4,
                "nut must self-lock under friction, dz {dz}, theta {theta}"
            );
        }
    }
}

use ultisim::scene::{world_drop_episode, world_hole_insertion, world_leaning_bolt, world_pinch};
use ultisim::world::SolverOptions;

#[test]
fn test_world_small_standoff_and_zero_creep_leaning_bolt() {
    // Before (legacy step_ipc, d_hat 0.8 mm): resting gap 0.74 mm at +8 deg, 0.29 mm at +20 deg.
    for (lean, opts) in [
        (8.0, SolverOptions::fast()),
        (20.0, SolverOptions::fast()),
        (8.0, SolverOptions::reference()),
    ] {
        let r = world_leaning_bolt(lean, 60.0, opts);
        println!("WORLD LEAN +{lean}: drift={:.5} deg, rest_gap_max={:.3e} m, min_gap={:.3e} m, support={:.4}, steps={}, newton={}, wall={:.3}s", r.drift_deg, r.rest_gap_max_m, r.min_gap_m, r.support_ratio, r.steps, r.newton_iters, r.wall_s);
        assert!(r.drift_deg < 0.05, "creep {:.4} deg", r.drift_deg);
        assert!(r.min_gap_m > 0.0, "penetration {:e}", r.min_gap_m);
        assert!(
            r.rest_gap_max_m < 5.0e-5,
            "standoff {:e} m above 0.05 mm",
            r.rest_gap_max_m
        );
    }
}

#[test]
fn test_world_hole_insertion_seats_on_floor() {
    // Before (legacy, d_hat 1.5 mm): chamfer part hung at 7.4 mm depth with 1.30 mm standoff.
    for &(hex, floor_depth_mm) in &[(false, 35.0), (true, 25.0)] {
        let r = world_hole_insertion(hex, SolverOptions::fast());
        println!("WORLD HOLE hex={hex}: depth={:.4} mm, radial={:.3} mm, rest_gap_max={:.3e} m, min_gap={:.3e}", r.depth_mm, r.radial_err_mm, r.rest_gap_max_m, r.min_gap_m);
        assert!(r.min_gap_m > 0.0);
        assert!(
            (r.support_ratio - 1.0).abs() < 0.01,
            "support ratio {}",
            r.support_ratio
        );
        assert!(
            (r.depth_mm - floor_depth_mm).abs() < 0.05,
            "part must seat on the floor, depth {}",
            r.depth_mm
        );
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
        assert!(
            r.normal_force_n > 1.0,
            "pads must press the bolt, got {} N",
            r.normal_force_n
        );
        if expect_hold {
            assert!(
                r.bolt_slip_mm < 0.05,
                "bolt must be held, slip {} mm",
                r.bolt_slip_mm
            );
        } else {
            assert!(
                r.bolt_slip_mm > 5.0,
                "bolt must slip out, slip {} mm",
                r.bolt_slip_mm
            );
        }
    }
}

#[test]
fn test_world_multi_fidelity_and_adaptive_steps_agree_with_fine() {
    // Long free flight then a short landing: multi-fidelity must match the same solver without it,
    // and the adaptive fast configuration must match the 1 ms fixed-step reference.
    let mut no_mf = SolverOptions::fast();
    no_mf.multi_fidelity = None;
    let fine = world_drop_episode(no_mf);
    let fast = world_drop_episode(SolverOptions::fast());
    let reference = world_drop_episode(SolverOptions::reference());
    let dev = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
        a.iter()
            .zip(b)
            .map(|(p, q)| {
                ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()
            })
            .fold(0.0, f64::max)
    };
    let d_mf = dev(&fast.samples, &fine.samples);
    let d_ref = dev(&fast.samples, &reference.samples);
    println!("DROP: mf dev={:.3e} m (newton {} vs {}, wall {:.4}s vs {:.4}s, coarse steps {}), fast vs ref dev={:.3e} m (ref newton {}, wall {:.4}s)", d_mf, fast.newton_iters, fine.newton_iters, fast.wall_s, fine.wall_s, fast.coarse_steps, d_ref, reference.newton_iters, reference.wall_s);
    assert!(d_mf < 1.0e-4, "multi-fidelity deviates {d_mf:e} m");
    // Work, not wall time (wall time is unreliable on a loaded machine): Newton iterations.
    assert!(
        fast.coarse_steps > 0 && fast.newton_iters < fine.newton_iters,
        "multi-fidelity saves no Newton work: {} vs {}",
        fast.newton_iters,
        fine.newton_iters
    );
    assert!(
        fast.newton_iters < reference.newton_iters,
        "fast config does more Newton work than the reference: {} vs {}",
        fast.newton_iters,
        reference.newton_iters
    );
}

#[test]
fn test_world_leaning_bolt_rest_does_not_depend_on_newton_start() {
    // A physical answer must not depend on where Newton starts: previous state, inertial
    // predictor, or a perturbed start must all hold the +8 deg bolt still for 60 s.
    use ultisim::world::NewtonStart;
    let mut finals = Vec::new();
    for start in [
        NewtonStart::Previous,
        NewtonStart::Predictor,
        NewtonStart::Perturbed,
    ] {
        let mut opts = SolverOptions::fast();
        opts.newton_start = start;
        let r = world_leaning_bolt(8.0, 60.0, opts);
        println!("START {start:?}: final={:.5} deg, drift={:.5} deg, rest_gap_max={:.3e} m, steps={}, newton={}, wall={:.2}s", r.final_tilt_deg, r.drift_deg, r.rest_gap_max_m, r.steps, r.newton_iters, r.wall_s);
        assert!(
            r.drift_deg < 0.05,
            "{start:?}: creep {:.4} deg",
            r.drift_deg
        );
        assert!(
            r.min_gap_m > 0.0,
            "{start:?}: penetration {:e}",
            r.min_gap_m
        );
        finals.push(r.final_tilt_deg);
    }
    let spread = finals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - finals.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        spread < 0.05,
        "final tilt depends on the Newton start: {finals:?}"
    );
}

// ----- Discrete adjoint through contact trajectories -----
use ultisim::math::{Mat3 as M3, Vec3 as V3};
use ultisim::scene::{drive_push, push_world, sliding_block_world};
use ultisim::world::{LagMode, Param, ShapeSrc, World};

/// Differentiable configuration: fixed 1 ms steps, fixed kappa, dense solve, tight Newton.
fn diff_opts() -> SolverOptions {
    SolverOptions::from_kv(&[
        "base=reference",
        "friction_passes=1",
        "adaptive_kappa=0",
        "newton_tol_v=1e-8",
        "max_newton=200",
        "max_kin_rounds=1000",
    ])
}

/// Final pose error of body 0: |p - p*|^2 + r^2 sum_k |a_k - a_k*|^2 with the height error
/// weighted 1e6 so the micrometre contact gap (set by the barrier stiffness) counts; and dL/dx.
fn pose_loss(w: &World, target: &[V3; 4], r: f64) -> (f64, Vec<V3>) {
    let mut dl = vec![V3::ZERO; w.x.len()];
    let mut l = 0.0;
    for k in 0..4 {
        let d = w.x[k] - target[k];
        for c in 0..3 {
            let wk = if k > 0 {
                r * r
            } else if c == 2 {
                1e6
            } else {
                1.0
            };
            l += wk * d.0[c] * d.0[c];
            dl[k].0[c] = 2.0 * wk * d.0[c];
        }
    }
    (l, dl)
}

#[test]
fn test_world_adjoint_matches_finite_differences_through_contact() {
    // Off-centre push: pusher 1 mm behind the block's -x face, 10 mm off-axis, 50 mm/s for 0.3 s.
    let push_tips: Vec<[f64; 2]> = (0..76)
        .map(|s| [-0.045 - 0.00475 - 0.001 + 0.05 * 0.004 * s as f64, 0.01])
        .collect();
    type Build =
        Box<dyn Fn(&[(Param, f64)], Option<(ultisim::world::LagTape, LagMode)>, bool) -> World>;
    let scenes: Vec<(&str, Vec<Param>, Build)> = vec![
        (
            "sliding block",
            vec![
                Param::Friction(ShapeSrc::Static(0)),
                Param::Kappa,
                Param::Mass(0),
            ],
            Box::new(|ps, replay, tape| {
                let mut w = sliding_block_world(diff_opts());
                for &(p, v) in ps {
                    w.set_param(p, v);
                }
                if tape {
                    w.record_tape();
                }
                if let Some((t, m)) = replay {
                    w.replay_lag(t, m);
                }
                w.advance_to(0.15);
                w
            }),
        ),
        (
            "MIT push",
            vec![
                Param::Friction(ShapeSrc::Static(0)),
                Param::Friction(ShapeSrc::Body(0)),
                Param::Kappa,
                Param::Mass(0),
            ],
            Box::new(move |ps, replay, tape| {
                let (mut w, k) = push_world(
                    [0.0, 0.0],
                    0.0,
                    push_tips[0],
                    [0.045, 0.045],
                    0.837,
                    0.00475,
                    0.3,
                    0.2,
                    diff_opts(),
                );
                // Stiff enough that the pusher's resting gap (about kappa d_hat^2 / F) stays near d_hat / 2.
                w.set_param(Param::Kappa, 5e4);
                for &(p, v) in ps {
                    w.set_param(p, v);
                }
                if tape {
                    w.record_tape();
                }
                if let Some((t, m)) = replay {
                    w.replay_lag(t, m);
                }
                drive_push(&mut w, k, &push_tips, 0.004);
                w
            }),
        ),
        (
            // A wrench-driven, damped block on a damped spring to a moving reference: the drive's and the
            // spring's dampers and the lagged torque depend on the step-start state.
            "driven block on a spring",
            vec![Param::Friction(ShapeSrc::Static(0)), Param::Kappa, Param::Mass(0)],
            Box::new(|ps, replay, tape| {
                use ultisim::world::{Drive, Pose, Spring};
                let mut w = sliding_block_world(diff_opts());
                let start = Pose::new(M3::IDENTITY, w.x[0]);
                let k = w.add_kinematic(Vec::new(), None, w.statics[0].friction, 0.0, start);
                w.add_spring(Spring { body: 0, kin: k, stiffness: V3::new(4.0, 4.0, 0.0), damping: 0.3 });
                w.add_drive(Drive { body: 0, force: V3::new(0.15, 0.1, 0.0), torque: V3::new(0.0, 0.0, 2.0e-4), lin_damping: 0.5, ang_damping: 1.0e-5 });
                for &(p, v) in ps {
                    w.set_param(p, v);
                }
                if tape {
                    w.record_tape();
                }
                if let Some((t, m)) = replay {
                    w.replay_lag(t, m);
                }
                w.set_kinematic_target(k, Pose::new(M3::IDENTITY, start.t + V3::new(0.03, -0.01, 0.0)), 0.1);
                w.advance_to(0.05);
                w.drives[0].force = V3::new(-0.1, 0.2, 0.0);
                w.advance_to(0.1);
                w
            }),
        ),
    ];
    for (name, params, build) in &scenes {
        let base = build(&[], None, true);
        let r = base.bodies[0].radius;
        let a_rot = M3::rot_z(0.1);
        let target = [
            base.x[0] + V3::new(0.01, 0.005, 2.0e-6),
            a_rot.mul_vec(base.x[1]),
            a_rot.mul_vec(base.x[2]),
            a_rot.mul_vec(base.x[3]),
        ];
        let (_, dl) = pose_loss(&base, &target, r);
        let zero = vec![V3::ZERO; dl.len()];
        let tape = base.lag_tape();
        let fd = |p: Param, replay: Option<LagMode>| -> f64 {
            let v0 = base.param_value(p);
            let d = 1e-3 * v0;
            let l = |v: f64| {
                pose_loss(
                    &build(&[(p, v)], replay.map(|m| (tape.clone(), m)), false),
                    &target,
                    r,
                )
                .0
            };
            (l(v0 + d) - l(v0 - d)) / (2.0 * d)
        };
        let t0 = std::time::Instant::now();
        let frozen = base.adjoint(&dl, &zero, params, LagMode::Frozen);
        let t1 = std::time::Instant::now();
        let diff = base.adjoint(&dl, &zero, params, LagMode::Differentiated);
        println!(
            "ADJ {name}: {} steps, adjoint wall frozen {:.2}s differentiated {:.2}s",
            base.stats.steps,
            (t1 - t0).as_secs_f64(),
            t1.elapsed().as_secs_f64()
        );
        for (i, &p) in params.iter().enumerate() {
            let fd_full = fd(p, None);
            let fd_frozen = fd(p, Some(LagMode::Frozen));
            let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-300);
            println!(
                "ADJ {name} {p:?}: differentiated {:.6e} vs fd {fd_full:.6e} (rel {:.2e}); frozen-lag adjoint {:.6e} vs fd of frozen-lag model {fd_frozen:.6e} (rel {:.2e}), vs fd {:.2e}",
                diff[i], rel(diff[i], fd_full), frozen[i], rel(frozen[i], fd_frozen), rel(frozen[i], fd_full)
            );
            assert!(
                rel(diff[i], fd_full) < 1e-3,
                "{name} {p:?}: adjoint {} vs finite difference {fd_full}",
                diff[i]
            );
            assert!(
                rel(frozen[i], fd_frozen) < 1e-3,
                "{name} {p:?}: frozen-lag adjoint {} vs finite difference {fd_frozen}",
                frozen[i]
            );
        }
    }
}

#[test]
fn test_world_real_mesh_stack_contacts_both_ways() {
    use ultisim::scene::world_mesh_stack;
    let r = world_mesh_stack(SolverOptions::fast());
    println!(
        "WORLD MESH STACK: nut on washer {} contacts, washer on nut {}, gap diff {:.2e} m, normal diff {:.2e}, nut rest {:.4} mm, washer rest {:.4} mm, speed {:.2e} m/s, min gap {:.3e} m, wall {:.1} s",
        r.nut_on_washer, r.washer_on_nut, r.max_gap_diff, r.max_normal_diff, r.nut_rest_m * 1e3, r.washer_rest_m * 1e3, r.max_speed, r.min_gap_m, r.wall_s
    );
    assert!(r.min_gap_m > 0.0, "no interpenetration");
    assert!(
        r.nut_on_washer > 0 && r.washer_on_nut > 0,
        "body-vs-body contact must act in both directions"
    );
    assert!(
        r.max_gap_diff < 1e-12 && r.max_normal_diff < 1e-9,
        "World contact must equal body_mesh_contacts"
    );
    assert!(
        r.nut_rest_m.abs() < 1e-4 && r.washer_rest_m.abs() < 1e-4,
        "parts must rest flat on each other"
    );
    assert!(r.max_speed < 1e-3, "stack must come to rest");
}

#[test]
fn test_world_real_part_seats_in_real_fixture_mesh() {
    use ultisim::scene::{world_fixture_seat, FixtureSeat};
    // Lateral bound: the bolt's chamfer centres it from 1.5 mm off; the nut, dropped straight 1 mm off-centre
    // into a pocket with 2.5 mm clearance per flat, has nothing to centre it and must stay clear of the walls.
    for &(seat, clearance_mm, flat, lateral_max_mm) in &[
        (FixtureSeat::BoltM16Bore, [0.05, 1.0], false, 1.0),
        (FixtureSeat::NutM24Pocket, [0.0, 0.05], true, 1.01),
    ] {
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
                assert!(
                    (r.support_ratio - 1.0).abs() < 0.02,
                    "floor must carry the part, ratio {}",
                    r.support_ratio
                );
            }
            assert!(r.speed < 1e-3, "part must come to rest, speed {}", r.speed);
            assert!(
                r.rest_gap_max_m < 2e-5,
                "resting gap {} m",
                r.rest_gap_max_m
            );
            assert!(
                r.floor_clearance_mm >= clearance_mm[0] && r.floor_clearance_mm <= clearance_mm[1],
                "floor clearance {} mm",
                r.floor_clearance_mm
            );
            assert!(
                r.lateral_mm < lateral_max_mm,
                "lateral error {} mm",
                r.lateral_mm
            );
        }
    }
}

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
            assert!(
                (r.bar_bottom_mm - 22.0).abs() < 0.05,
                "bar must rest on the wall tops, bottom at {} mm",
                r.bar_bottom_mm
            );
        }
    }
}

#[test]
fn test_pocket_sdf_continuous_across_chamfer_to_bore_junction() {
    // ChamferedHole and HexPocket: along vertical and radial lines crossing the chamfer-to-bore junction (and the
    // rim and floor corners), the signed distance moves by at most the step (an exact distance is 1-Lipschitz),
    // and away from the medial axis the returned normal equals the finite-difference gradient.
    use ultisim::{ContactGeometry, Vec3};
    let mm = 1e-3;
    let hole = ContactGeometry::ChamferedHole {
        center_xy: [0.0, 0.0],
        top_z: 0.115,
        depth: 0.055,
        hole_radius: 10.0 * mm,
        chamfer_depth: 8.0 * mm,
        chamfer_radius: 18.0 * mm,
    };
    // HexPocket: 4 mm chamfer, 45 deg; yaw 0 puts a face normal on +x.
    let hex = ContactGeometry::HexPocket {
        center_xy: [0.0, 0.0],
        top_z: 0.115,
        depth: 0.010,
        inradius: 20.5 * mm,
        yaw: 0.0,
    };
    // (geometry, wall radius, chamfer bottom z, top radius): lines through (wall radius, chamfer bottom z).
    for (g, r_wall, z_ch, r_top) in [
        (hole, 10.0 * mm, 0.107, 18.0 * mm),
        (hex, 20.5 * mm, 0.111, 24.5 * mm),
    ] {
        let h = 1e-6;
        let lines: [(Vec3, Vec3); 5] = [
            (
                Vec3::new(r_wall - 0.3 * mm, 0.0, z_ch - 2.0 * mm),
                Vec3::new(0.0, 0.0, 1.0),
            ), // vertical, inside the bore
            (
                Vec3::new(r_wall - 1.5 * mm, 0.0, z_ch - 2.0 * mm),
                Vec3::new(0.0, 0.0, 1.0),
            ),
            (
                Vec3::new(r_wall - 3.0 * mm, 0.0, z_ch - 0.2 * mm),
                Vec3::new(1.0, 0.0, 0.0),
            ), // radial, just below the junction
            (
                Vec3::new(r_wall - 3.0 * mm, 0.0, z_ch + 0.2 * mm),
                Vec3::new(1.0, 0.0, 0.0),
            ), // radial, just above
            (
                Vec3::new(r_top - 3.0 * mm, 0.0, 0.115 + 0.5 * mm),
                Vec3::new(1.0, 0.0, -1.0).normalized(),
            ), // across the rim
        ];
        for (k, (p0, dir)) in lines.iter().enumerate() {
            let n = 4000;
            let step = 4.0 * mm / n as f64;
            let mut prev = g.signed_distance_and_normal(*p0).0;
            for i in 1..=n {
                let p = *p0 + *dir * (step * i as f64);
                let (d, nrm) = g.signed_distance_and_normal(p);
                assert!(
                    (d - prev).abs() <= step * (1.0 + 1e-9),
                    "{g:?} line {k}: jump {:.4} mm at {p:?}",
                    (d - prev) * 1e3
                );
                prev = d;
                // Gradient check where the field is smooth (both one-sided differences agree).
                let mut fd = [0.0; 3];
                let mut smooth = true;
                for a in 0..3 {
                    let mut e = Vec3::ZERO;
                    e.0[a] = h;
                    let (dp, dm) = (
                        g.signed_distance_and_normal(p + e).0,
                        g.signed_distance_and_normal(p - e).0,
                    );
                    smooth &= ((dp - d) - (d - dm)).abs() < 1e-3 * h;
                    fd[a] = (dp - dm) / (2.0 * h);
                }
                if smooth {
                    // Central differences err by about h / |d| where the field curves (around concave corners).
                    let tol = 1e-5 + 2.0 * h / d.abs().max(h);
                    for a in 0..3 {
                        assert!(
                            (nrm.0[a] - fd[a]).abs() < tol,
                            "{g:?} line {k}: normal {:?} vs gradient {fd:?} at {p:?}",
                            nrm.0
                        );
                    }
                }
            }
        }
    }
}

// ----- Spread: forked samples from one World snapshot -----
use ultisim::scene::{world_planar_push, world_planar_push_spread, PushSample};
use ultisim::FrictionParams;

#[test]
fn test_world_push_spread_forks_reproduce_nominal_and_respond_to_samples() {
    // A block pushed 20 mm off its centre line. Every sample forks the same snapshot: the nominal
    // sample must reproduce the single run bitwise, a repeated sample must repeat exactly, and a
    // placement offset or another friction must move the outcome by a physical amount.
    let tips: Vec<[f64; 2]> = (0..41)
        .map(|k| [-0.0505 + 0.0005 * k as f64, 0.02])
        .collect();
    let (mu_t, mu_p) = (0.25, 0.3);
    let table = |mu_s: f64, ratio: f64, v_s: f64| FrictionParams {
        mu_static: mu_s,
        mu_kinetic: mu_s * ratio,
        v_stribeck: v_s,
        eps_v: 2.0e-4,
    };
    let nominal = PushSample {
        table: table(mu_t, 0.92, 0.015),
        mu_pusher: mu_p,
        offset: [0.0; 3],
    };
    let run = |s: &[PushSample]| {
        world_planar_push_spread(
            [0.0, 0.0],
            0.0,
            &tips,
            0.025,
            [0.045, 0.045],
            0.837,
            0.00475,
            s,
            SolverOptions::fast(),
        )
    };
    let (single, _) = world_planar_push(
        [0.0, 0.0],
        0.0,
        &tips,
        0.025,
        [0.045, 0.045],
        0.837,
        0.00475,
        mu_t,
        mu_p,
        SolverOptions::fast(),
    );
    // (sample, minimum change of the final pose from nominal: position mm + 45 mm x yaw rad)
    let cases = [
        (nominal, 0.0),
        (
            PushSample {
                offset: [0.001, 0.0, 0.0],
                ..nominal
            },
            0.5,
        ),
        (
            PushSample {
                offset: [0.0, 0.0, 0.03],
                ..nominal
            },
            0.3,
        ),
        (
            PushSample {
                mu_pusher: 0.8,
                ..nominal
            },
            0.3,
        ),
        (
            PushSample {
                table: table(0.6, 0.5, 0.001),
                ..nominal
            },
            0.0,
        ),
    ];
    let samples: Vec<PushSample> = cases.iter().flat_map(|c| [c.0, c.0]).collect();
    let out = run(&samples);
    assert_eq!(out.len(), samples.len());
    let pose_mm = |a: &ultisim::PlanarPushResult, b: &ultisim::PlanarPushResult| {
        ((a.final_xy[0] - b.final_xy[0]).hypot(a.final_xy[1] - b.final_xy[1])
            + 0.045 * (a.final_theta - b.final_theta).abs())
            * 1e3
    };
    for (i, (_, min_change)) in cases.iter().enumerate() {
        let (a, b) = (&out[2 * i], &out[2 * i + 1]);
        assert_eq!(
            (a.final_xy, a.final_theta),
            (b.final_xy, b.final_theta),
            "case {i}: forks are not deterministic"
        );
        assert!(a.min_gap_m > 0.0, "case {i}: penetration {:e}", a.min_gap_m);
        let change = pose_mm(a, &single);
        println!(
            "PUSH SPREAD case {i}: change from nominal {change:.4} mm, final {:?} th {:.5}",
            a.final_xy, a.final_theta
        );
        if *min_change == 0.0 && i == 0 {
            assert_eq!(
                (a.final_xy, a.final_theta),
                (single.final_xy, single.final_theta),
                "nominal fork differs from the single run"
            );
        } else {
            assert!(
                change > *min_change,
                "case {i}: outcome moved only {change} mm"
            );
        }
    }
    assert!(
        pose_mm(
            &single,
            &ultisim::PlanarPushResult {
                final_xy: [0.0, 0.0],
                final_theta: 0.0,
                min_gap_m: 0.0,
                median_contact_gap_m: f64::NAN,
                steps_per_sec: 0.0
            }
        ) > 10.0,
        "block must be pushed"
    );
}

use ultisim::scene::{world_ring_insertion_spread, RingParams, RingSample};

#[test]
fn test_world_guarded_ring_insertion_seats_inside_chamfer_rests_outside_jams_on_high_friction() {
    // Impedance-driven ring centre (configuration-space point: hole radius = radial clearance) descends
    // until the contact force reaches f_stop. Inside the chamfer it slides in and seats on the floor;
    // outside it rests on the surface; friction above the 45 deg cone slope holds it on the chamfer.
    let p = RingParams {
        clearance: 0.0005,
        chamfer: 0.0012,
        floor_depth: 0.005,
        mu: 0.2,
        kp_xy: 900.0,
        kp_z: 900.0,
        kd: 30.0,
        f_stop: 6.0,
        v_down: 0.01,
    };
    #[derive(Debug, PartialEq)]
    enum Seat {
        Seated,
        Surface,
        Jammed,
    }
    let cases = [
        (
            RingSample {
                params: p,
                offset: [0.001, 0.0],
            },
            Seat::Seated,
        ),
        (
            RingSample {
                params: p,
                offset: [0.0, -0.0025],
            },
            Seat::Surface,
        ),
        (
            RingSample {
                params: RingParams { mu: 1.2, ..p },
                offset: [0.001, 0.0],
            },
            Seat::Jammed,
        ),
    ];
    let samples: Vec<RingSample> = cases.iter().map(|c| c.0).collect();
    let mut opts = SolverOptions::fast();
    opts.multi_fidelity = None;
    let out = world_ring_insertion_spread(0.005, 0.5, 0.02, &samples, opts);
    for ((_, want), o) in cases.iter().zip(&out) {
        println!(
            "RING {want:?}: depth {:.3} mm, peak fz {:.2} N, xy {:?}, min_gap {:.2e}",
            o.depth_m * 1e3,
            o.peak_fz_n,
            o.final_xy,
            o.min_gap_m
        );
        assert!(o.min_gap_m > 0.0);
        assert!(
            o.peak_fz_n >= p.f_stop,
            "descent must stop on contact force, peak {}",
            o.peak_fz_n
        );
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

#[test]
fn test_planar_push_reports_resting_contact_standoff() {
    // Pusher (r = 4.75 mm) drives a 90 mm box +x at 2 cm/s from 1 mm off its face. The benchmark reports the
    // median pusher-box gap while in contact (resting standoff of the barrier) next to the minimum gap.
    for &(dt, n) in &[(0.005, 200usize), (0.01, 100usize)] {
        let tips: Vec<[f64; 2]> = (0..=n)
            .map(|k| [-0.045 - 0.00475 - 0.001 + 0.02 * dt * k as f64, 0.0])
            .collect();
        let res = SimWorld::run_planar_push_with_profile(
            [0.0, 0.0],
            0.0,
            &tips,
            dt,
            [0.045, 0.045],
            0.837,
            0.00475,
            0.3,
            0.2,
            PrecisionProfile::BALANCED,
        );
        assert!(
            res.final_xy[0] > 0.01,
            "box must be pushed, x = {}",
            res.final_xy[0]
        );
        assert!(
            res.median_contact_gap_m > 0.0 && res.median_contact_gap_m >= res.min_gap_m,
            "median contact gap {} must be positive and >= min gap {}",
            res.median_contact_gap_m,
            res.min_gap_m
        );
        // The World reports the same quantity: the pusher's resting standoff, inside its own d_hat.
        let opts = SolverOptions::fast();
        let (wres, _) = world_planar_push([0.0, 0.0], 0.0, &tips, dt, [0.045, 0.045], 0.837, 0.00475, 0.3, 0.2, opts);
        assert!(wres.final_xy[0] > 0.01, "World: box must be pushed, x = {}", wres.final_xy[0]);
        assert!(
            wres.median_contact_gap_m >= wres.min_gap_m && wres.min_gap_m > 0.0 && wres.median_contact_gap_m < opts.d_hat,
            "World median contact gap {} must lie in [min gap {}, d_hat {})",
            wres.median_contact_gap_m, wres.min_gap_m, opts.d_hat
        );
    }
}

#[test]
fn test_affine_body_external_wrench_with_damping_reaches_terminal_velocity() {
    // Admittance-controlled tool (Zenodo 22802802 peg data): v = F / c_lin, omega = tau / c_ang at steady state.
    use ultisim::{AffineBody, FrictionParams, IpcParams, Mat3, Vec3};
    for &(f, tau, c_lin, c_ang) in &[
        ([2.0, -1.0, 0.5], [0.0, 0.0, 0.3], 900.0, 13.0),
        ([0.0, 3.0, 0.0], [0.2, 0.0, 0.0], 500.0, 5.0),
    ] {
        let mut body = AffineBody::new(
            Vec3::ZERO,
            Mat3::IDENTITY,
            0.03,
            [1e-4; 3],
            1e-5,
            1e9,
            vec![Vec3::ZERO],
        );
        body.ext_force = Vec3(f);
        body.ext_torque = Vec3(tau);
        body.lin_damping = c_lin;
        body.ang_damping = c_ang;
        let fr = FrictionParams {
            mu_static: 0.5,
            mu_kinetic: 0.5,
            v_stribeck: 0.01,
            eps_v: 1e-4,
        };
        let ipc = IpcParams {
            d_hat: 1e-4,
            kappa: 1e4,
        };
        let dt = 0.01;
        for _ in 0..20 {
            body.step_ipc(&[], ipc, fr, Vec3::ZERO, dt, 10);
        }
        let a0 = AffineBody::mat_a(&body.q);
        body.step_ipc(&[], ipc, fr, Vec3::ZERO, dt, 10);
        let v = [body.q_dot[0], body.q_dot[1], body.q_dot[2]];
        for k in 0..3 {
            assert!(
                (v[k] - f[k] / c_lin).abs() < 1e-3 * (f[k] / c_lin).abs().max(1e-6),
                "v[{k}] = {}, want {}",
                v[k],
                f[k] / c_lin
            );
        }
        // omega from dA = [omega]x A dt
        let a1 = AffineBody::mat_a(&body.q);
        let w = (a1 - a0).mul_mat(a1.transpose()) * (1.0 / dt);
        let omega = [w.0[2][1], w.0[0][2], w.0[1][0]];
        for k in 0..3 {
            assert!(
                (omega[k] - tau[k] / c_ang).abs() < 2e-2 * (tau[k] / c_ang).abs().max(1e-3),
                "omega[{k}] = {}, want {}",
                omega[k],
                tau[k] / c_ang
            );
        }
    }
}

#[test]
fn test_world_drive_matches_legacy_wrench_step_and_terminal_velocity() {
    // The World's Drive (external wrench + viscous damper on a body) against the legacy AffineBody step with
    // ext_force / ext_torque / damping, in free space at the same fixed step: same trajectory, and the
    // admittance steady state v = F / c_lin, omega = tau / c_ang.
    use std::sync::Arc;
    use ultisim::world::{Body, Drive, Pose};
    use ultisim::{AffineBody, IpcParams};
    let fr = FrictionParams { mu_static: 0.5, mu_kinetic: 0.5, v_stribeck: 0.01, eps_v: 1e-4 };
    for &(f, tau, c_lin, c_ang) in &[([2.0, -1.0, 0.5], [0.0, 0.0, 0.3], 900.0, 13.0), ([0.0, 3.0, 0.0], [0.2, 0.0, 0.0], 500.0, 5.0)] {
        let dt = 0.01;
        let mut legacy = AffineBody::new(V3::ZERO, M3::IDENTITY, 0.03, [1e-4; 3], 1e-5, 1e9, vec![V3::ZERO]);
        legacy.ext_force = V3(f);
        legacy.ext_torque = V3(tau);
        legacy.lin_damping = c_lin;
        legacy.ang_damping = c_ang;
        let opts = SolverOptions::from_kv(&["base=reference", "dt_max=0.01", "newton_tol_v=1e-10", "max_newton=200"]);
        let mut w = World::new(V3::ZERO, opts);
        let body = Body { mass: 0.03, second_moments: [1e-4; 3], volume: 1e-5, kappa_ortho: 1e9, samples: Arc::new(vec![V3::ZERO]), shape: None, friction: fr, radius: 1e-3 };
        let b = w.add_body(body, Pose::IDENTITY, V3::ZERO, V3::ZERO);
        w.add_drive(Drive { body: b, force: V3(f), torque: V3(tau), lin_damping: c_lin, ang_damping: c_ang });
        let mut a_prev = w.body_mat(b);
        for k in 1..=21 {
            a_prev = w.body_mat(b);
            legacy.step_ipc(&[], IpcParams { d_hat: 1e-4, kappa: 1e4 }, fr, V3::ZERO, dt, 50);
            w.advance_to(dt * k as f64);
            let q = w.body_pose_q(b);
            for i in 0..12 {
                assert!((q[i] - legacy.q[i]).abs() < 1e-7, "step {k} q[{i}]: World {} vs legacy {}", q[i], legacy.q[i]);
            }
        }
        for k in 0..3 {
            assert!((w.v[0].0[k] - f[k] / c_lin).abs() < 1e-3 * (f[k] / c_lin).abs().max(1e-6), "v[{k}] = {}, want {}", w.v[0].0[k], f[k] / c_lin);
        }
        let a1 = w.body_mat(b);
        let wx = (a1 - a_prev).mul_mat(a1.transpose()) * (1.0 / dt);
        let omega = [wx.0[2][1], wx.0[0][2], wx.0[1][0]];
        for k in 0..3 {
            assert!((omega[k] - tau[k] / c_ang).abs() < 2e-2 * (tau[k] / c_ang).abs().max(1e-3), "omega[{k}] = {}, want {}", omega[k], tau[k] / c_ang);
        }
    }
}

#[test]
fn test_world_ring_and_peg_benchmark_scenes_balance_contact_forces() {
    use ultisim::scene::{world_insertion_replay, world_peg_rollout};
    use ultisim::world::Pose;
    use ultisim::ContactGeometry;
    let mut opts = SolverOptions::fast();
    opts.multi_fidelity = None;
    // Copper ring case: the reference comes down the chamfer off the axis and stops 3 mm below the hole
    // floor. The ring centre ends inside the bore on the floor, and the reported contact force balances
    // the impedance spring.
    let (kp_xy, kp_z, kd, hole_r, top_z, depth) = (900.0, 1600.0, 60.0, 0.0012, 0.0045, 0.020);
    for &(off, mu) in &[(0.0008, 0.1), (0.0015, 0.25)] {
        let x_ref: Vec<[f64; 3]> = (0..150).map(|k| [off, 0.0, (0.008 - 0.0005 * k as f64).max(top_z - depth - 0.003)]).collect();
        let r = world_insertion_replay([off, 0.0, 0.008], &x_ref, 0.02, kp_xy, kp_z, kd, hole_r, hole_r + 0.0012, top_z, mu, opts);
        let (p, fz) = (r.positions[149], r.contact_fz[149]);
        assert!(r.min_gap_m > 0.0 && r.positions.len() == 150, "min gap {}", r.min_gap_m);
        assert!(p[0].hypot(p[1]) < hole_r, "offset {off}: ring centre ended {} m off the axis, bore radius {hole_r}", p[0].hypot(p[1]));
        let floor = top_z - depth;
        assert!(p[2] > floor && p[2] < floor + opts.d_hat, "offset {off}: ring at z = {}, floor {floor}", p[2]);
        let spring = kp_z * (p[2] - x_ref[149][2]);
        assert!((fz - spring).abs() < 1e-2 * spring, "offset {off}: contact fz {fz} N vs spring force {spring} N");
    }
    // Hex peg case: a 12 mm wide hexagonal prism pressed into the socket by a constant commanded wrench.
    // Once it rests on the floor the reported contact force is minus the commanded force.
    let pocket = ContactGeometry::HexPocket { center_xy: [0.0, 0.0], top_z: 0.03, depth: 0.02, inradius: 0.00688, yaw: 0.0 };
    let rc = 0.006 / std::f64::consts::FRAC_PI_6.cos();
    let mut pts = Vec::new();
    for k in 0..6 {
        let a = k as f64 * std::f64::consts::FRAC_PI_3 + std::f64::consts::FRAC_PI_6;
        for z in [-0.01, 0.01] {
            pts.push(V3::new(rc * a.cos(), rc * a.sin(), z));
        }
    }
    // The last three wrenches push a peg corner into a socket corner (at 30 deg), on and off its bisector: the
    // corner samples come within d_hat of two walls at once (two pieces of the field), and of the floor when
    // the peg seats. Under the last one the peg is still sliding down the corner at the end (not seated):
    // with the two walls as one field that slide stalled Newton on the corner bisector.
    let dir = |deg: f64| (2.0 * deg.to_radians().cos(), 2.0 * deg.to_radians().sin());
    let cases = [(0.0, 0.0, -5.0, true), (1.5, 0.0, -8.0, true), (dir(30.0).0, dir(30.0).1, -4.0, true), (dir(24.0).0, dir(24.0).1, -4.0, true), (dir(33.0).0, dir(33.0).1, -1.0, false)];
    for &(fx, fy, fz, seats) in &cases {
        let wrench = vec![(V3::new(fx, fy, fz), V3::ZERO); 30];
        let start = Pose::new(M3::IDENTITY, V3::new(0.0003, 0.0, 0.0215));
        let r = world_peg_rollout(pocket.clone(), 0.01, start, V3::ZERO, V3::ZERO, 0.4, [2e-5; 3], 600.0, 6.0, 0.3, 0.1, &wrench, pts.clone(), opts);
        assert!(r.min_gap_m > 0.0, "min gap {}", r.min_gap_m);
        assert_eq!(r.q_final[2] - 0.02 < opts.d_hat, seats, "wrench ({fx}, {fy}, {fz}): peg bottom {} m above the floor", r.q_final[2] - 0.02);
        let fc = r.contact_forces[29];
        for (k, want) in [-fx, -fy, -fz].into_iter().enumerate().take(if seats { 3 } else { 2 }) {
            assert!((fc.0[k] - want).abs() < 1e-2 * fz.abs().max(2.0), "wrench ({fx}, {fy}, {fz}): contact force {:?}, want {want} on axis {k}", fc.0);
        }
    }
}

#[test]
fn test_pocket_pieces_have_the_field_as_minimum_and_their_normals_as_gradients() {
    // The World puts one barrier on every piece of a pocket field (ContactGeometry::smooth_pieces). In free
    // space the smallest piece distance is the field itself, and every piece closer than 1 mm is smooth:
    // its normal is the finite-difference gradient of its own distance, also across the bisectors of the
    // floor-wall and wall-wall corners where the field's normal jumps.
    use ultisim::ContactGeometry;
    let mm = 1e-3;
    let hole = ContactGeometry::ChamferedHole { center_xy: [0.0, 0.0], top_z: 0.04, depth: 0.035, hole_radius: 14.0 * mm, chamfer_depth: 8.0 * mm, chamfer_radius: 22.0 * mm };
    let hex = ContactGeometry::HexPocket { center_xy: [0.0, 0.0], top_z: 0.04, depth: 0.025, inradius: 16.0 * mm, yaw: 0.2 };
    let pieces = |g: &ContactGeometry, p: V3| {
        let mut out = Vec::new();
        g.smooth_pieces(p, &mut |d, n| out.push((d, n)));
        out
    };
    for g in [hole, hex] {
        let (mut checked, mut multi) = (0, 0);
        for i in 0..40 {
            for j in 0..40 {
                for k in 0..30 {
                    let p = V3::new(-26.0 * mm + 1.3371 * mm * i as f64, -25.0 * mm + 1.2793 * mm * j as f64, 0.0052 + 1.2173 * mm * k as f64);
                    let (d, _) = g.signed_distance_and_normal(p);
                    if d <= 0.0 {
                        continue;
                    }
                    let ps = pieces(&g, p);
                    let min = ps.iter().map(|q| q.0).fold(f64::INFINITY, f64::min);
                    assert!((min - d).abs() < 1e-12, "{g:?} at {p:?}: smallest piece {min} vs field {d}");
                    let near: Vec<usize> = (0..ps.len()).filter(|&q| ps[q].0 < 1.0 * mm).collect();
                    multi += (near.len() > 1) as usize;
                    for q in near {
                        let h = 1e-7;
                        for a in 0..3 {
                            let mut e = V3::ZERO;
                            e.0[a] = h;
                            let fd = (pieces(&g, p + e)[q].0 - pieces(&g, p - e)[q].0) / (2.0 * h);
                            // Central differences err by about h / d where the piece curves (around its convex edges).
                            assert!((fd - ps[q].1 .0[a]).abs() < 1e-6 + 2.0 * h / ps[q].0, "{g:?} at {p:?}: piece {q} normal {:?} vs gradient {fd} on axis {a}", ps[q].1 .0);
                        }
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 500 && multi > 10, "{g:?}: {checked} piece gradients checked, {multi} points near two pieces");
    }
}

#[test]
fn test_v3_real_modeling_fixes_corner_gripper_and_incompressible_fem() {
    use ultisim::{PrecisionProfile, SimWorld};

    let tips: Vec<[f64; 2]> = (0..25)
        .map(|k| [-0.0495 + 0.0004 * (k as f64), 0.0445 - 0.0002 * (k as f64)])
        .collect();
    let push = SimWorld::run_planar_push_with_profile(
        [0.0, 0.0],
        0.0,
        &tips,
        0.01,
        [0.045, 0.045],
        0.837,
        0.00475,
        0.20,
        0.25,
        PrecisionProfile::BALANCED,
    );
    assert!(
        push.min_gap_m > 0.0,
        "corner push must stay penetration-free"
    );
    assert!(
        push.final_xy[0].hypot(push.final_xy[1]) > 1e-4 || push.final_theta.abs() > 1e-4,
        "corner push must transfer motion to block"
    );

    let cmds = vec![0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.9];
    let gr = SimWorld::run_gripper_8dof_with_profile(
        0.9,
        &cmds,
        0.05,
        1.0,
        1.0,
        0.20,
        0.0,
        1,
        PrecisionProfile::BALANCED,
    );
    assert_eq!(gr.openings.len(), cmds.len());
    assert!(
        gr.openings[7] < 0.75 && gr.openings[7] >= 0.19,
        "closed-loop gripper must close smoothly toward part stop"
    );

    let e_mod = 152_000.0;
    let l = 0.085;
    let h = 0.0005;
    let dxs = [0.0, 0.0425, 0.085];
    let el = SimWorld::run_biaxial_elastomer_with_profile(
        l,
        h,
        e_mod,
        0.49,
        &dxs,
        &dxs,
        PrecisionProfile::BALANCED,
    );
    let mu = e_mod / (2.0 * 1.49);
    let f_theory = mu * (l * h) * (2.0 - 2.0_f64.powi(-5));
    let rel_err = (el.force_x[2] - f_theory).abs() / f_theory;
    assert!(
        rel_err < 0.12,
        "2.0x incompressible biaxial FEM force {:.3} N vs theory {:.3} N",
        el.force_x[2],
        f_theory
    );
}

#[test]
fn test_world_200_jittered_starts_never_fail() {
    // Starts jittered by up to 1.5 mm per axis never fail a World step, in the analytic pockets and in the
    // real fixture mesh. With a pocket as ONE distance field, 25 of 200 chamfered-hole starts and 3 of 200
    // hex-pocket starts ended in LineSearchFailed or NewtonNotConverged at dt_min: a bottom sample sat on the
    // bisector of the concave floor-wall corner, where min(floor distance, wall distance) has a kink and the
    // barrier energy rises on both sides.
    use ultisim::batch::{unit, WorldBatch};
    use ultisim::scene::{fixture_seat_world, hole_insertion_world, FixtureSeat};
    use ultisim::world::WorldState;
    let opts = SolverOptions::fast();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let cases: [(&str, f64, World); 4] = [
        ("bolt in chamfered hole", 1.0, hole_insertion_world(false, [0.0, 0.0], opts)),
        ("part in hex pocket", 1.0, hole_insertion_world(true, [0.0, 0.0], opts)),
        ("M16 bolt in the analytic bore", 0.6, fixture_seat_world(FixtureSeat::BoltM16Bore, true, [0.0, 0.0], opts).world),
        ("M16 bolt in the real fixture mesh", 0.6, fixture_seat_world(FixtureSeat::BoltM16Bore, false, [0.0, 0.0], opts).world),
    ];
    for (name, t_end, template) in cases {
        let states: Vec<WorldState> = (0..200)
            .map(|seed| {
                let mut s = template.snapshot();
                s.x[0] = s.x[0] + V3::new(0.0015 * unit(seed, 0), 0.0015 * unit(seed, 1), 0.0);
                s
            })
            .collect();
        let mut batch = WorldBatch::new(template, states, threads, 1, true);
        let steps = (t_end / 0.05_f64).round() as usize;
        for k in 1..=steps {
            batch.advance_to(0.05 * k as f64); // a failed step panics in its worker and fails the test
        }
        for (seed, s) in batch.states.iter().enumerate() {
            assert!(s.stats.min_gap > 0.0 && s.x.iter().all(|v| v.0.iter().all(|c| c.is_finite())), "{name} seed {seed}");
        }
    }
}

#[test]
fn test_world_drive_and_spring_follow_mass_spring_damper_step_response() {
    // A body on an impedance spring (stiffness k, damper c_spring) with a Drive (damper c_drive, force F
    // switched on at t = 0): m x'' + (c_spring + c_drive) x' + k x = F from rest. Closed form, underdamped
    // and overdamped, on two axes with different stiffness at once.
    use std::sync::Arc;
    use ultisim::world::{Body, Drive, Pose, Spring};
    let step_response = |m: f64, c: f64, k: f64, f: f64, t: f64| -> f64 {
        let (xs, wn, zeta) = (f / k, (k / m).sqrt(), c / (2.0 * (k * m).sqrt()));
        if zeta < 1.0 {
            let wd = wn * (1.0 - zeta * zeta).sqrt();
            xs * (1.0 - (-zeta * wn * t).exp() * ((wd * t).cos() + zeta * wn / wd * (wd * t).sin()))
        } else {
            let s = wn * (zeta * zeta - 1.0).sqrt();
            let (r1, r2) = (-zeta * wn + s, -zeta * wn - s);
            xs * (1.0 - (r2 * (r1 * t).exp() - r1 * (r2 * t).exp()) / (r2 - r1))
        }
    };
    let fr = FrictionParams { mu_static: 0.5, mu_kinetic: 0.5, v_stribeck: 0.01, eps_v: 1e-4 };
    // (mass, k_x, k_z, c_spring, c_drive, F_x, F_z): zeta = 0.2 and 0.1 | 1.5 and 1.06 | spring damper only.
    for &(m, kx, kz, c_spring, c_drive, fx, fz) in &[(0.5, 200.0, 800.0, 1.0, 3.0, 1.0, -2.0), (0.5, 200.0, 400.0, 10.0, 20.0, 1.0, 1.0), (0.2, 500.0, 50.0, 2.0, 0.0, -0.5, 0.3)] {
        let opts = SolverOptions::from_kv(&["base=reference", "dt_max=1e-4", "newton_tol_v=1e-9", "max_newton=200"]);
        let mut w = World::new(V3::ZERO, opts);
        let body = Body { mass: m, second_moments: [1e-4; 3], volume: 1e-5, kappa_ortho: 1e9, samples: Arc::new(vec![V3::ZERO]), shape: None, friction: fr, radius: 1e-3 };
        let b = w.add_body(body, Pose::IDENTITY, V3::ZERO, V3::ZERO);
        let k = w.add_kinematic(Vec::new(), None, fr, 0.0, Pose::IDENTITY);
        w.add_spring(Spring { body: b, kin: k, stiffness: V3::new(kx, 0.0, kz), damping: c_spring });
        w.add_drive(Drive { body: b, force: V3::new(fx, 0.0, fz), torque: V3::ZERO, lin_damping: c_drive, ang_damping: 0.0 });
        let c = c_spring + c_drive;
        for i in 1..=50 {
            let t = 0.01 * i as f64;
            w.advance_to(t);
            let p = w.body_pos(b);
            for (axis, kk, ff) in [(0, kx, fx), (2, kz, fz)] {
                let want = step_response(m, c, kk, ff, t);
                // Backward Euler at 0.1 ms damps the oscillation by about h wn^2 t / 2 (under 2% here).
                assert!((p.0[axis] - want).abs() < 0.02 * (ff / kk).abs(), "m {m} k {kk} c {c} F {ff}: x({t}) = {} vs closed form {want}", p.0[axis]);
            }
            assert!(p.0[1].abs() < 1e-12, "no force on y, got {}", p.0[1]);
        }
    }
}

/// Every energy term's analytic gradient (and exact Hessian where one is exposed) must match central finite
/// differences of the energy (of the gradient), at random states: barrier, friction in stick and slip, the
/// affine body's orthogonality energy, and the finite-element pad energy.
#[test]
fn test_energy_terms_match_finite_differences() {
    use ultisim::abd::ortho_energy_grad_hess;
    use ultisim::ipc::{ipc_barrier, ipc_friction, ipc_friction_majorized};
    use ultisim::math::project_sym_psd_rel;
    use ultisim::{FemMesh, FrictionParams, Vec3};
    let mut seed = 2026u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let close = |a: f64, b: f64, what: &str| {
        assert!((a - b).abs() <= 1e-5 * (a.abs() + b.abs()) + 1e-9, "{what}: analytic {a:e} vs finite difference {b:e}");
    };

    // Barrier: dE/dd and d2E/dd2 over the active range.
    for k in 0..40 {
        let (d_hat, kappa) = (8.0e-4, 5.0e4);
        let d = d_hat * (0.02 + 0.97 * (k as f64 + 0.5) / 40.0);
        let h = 1e-6 * d;
        let (_, de, d2e) = ipc_barrier(d, d_hat, kappa);
        let (ep, dep, _) = ipc_barrier(d + h, d_hat, kappa);
        let (em, dem, _) = ipc_barrier(d - h, d_hat, kappa);
        close(de, (ep - em) / (2.0 * h), "barrier gradient");
        close(d2e, (dep - dem) / (2.0 * h), "barrier Hessian");
    }

    // Friction with a constant coefficient (mu_static = mu_kinetic): gradient everywhere, exact Hessian away
    // from the stick boundary; the majorized variant must return the same energy and gradient.
    let fr = FrictionParams { mu_static: 0.5, mu_kinetic: 0.5, v_stribeck: 0.01, eps_v: 1.0e-3 };
    let (dt, lambda) = (0.01, 30.0);
    let eps_u = fr.eps_v * dt;
    let n = Vec3::new(0.0, 0.0, 1.0);
    for k in 0..40 {
        let r = eps_u * [0.05, 0.4, 0.9, 1.5, 20.0][k % 5];
        let ang = rnd() * 3.0;
        let u = Vec3::new(r * ang.cos(), r * ang.sin(), 0.0);
        let (e, g, hess) = ipc_friction(u, n, lambda, dt, fr);
        let (em, gm, _) = ipc_friction_majorized(u, n, lambda, dt, fr);
        close(e, em, "majorized friction energy");
        let h = 1e-6 * r;
        for a in 0..2 {
            let mut du = Vec3::ZERO;
            du.0[a] = h;
            let (ep, gp, _) = ipc_friction(u + du, n, lambda, dt, fr);
            let (emn, gmn, _) = ipc_friction(u - du, n, lambda, dt, fr);
            close(g.0[a], (ep - emn) / (2.0 * h), "friction gradient");
            close(gm.0[a], g.0[a], "majorized friction gradient");
            for b in 0..2 {
                close(hess.0[b][a], (gp.0[b] - gmn.0[b]) / (2.0 * h), "friction Hessian");
            }
        }
    }

    // Orthogonality energy of the affine body: gradient at random affine matrices near and far from a rotation.
    for k in 0..20 {
        let mut q = [0.0; 12];
        for (i, v) in q.iter_mut().enumerate() {
            *v = if i >= 3 && (i - 3) % 4 == 0 { 1.0 } else { 0.0 } + [0.01, 0.3][k % 2] * rnd();
        }
        let coeff = 6.0e4;
        let (_, g, _) = ortho_energy_grad_hess(&q, coeff, project_sym_psd_rel::<9>);
        for i in 3..12 {
            let h = 1e-6;
            let (mut qp, mut qm) = (q, q);
            qp[i] += h;
            qm[i] -= h;
            let fd = (ortho_energy_grad_hess(&qp, coeff, project_sym_psd_rel::<9>).0 - ortho_energy_grad_hess(&qm, coeff, project_sym_psd_rel::<9>).0) / (2.0 * h);
            close(g[i], fd, "orthogonality gradient");
        }
    }

    // Finite-element pad: nodal gradient vs energy, exact element Hessian vs gradient, at a random deformation.
    let mat = Material { youngs_modulus: 2.0e6, poisson_ratio: 0.45, density: 1150.0 };
    let mesh = FemMesh::box_tet_mesh(Vec3::ZERO, Vec3::new(0.02, 0.01, 0.006), [2, 1, 1], mat);
    let x: Vec<Vec3> = mesh.rest_pos.iter().map(|p| *p + Vec3::new(rnd(), rnd(), rnd()) * 4.0e-4).collect();
    let energy_grad = |x: &[Vec3]| {
        let mut g = vec![Vec3::ZERO; x.len()];
        (mesh.energy_and_grad(x, &mut g), g)
    };
    let (_, g) = energy_grad(&x);
    let h = 1e-8;
    for node in 0..x.len() {
        for a in 0..3 {
            let (mut xp, mut xm) = (x.clone(), x.clone());
            xp[node].0[a] += h;
            xm[node].0[a] -= h;
            close(g[node].0[a], (energy_grad(&xp).0 - energy_grad(&xm).0) / (2.0 * h), "FEM gradient");
        }
    }
    let single = FemMesh::box_tet_mesh(Vec3::ZERO, Vec3::new(0.01, 0.01, 0.01), [1, 1, 1], mat);
    let xs: Vec<Vec3> = single.rest_pos.iter().map(|p| *p + Vec3::new(rnd(), rnd(), rnd()) * 5.0e-4).collect();
    for ti in 0..single.tets.len() {
        let hess = single.tet_hessian(&xs, ti, false);
        let mut only = single.clone();
        only.tets = vec![single.tets[ti]];
        only.precomp = vec![single.precomp[ti].clone()];
        let grad_of = |x: &[Vec3]| {
            let mut g = vec![Vec3::ZERO; x.len()];
            only.energy_and_grad(x, &mut g);
            g
        };
        for (cb, &nb) in single.tets[ti].iter().enumerate() {
            for b in 0..3 {
                let (mut xp, mut xm) = (xs.clone(), xs.clone());
                xp[nb].0[b] += h;
                xm[nb].0[b] -= h;
                let (gp, gm) = (grad_of(&xp), grad_of(&xm));
                for (ca, &na) in single.tets[ti].iter().enumerate() {
                    for a in 0..3 {
                        let fd = (gp[na].0[a] - gm[na].0[a]) / (2.0 * h);
                        let an = hess[ca * 3 + a][cb * 3 + b];
                        assert!((an - fd).abs() <= 1e-4 * (an.abs() + fd.abs()) + 1e-3, "FEM Hessian: analytic {an:e} vs finite difference {fd:e}");
                    }
                }
            }
        }
    }
}

/// Coulomb friction thresholds in the World, on a block under tilted gravity (an incline of angle theta):
/// it must hold when tan(theta) < mu and slide at g (sin(theta) - mu cos(theta)) when tan(theta) > mu.
#[test]
fn test_world_block_on_incline_holds_below_and_slides_above_the_friction_angle() {
    use std::sync::Arc;
    use ultisim::world::{Body, Pose};
    use ultisim::{ContactGeometry, FrictionParams};
    let (mu, half, mass, g) = (0.4_f64, 0.01_f64, 0.1_f64, 9.81_f64);
    // Tolerance on the effective coefficient: the reference configuration is within 0.5%; the fast one
    // (one lagged friction pass per step) applies about 2% too little friction, bounded here at 3%.
    for (slope, opts, tol) in [0.2, 0.3, 0.38, 0.42, 0.5, 0.8].into_iter().flat_map(|s| [(s, SolverOptions::fast(), 0.03), (s, SolverOptions::reference(), 0.005)]) {
        let theta = f64::atan(slope);
        let fric = FrictionParams { mu_static: mu, mu_kinetic: mu, v_stribeck: 0.05, eps_v: 1e-5 };
        let mut samples = Vec::new();
        for &sx in &[-1.0, 1.0] {
            for &sy in &[-1.0, 1.0] {
                for &sz in &[-1.0, 1.0] {
                    samples.push(V3::new(sx * half, sy * half, sz * half));
                }
            }
        }
        let i = mass * (2.0 * half).powi(2) / 6.0;
        let body = Body::from_inertia(mass, [i, i, i], (2.0 * half).powi(3), 1e8, samples, None, fric, half * 1.7321);
        let mut w = World::new(V3::new(g * theta.sin(), 0.0, -g * theta.cos()), opts);
        w.add_static(Arc::new(ContactGeometry::Plane { point: V3::ZERO, normal: V3::new(0.0, 0.0, 1.0) }), fric);
        let b = w.add_body(body, Pose::new(M3::IDENTITY, V3::new(0.0, 0.0, half + 0.5 * opts.d_hat)), V3::ZERO, V3::ZERO);
        w.advance_to(0.2); // settle onto the barrier
        let x0 = w.body_pos(b).0[0];
        let t = 0.5;
        w.advance_to(0.2 + t);
        let dx = w.body_pos(b).0[0] - x0;
        if slope < mu {
            assert!(dx.abs() < 2.0e-5, "slope {slope}: block must hold, moved {dx:e} m");
        } else {
            // It also slid during the 0.2 s of settling: x(t) - x(0.2) = a (0.2 t + t^2 / 2), a = g cos(theta) (slope - mu).
            let mu_eff = slope - dx / (0.2 * t + 0.5 * t * t) / (g * theta.cos());
            assert!((mu_eff - mu).abs() < tol * mu, "slope {slope}: effective friction coefficient {mu_eff:.4}, expected {mu}");
        }
    }
}
