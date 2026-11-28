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
    let fine = world_drop_episode(no_mf);
    let fast = world_drop_episode(SolverOptions::fast());
    let reference = world_drop_episode(SolverOptions::reference());
    let dev = |a: &[[f64; 3]], b: &[[f64; 3]]| -> f64 {
        a.iter().zip(b).map(|(p, q)| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt()).fold(0.0, f64::max)
    };
    let d_mf = dev(&fast.samples, &fine.samples);
    let d_ref = dev(&fast.samples, &reference.samples);
    println!("DROP: mf dev={:.3e} m (newton {} vs {}, wall {:.4}s vs {:.4}s, coarse steps {}), fast vs ref dev={:.3e} m (ref newton {}, wall {:.4}s)", d_mf, fast.newton_iters, fine.newton_iters, fast.wall_s, fine.wall_s, fast.coarse_steps, d_ref, reference.newton_iters, reference.wall_s);
    assert!(d_mf < 1.0e-4, "multi-fidelity deviates {d_mf:e} m");
    // Work, not wall time (wall time is unreliable on a loaded machine): Newton iterations.
    assert!(fast.coarse_steps > 0 && fast.newton_iters < fine.newton_iters, "multi-fidelity saves no Newton work: {} vs {}", fast.newton_iters, fine.newton_iters);
    assert!(fast.newton_iters < reference.newton_iters, "fast config does more Newton work than the reference: {} vs {}", fast.newton_iters, reference.newton_iters);
}

#[test]
fn test_world_leaning_bolt_rest_does_not_depend_on_newton_start() {
    // A physical answer must not depend on where Newton starts: previous state, inertial
    // predictor, or a perturbed start must all hold the +8 deg bolt still for 60 s.
    use ultisim::world::NewtonStart;
    let mut finals = Vec::new();
    for start in [NewtonStart::Previous, NewtonStart::Predictor, NewtonStart::Perturbed] {
        let mut opts = SolverOptions::fast();
        opts.newton_start = start;
        let r = world_leaning_bolt(8.0, 60.0, opts);
        println!("START {start:?}: final={:.5} deg, drift={:.5} deg, rest_gap_max={:.3e} m, steps={}, newton={}, wall={:.2}s", r.final_tilt_deg, r.drift_deg, r.rest_gap_max_m, r.steps, r.newton_iters, r.wall_s);
        assert!(r.drift_deg < 0.05, "{start:?}: creep {:.4} deg", r.drift_deg);
        assert!(r.min_gap_m > 0.0, "{start:?}: penetration {:e}", r.min_gap_m);
        finals.push(r.final_tilt_deg);
    }
    let spread = finals.iter().cloned().fold(f64::NEG_INFINITY, f64::max) - finals.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(spread < 0.05, "final tilt depends on the Newton start: {finals:?}");
}

// ----- Discrete adjoint through contact trajectories -----
use ultisim::math::{Mat3 as M3, Vec3 as V3};
use ultisim::scene::{drive_push, push_world, sliding_block_world};
use ultisim::world::{LagMode, Param, ShapeSrc, World};

/// Differentiable configuration: fixed 1 ms steps, fixed kappa, dense solve, tight Newton.
fn diff_opts() -> SolverOptions {
    SolverOptions::from_kv(&["base=reference", "friction_passes=1", "adaptive_kappa=0", "newton_tol_v=1e-8", "max_newton=200", "max_kin_rounds=1000"])
}

/// Final pose error of body 0: |p - p*|^2 + r^2 sum_k |a_k - a_k*|^2 with the height error
/// weighted 1e6 so the micrometre contact gap (set by the barrier stiffness) counts; and dL/dx.
fn pose_loss(w: &World, target: &[V3; 4], r: f64) -> (f64, Vec<V3>) {
    let mut dl = vec![V3::ZERO; w.x.len()];
    let mut l = 0.0;
    for k in 0..4 {
        let d = w.x[k] - target[k];
        for c in 0..3 {
            let wk = if k > 0 { r * r } else if c == 2 { 1e6 } else { 1.0 };
            l += wk * d.0[c] * d.0[c];
            dl[k].0[c] = 2.0 * wk * d.0[c];
        }
    }
    (l, dl)
}

#[test]
fn test_world_adjoint_matches_finite_differences_through_contact() {
    // Off-centre push: pusher 1 mm behind the block's -x face, 10 mm off-axis, 50 mm/s for 0.3 s.
    let push_tips: Vec<[f64; 2]> = (0..76).map(|s| [-0.045 - 0.00475 - 0.001 + 0.05 * 0.004 * s as f64, 0.01]).collect();
    type Build = Box<dyn Fn(&[(Param, f64)], Option<(ultisim::world::LagTape, LagMode)>, bool) -> World>;
    let scenes: Vec<(&str, Vec<Param>, Build)> = vec![
        (
            "sliding block",
            vec![Param::Friction(ShapeSrc::Static(0)), Param::Kappa, Param::Mass(0)],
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
            vec![Param::Friction(ShapeSrc::Static(0)), Param::Friction(ShapeSrc::Body(0)), Param::Kappa, Param::Mass(0)],
            Box::new(move |ps, replay, tape| {
                let (mut w, k) = push_world([0.0, 0.0], 0.0, push_tips[0], [0.045, 0.045], 0.837, 0.00475, 0.3, 0.2, diff_opts());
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
            let l = |v: f64| pose_loss(&build(&[(p, v)], replay.map(|m| (tape.clone(), m)), false), &target, r).0;
            (l(v0 + d) - l(v0 - d)) / (2.0 * d)
        };
        let t0 = std::time::Instant::now();
        let frozen = base.adjoint(&dl, &zero, params, LagMode::Frozen);
        let t1 = std::time::Instant::now();
        let diff = base.adjoint(&dl, &zero, params, LagMode::Differentiated);
        println!("ADJ {name}: {} steps, adjoint wall frozen {:.2}s differentiated {:.2}s", base.stats.steps, (t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
        for (i, &p) in params.iter().enumerate() {
            let fd_full = fd(p, None);
            let fd_frozen = fd(p, Some(LagMode::Frozen));
            let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-300);
            println!(
                "ADJ {name} {p:?}: differentiated {:.6e} vs fd {fd_full:.6e} (rel {:.2e}); frozen-lag adjoint {:.6e} vs fd of frozen-lag model {fd_frozen:.6e} (rel {:.2e}), vs fd {:.2e}",
                diff[i], rel(diff[i], fd_full), frozen[i], rel(frozen[i], fd_frozen), rel(frozen[i], fd_full)
            );
            assert!(rel(diff[i], fd_full) < 1e-3, "{name} {p:?}: adjoint {} vs finite difference {fd_full}", diff[i]);
            assert!(rel(frozen[i], fd_frozen) < 1e-3, "{name} {p:?}: frozen-lag adjoint {} vs finite difference {fd_frozen}", frozen[i]);
        }
    }
}
