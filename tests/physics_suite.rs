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
fn test_pocket_sdf_just_below_top_face_outside_mouth_is_shallow() {
    // A point 0.2 mm under the socket's top face, well outside the mouth, is 0.2 mm deep (normal +z), not
    // measured against the mouth's chamfer cone (found replaying the real hex-peg data, Zenodo 22802802).
    use ultisim::{ContactGeometry, Vec3};
    let hex = ContactGeometry::HexPocket { center_xy: [0.0, 0.0], top_z: 0.05, depth: 0.05, inradius: 0.0277, yaw: 0.0 };
    let hole = ContactGeometry::ChamferedHole {
        center_xy: [0.0, 0.0], top_z: 0.05, depth: 0.05, hole_radius: 0.014, chamfer_depth: 0.008, chamfer_radius: 0.022,
    };
    for (g, r) in [(hex, 0.043), (hole, 0.035), (hex, 0.080), (hole, 0.060)] {
        let (d, n) = g.signed_distance_and_normal(Vec3::new(r, 0.0, 0.0498));
        assert!((d + 2.0e-4).abs() < 1e-9, "depth {d} at r = {r}, want -0.0002");
        assert!((n.0[2] - 1.0).abs() < 1e-12, "normal {:?}, want +z", n.0);
    }
}
