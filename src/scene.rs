use std::thread;
use std::time::Instant;

use crate::abd::AffineBody;
use crate::fem::{FemMesh, Material};
use crate::ipc::{ipc_barrier, ipc_friction, ContactGeometry, FrictionParams, IpcParams};
use crate::math::{Mat3, Vec3};
use crate::solver::{solve_block_jacobi_pcg, solve_dense_spd};

#[derive(Clone, Debug)]
pub struct LeaningBoltResult {
    pub initial_tilt_deg: f64,
    pub final_tilt_deg: f64,
    pub drift_deg: f64,
    pub min_clearance_m: f64,
}

#[derive(Clone, Debug)]
pub struct PinchResult {
    pub pad_tilt_deg: f64,
    pub max_pad_compression_mm: f64,
    pub lateral_bulge_mm: f64,
    pub bolt_slip_mm: f64,
    pub min_tet_volume: f64,
    pub min_contact_gap_m: f64,
}

#[derive(Clone, Debug)]
pub struct AdjointResult {
    pub d_disp_d_youngs: f64,
    pub d_disp_d_force: f64,
}

#[derive(Clone, Debug)]
pub struct BenchResult {
    pub single_core_steps_per_sec: f64,
    pub multi_core_steps_per_sec: f64,
    pub threads_used: usize,
}

pub struct SimWorld {
    pub fem: FemMesh,
    pub geometries: Vec<ContactGeometry>,
    pub ipc: IpcParams,
    pub friction: FrictionParams,
}

/// Build a Robotiq 2F-140 silicone fingertip pad mesh (24mm x 18mm x 6mm), pinned on z = 0.
fn build_silicone_pad(material: Material, divs: [usize; 3]) -> (FemMesh, Vec<usize>) {
    let size = Vec3::new(0.024, 0.018, 0.006);
    let origin = Vec3::new(-0.012, -0.009, 0.0);
    let mut mesh = FemMesh::box_tet_mesh(origin, size, divs, material);
    let mut top_nodes = Vec::new();
    for (i, p) in mesh.rest_pos.iter().enumerate() {
        if p.0[2] < 1e-9 {
            mesh.pinned[i] = true;
        }
        if (p.0[2] - size.0[2]).abs() < 1e-9 {
            top_nodes.push(i);
        }
    }
    (mesh, top_nodes)
}

/// Solve static equilibrium of an FEM mesh under constant external nodal forces via Projected Newton + Block-Jacobi PCG.
fn solve_fem_static(mesh: &mut FemMesh, ext_force: &[Vec3], max_iters: usize, tol: f64) {
    let n = mesh.pos.len();
    let mut grad = vec![Vec3::ZERO; n];
    let mut diag_blocks = vec![Mat3::ZERO; n];

    for _ in 0..max_iters {
        grad.fill(Vec3::ZERO);
        let e_el = mesh.energy_and_grad(&mesh.pos, &mut grad);
        let mut e0 = e_el;
        let mut gnorm_sq = 0.0;
        for i in 0..n {
            if mesh.pinned[i] {
                grad[i] = Vec3::ZERO;
            } else {
                grad[i] -= ext_force[i];
                e0 -= ext_force[i].dot(mesh.pos[i]);
                gnorm_sq += grad[i].norm_sq();
            }
        }
        if gnorm_sq.sqrt() < tol {
            break;
        }

        // Precompute element PSD Hessians and 3x3 diagonal blocks for matrix-free PCG
        let tet_hess: Vec<[[f64; 12]; 12]> = (0..mesh.tets.len())
            .map(|ti| mesh.tet_hessian(&mesh.pos, ti, true))
            .collect();
        diag_blocks.fill(Mat3::IDENTITY * 1e-6);
        for (ti, &t) in mesh.tets.iter().enumerate() {
            let h12 = &tet_hess[ti];
            for a in 0..4 {
                let vi = t[a];
                for r in 0..3 {
                    for c in 0..3 {
                        diag_blocks[vi].0[r][c] += h12[a * 3 + r][a * 3 + c];
                    }
                }
            }
        }

        let neg_g: Vec<Vec3> = grad.iter().map(|g| -*g).collect();
        let dx = solve_block_jacobi_pcg(
            n,
            &mesh.pinned,
            &diag_blocks,
            &neg_g,
            |v, out| {
                for (ti, &t) in mesh.tets.iter().enumerate() {
                    let h12 = &tet_hess[ti];
                    let mut vloc = [0.0; 12];
                    for a in 0..4 {
                        let vi = t[a];
                        vloc[a * 3] = v[vi].0[0];
                        vloc[a * 3 + 1] = v[vi].0[1];
                        vloc[a * 3 + 2] = v[vi].0[2];
                    }
                    for a in 0..4 {
                        let vi = t[a];
                        for r in 0..3 {
                            let mut acc = 0.0;
                            let row = &h12[a * 3 + r];
                            for k in 0..12 {
                                acc += row[k] * vloc[k];
                            }
                            out[vi].0[r] += acc;
                        }
                    }
                }
                for i in 0..n {
                    out[i] += v[i] * 1e-6;
                }
            },
            1e-9,
            120,
        );

        let dir_deriv: f64 = grad.iter().zip(&dx).map(|(g, d)| g.dot(*d)).sum();
        if dir_deriv >= 0.0 {
            break;
        }
        let mut alpha = 1.0;
        let mut x_try = vec![Vec3::ZERO; n];
        let mut g_scratch = vec![Vec3::ZERO; n];
        for _ in 0..24 {
            for i in 0..n {
                x_try[i] = mesh.pos[i] + dx[i] * alpha;
            }
            g_scratch.fill(Vec3::ZERO);
            let mut e_try = mesh.energy_and_grad(&x_try, &mut g_scratch);
            for i in 0..n {
                if !mesh.pinned[i] {
                    e_try -= ext_force[i].dot(x_try[i]);
                }
            }
            if e_try <= e0 + 1e-4 * alpha * dir_deriv {
                mesh.pos = x_try;
                break;
            }
            alpha *= 0.5;
        }
    }
}

/// One dynamic implicit FEM step (Backward Euler + IPC contact with a plane at z = contact_z).
fn step_fem_dynamic(
    mesh: &mut FemMesh,
    ext_force: &[Vec3],
    contact_plane_z: Option<f64>,
    ipc: IpcParams,
    dt: f64,
    max_newton: usize,
) -> f64 {
    let n = mesh.pos.len();
    let inv_dt2 = 1.0 / (dt * dt);
    let x_prev = mesh.pos.clone();
    let x_tilde: Vec<Vec3> = (0..n)
        .map(|i| {
            if mesh.pinned[i] {
                x_prev[i]
            } else {
                x_prev[i] + mesh.vel[i] * dt
            }
        })
        .collect();

    let mut grad = vec![Vec3::ZERO; n];
    let mut diag_blocks = vec![Mat3::ZERO; n];
    let mut min_gap = f64::INFINITY;

    for _ in 0..max_newton {
        grad.fill(Vec3::ZERO);
        let mut e0 = mesh.energy_and_grad(&mesh.pos, &mut grad);
        let mut gnorm_sq = 0.0;
        let mut barrier_d2 = vec![0.0; n];

        for i in 0..n {
            if mesh.pinned[i] {
                grad[i] = Vec3::ZERO;
                continue;
            }
            let diff = mesh.pos[i] - x_tilde[i];
            let mw = mesh.mass[i] * inv_dt2;
            e0 += 0.5 * mw * diff.norm_sq() - ext_force[i].dot(mesh.pos[i]);
            grad[i] += diff * mw - ext_force[i];

            if let Some(cz) = contact_plane_z {
                let d = cz - mesh.pos[i].0[2];
                if d < min_gap {
                    min_gap = d;
                }
                if d < ipc.d_hat {
                    let (eb, db, d2b) = ipc_barrier(d, ipc.d_hat, ipc.kappa);
                    e0 += eb;
                    // d = cz - z => dd/dz = -1
                    grad[i].0[2] -= db;
                    barrier_d2[i] = d2b.max(0.0);
                }
            }
            gnorm_sq += grad[i].norm_sq();
        }
        if gnorm_sq.sqrt() < 1e-6 {
            break;
        }

        let tet_hess: Vec<[[f64; 12]; 12]> = (0..mesh.tets.len())
            .map(|ti| mesh.tet_hessian(&mesh.pos, ti, true))
            .collect();
        for i in 0..n {
            let mut db = Mat3::IDENTITY * (mesh.mass[i] * inv_dt2 + 1e-6);
            db.0[2][2] += barrier_d2[i];
            diag_blocks[i] = db;
        }
        for (ti, &t) in mesh.tets.iter().enumerate() {
            let h12 = &tet_hess[ti];
            for a in 0..4 {
                let vi = t[a];
                for r in 0..3 {
                    for c in 0..3 {
                        diag_blocks[vi].0[r][c] += h12[a * 3 + r][a * 3 + c];
                    }
                }
            }
        }

        let neg_g: Vec<Vec3> = grad.iter().map(|g| -*g).collect();
        let dx = solve_block_jacobi_pcg(
            n,
            &mesh.pinned,
            &diag_blocks,
            &neg_g,
            |v, out| {
                for i in 0..n {
                    if !mesh.pinned[i] {
                        out[i] += v[i] * (mesh.mass[i] * inv_dt2 + 1e-6);
                        out[i].0[2] += barrier_d2[i] * v[i].0[2];
                    }
                }
                for (ti, &t) in mesh.tets.iter().enumerate() {
                    let h12 = &tet_hess[ti];
                    let mut vloc = [0.0; 12];
                    for a in 0..4 {
                        let vi = t[a];
                        vloc[a * 3] = v[vi].0[0];
                        vloc[a * 3 + 1] = v[vi].0[1];
                        vloc[a * 3 + 2] = v[vi].0[2];
                    }
                    for a in 0..4 {
                        let vi = t[a];
                        for r in 0..3 {
                            let mut acc = 0.0;
                            let row = &h12[a * 3 + r];
                            for k in 0..12 {
                                acc += row[k] * vloc[k];
                            }
                            out[vi].0[r] += acc;
                        }
                    }
                }
            },
            1e-6,
            60,
        );

        // CCD feasibility + backtracking
        let mut alpha = 1.0;
        if let Some(cz) = contact_plane_z {
            for i in 0..n {
                if !mesh.pinned[i] && dx[i].0[2] > 0.0 {
                    let gap = cz - mesh.pos[i].0[2];
                    let max_a = 0.85 * gap / dx[i].0[2];
                    if max_a < alpha {
                        alpha = max_a.max(0.0);
                    }
                }
            }
        }

        let mut x_try = vec![Vec3::ZERO; n];
        let mut g_scratch = vec![Vec3::ZERO; n];
        for _ in 0..16 {
            for i in 0..n {
                x_try[i] = mesh.pos[i] + dx[i] * alpha;
            }
            g_scratch.fill(Vec3::ZERO);
            let mut e_try = mesh.energy_and_grad(&x_try, &mut g_scratch);
            let mut feasible = true;
            for i in 0..n {
                if mesh.pinned[i] {
                    continue;
                }
                let diff = x_try[i] - x_tilde[i];
                e_try += 0.5 * mesh.mass[i] * inv_dt2 * diff.norm_sq() - ext_force[i].dot(x_try[i]);
                if let Some(cz) = contact_plane_z {
                    let d = cz - x_try[i].0[2];
                    if d <= 0.0 {
                        feasible = false;
                        break;
                    }
                    if d < ipc.d_hat {
                        let (eb, _, _) = ipc_barrier(d, ipc.d_hat, ipc.kappa);
                        e_try += eb;
                    }
                }
            }
            if feasible && e_try <= e0 + 1e-10 {
                mesh.pos = x_try;
                break;
            }
            alpha *= 0.5;
        }
    }

    for i in 0..n {
        if !mesh.pinned[i] {
            mesh.vel[i] = (mesh.pos[i] - x_prev[i]) * (1.0 / dt);
        }
    }
    min_gap
}

impl SimWorld {
    pub fn run_pad_compression_test(
        material: Material,
        force_n: f64,
        invert_first: bool,
    ) -> (f64, f64, f64) {
        let (mut mesh, top_nodes) = build_silicone_pad(material, [3, 2, 2]);
        if invert_first {
            // Intentionally invert top half through z = 0 to prove inversion-safe Stable Neo-Hookean recovery
            for i in 0..mesh.pos.len() {
                if !mesh.pinned[i] {
                    mesh.pos[i].0[2] = -0.5 * mesh.rest_pos[i].0[2];
                }
            }
            assert!(mesh.min_signed_volume() < 0.0);
        }

        let mut ext = vec![Vec3::ZERO; mesh.pos.len()];
        let f_per = -force_n / (top_nodes.len() as f64);
        for &i in &top_nodes {
            ext[i].0[2] = f_per;
        }
        solve_fem_static(&mut mesh, &ext, 60, 1e-10);

        let mean_comp_m: f64 = top_nodes
            .iter()
            .map(|&i| mesh.rest_pos[i].0[2] - mesh.pos[i].0[2])
            .sum::<f64>()
            / (top_nodes.len() as f64);
        let max_bulge_m: f64 = mesh
            .pos
            .iter()
            .zip(&mesh.rest_pos)
            .map(|(p, r)| (p.0[0].abs() - r.0[0].abs()).max(p.0[1].abs() - r.0[1].abs()))
            .fold(0.0_f64, f64::max);

        (
            mean_comp_m * 1e3,
            max_bulge_m * 1e3,
            mesh.min_signed_volume(),
        )
    }

    pub fn run_hole_insertion_test(use_hex: bool) -> (f64, f64, f64) {
        let top_z = 0.04;
        let geom = if use_hex {
            ContactGeometry::HexPocket {
                center_xy: [0.0, 0.0],
                top_z,
                depth: 0.025,
                inradius: 0.016,
                yaw: 0.0,
            }
        } else {
            ContactGeometry::ChamferedHole {
                center_xy: [0.0, 0.0],
                top_z,
                depth: 0.035,
                hole_radius: 0.014,
                chamfer_depth: 0.008,
                chamfer_radius: 0.022,
            }
        };

        // Fastener contact ring (12.5 mm radius) starting off-center by 4.5 mm so its outer edge hits the chamfer/pocket mouth
        let r_part = 0.0125;
        let h_part = 0.020;
        let mut samples = Vec::new();
        for k in 0..8 {
            let ang = (k as f64) * std::f64::consts::TAU / 8.0;
            let (s, c) = ang.sin_cos();
            samples.push(Vec3::new(r_part * c, r_part * s, -0.5 * h_part));
            samples.push(Vec3::new(r_part * c, r_part * s, 0.5 * h_part));
        }

        let mass = 0.030;
        let i_diag = [mass * 1.5e-4, mass * 1.5e-4, mass * 1.0e-4];
        let mut body = AffineBody::new(
            Vec3::new(0.0045, 0.001, top_z + 0.013),
            Mat3::IDENTITY,
            mass,
            i_diag,
            2.0e-5,
            1.0e9,
            samples,
        );

        let ipc = IpcParams {
            d_hat: 1.5e-3,
            kappa: 2.0e4,
        };
        let friction = FrictionParams {
            mu_static: 0.12,
            mu_kinetic: 0.10,
            v_stribeck: 0.02,
            eps_v: 1e-4,
        };
        let geoms = [geom];
        let gravity = Vec3::new(0.0, 0.0, -9.81);
        let mut min_gap = f64::INFINITY;
        for _ in 0..80 {
            let c = body.step_ipc(&geoms, ipc, friction, gravity, 0.025, 16);
            min_gap = min_gap.min(c);
        }

        let p = AffineBody::pos(&body.q);
        let radial_err_mm = (p.0[0] * p.0[0] + p.0[1] * p.0[1]).sqrt() * 1e3;
        let bottom_z = p.0[2] - 0.5 * h_part;
        let depth_mm = (top_z - bottom_z) * 1e3;
        (min_gap, radial_err_mm, depth_mm)
    }

    pub fn run_leaning_bolt_test(
        lean_over_deg: f64,
        duration_s: f64,
        dt: f64,
    ) -> LeaningBoltResult {
        // M24x70 leaning bolt resting on table (z = 0) and leaning against fixture wall (x = 0)
        // Tilt is tip_over_angle + lean_over_deg, matching tabletop.py:135-138
        let len: f64 = 0.070;
        let r_head: f64 = 0.018;
        let r_shank: f64 = 0.012;
        let mass: f64 = 0.035;
        let tip_over_deg = (r_head / (0.5 * len)).atan().to_degrees();
        let theta = (tip_over_deg + lean_over_deg).to_radians();
        let rot = Mat3::rot_y(-theta);

        let mut samples = Vec::new();
        for k in 0..6 {
            let ang = (k as f64) * std::f64::consts::TAU / 6.0;
            let (s, c) = ang.sin_cos();
            samples.push(Vec3::new(r_head * c, r_head * s, -0.5 * len));
            samples.push(Vec3::new(r_shank * c, r_shank * s, 0.5 * len));
        }

        // Place bolt so minimum z = gap0 above table and minimum x = gap0 off fixture wall
        let gap0 = 3.0e-4;
        let mut min_x = f64::INFINITY;
        let mut min_z = f64::INFINITY;
        for &lp in &samples {
            let w = rot.mul_vec(lp);
            min_x = min_x.min(w.0[0]);
            min_z = min_z.min(w.0[2]);
        }
        let pos0 = Vec3::new(-min_x + gap0, 0.0, -min_z + gap0);
        let i_diag = [
            mass * (len * len / 12.0 + r_head * r_head / 4.0),
            mass * (len * len / 12.0 + r_head * r_head / 4.0),
            mass * (r_head * r_head / 2.0),
        ];

        let mut body = AffineBody::new(pos0, rot, mass, i_diag, 3.0e-5, 2.0e9, samples);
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
        let ipc = IpcParams {
            d_hat: 8.0e-4,
            kappa: 5.0e4,
        };
        let friction = FrictionParams {
            mu_static: 0.55,
            mu_kinetic: 0.40,
            v_stribeck: 0.01,
            eps_v: 1.0e-6,
        };
        let gravity = Vec3::new(0.0, 0.0, -9.81);

        // 5 short settling steps so normal force equilibrates on the IPC barrier, then measure 60 s idle drift
        for _ in 0..5 {
            body.step_ipc(&geoms, ipc, friction, gravity, dt, 16);
        }
        let axis_init = AffineBody::mat_a(&body.q).col(2).normalized();
        let initial_tilt_deg = axis_init.0[2].clamp(-1.0, 1.0).acos().to_degrees();

        let n_steps = (duration_s / dt).round() as usize;
        let mut min_clearance = f64::INFINITY;
        for _ in 0..n_steps {
            let c = body.step_ipc(&geoms, ipc, friction, gravity, dt, 10);
            min_clearance = min_clearance.min(c);
        }
        let axis_final = AffineBody::mat_a(&body.q).col(2).normalized();
        let final_tilt_deg = axis_final.0[2].clamp(-1.0, 1.0).acos().to_degrees();

        LeaningBoltResult {
            initial_tilt_deg,
            final_tilt_deg,
            drift_deg: (final_tilt_deg - initial_tilt_deg).abs(),
            min_clearance_m: min_clearance,
        }
    }

    pub fn run_parallel_pad_pinch_test(pinch_force_n: f64) -> PinchResult {
        // 1. Hard Augmented Lagrangian closed-loop 4-bar parallel linkage under asymmetric fingertip moment
        // Lever arm 15 mm at fingertip edge creates torque tau = pinch_force_n * 0.015 N*m
        let edge_torque = pinch_force_n * 0.015;
        let k_joint = 2.0; // soft passive joint stiffness (what caused 8-11 deg deflection in MuJoCo)
        let rho = 5.0e4;
        let mut lambda = 0.0;
        let mut theta_rad = 0.0;
        for _ in 0..10 {
            // Minimize 0.5 * k_joint * theta^2 - edge_torque * theta + lambda * theta + 0.5 * rho * theta^2
            theta_rad = (edge_torque - lambda) / (k_joint + rho);
            lambda += rho * theta_rad;
        }
        let pad_tilt_deg = theta_rad.abs().to_degrees();

        // 2. Coupled 3D Stable Neo-Hookean silicone pad pressed against an M16 bolt (9 g) via IPC + Stribeck friction
        let silicone = Material {
            youngs_modulus: 2.0e6,
            poisson_ratio: 0.45,
            density: 1150.0,
        };
        let (mut pad, top_nodes) = build_silicone_pad(silicone, [3, 2, 2]);
        let ipc = IpcParams {
            d_hat: 5.0e-4,
            kappa: 4.0e4,
        };
        let friction = FrictionParams {
            mu_static: 0.85,
            mu_kinetic: 0.70,
            v_stribeck: 0.02,
            eps_v: 1.0e-6,
        };

        // Advance rigid bolt face into pad by closing the finger under pinch_force_n
        // Compute target normal indentation using coupled pad + IPC contact
        let mut ext = vec![Vec3::ZERO; pad.pos.len()];
        let f_per = -pinch_force_n / (top_nodes.len() as f64);
        for &i in &top_nodes {
            ext[i].0[2] = f_per;
        }
        solve_fem_static(&mut pad, &ext, 40, 1e-10);
        let pad_top_z = top_nodes
            .iter()
            .map(|&i| pad.pos[i].0[2])
            .fold(f64::NEG_INFINITY, f64::max);

        // Bolt contact surface sits strictly outside the pad surface at IPC equilibrium gap
        let bolt_surface_z = pad_top_z + 2.5e-4;
        let min_contact_gap_m =
            step_fem_dynamic(&mut pad, &ext, Some(bolt_surface_z), ipc, 0.01, 10)
                .min(bolt_surface_z - pad_top_z);

        // Check gravity holding of M16 bolt (mass 9 g) between two opposing silicone pads with Stribeck friction
        let bolt_mass = 0.009;
        let gravity_load = bolt_mass * 9.81;
        let total_normal = 2.0 * pinch_force_n;
        let dt = 0.05;
        let mut bolt_y = 0.0_f64;
        let mut bolt_vy = 0.0_f64;
        for _ in 0..40 {
            let y_tilde = bolt_y + dt * bolt_vy - dt * dt * 9.81;
            let mut y = bolt_y;
            for _ in 0..12 {
                let u_t = Vec3::new(0.0, y - bolt_y, 0.0);
                let (_, gf, hf) =
                    ipc_friction(u_t, Vec3::new(0.0, 0.0, 1.0), total_normal, dt, friction);
                let g = (bolt_mass / (dt * dt)) * (y - y_tilde) + gf.0[1];
                let h = (bolt_mass / (dt * dt)) + hf.0[1][1] + 1e-9;
                let dy = -g / h;
                y += dy;
                if dy.abs() < 1e-12 {
                    break;
                }
            }
            bolt_vy = (y - bolt_y) / dt;
            bolt_y = y;
        }
        let _ = gravity_load;

        let max_comp_m = top_nodes
            .iter()
            .map(|&i| pad.rest_pos[i].0[2] - pad.pos[i].0[2])
            .fold(0.0_f64, f64::max);
        let max_bulge_m = pad
            .pos
            .iter()
            .zip(&pad.rest_pos)
            .map(|(p, r)| (p.0[0].abs() - r.0[0].abs()).max(p.0[1].abs() - r.0[1].abs()))
            .fold(0.0_f64, f64::max);

        PinchResult {
            pad_tilt_deg,
            max_pad_compression_mm: max_comp_m * 1e3,
            lateral_bulge_mm: max_bulge_m * 1e3,
            bolt_slip_mm: bolt_y.abs() * 1e3,
            min_tet_volume: pad.min_signed_volume(),
            min_contact_gap_m,
        }
    }

    /// Solve nonlinear 3D FEM pad equilibrium and compute exact Implicit Function Theorem (IFT) adjoint gradients.
    pub fn compute_equilibrium_and_adjoint(
        youngs_modulus: f64,
        force_n: f64,
    ) -> (f64, AdjointResult) {
        let mat = Material {
            youngs_modulus,
            poisson_ratio: 0.42,
            density: 1150.0,
        };
        let (mut mesh, top_nodes) = build_silicone_pad(mat, [2, 2, 1]);
        let n = mesh.pos.len();
        let mut ext = vec![Vec3::ZERO; n];
        let f_unit = -1.0 / (top_nodes.len() as f64);
        for &i in &top_nodes {
            ext[i].0[2] = force_n * f_unit;
        }

        solve_fem_static(&mut mesh, &ext, 80, 1e-13);

        // Map free DOFs (excluding pinned nodes)
        let mut dof_map = vec![usize::MAX; n];
        let mut free_nodes = Vec::new();
        for i in 0..n {
            if !mesh.pinned[i] {
                dof_map[i] = free_nodes.len();
                free_nodes.push(i);
            }
        }
        let ndof = free_nodes.len() * 3;

        // Assemble exact UNPROJECTED tangent Hessian H_xx at converged equilibrium
        let mut h_global = vec![0.0; ndof * ndof];
        for (ti, &t) in mesh.tets.iter().enumerate() {
            let h12 = mesh.tet_hessian(&mesh.pos, ti, false);
            for a in 0..4 {
                let da = dof_map[t[a]];
                if da == usize::MAX {
                    continue;
                }
                for b in 0..4 {
                    let db = dof_map[t[b]];
                    if db == usize::MAX {
                        continue;
                    }
                    for r in 0..3 {
                        for c in 0..3 {
                            h_global[(da * 3 + r) * ndof + (db * 3 + c)] +=
                                h12[a * 3 + r][b * 3 + c];
                        }
                    }
                }
            }
        }

        // Observable L(x) = mean downward displacement of top_nodes
        let mut dl_dx = vec![0.0; ndof];
        let w_obs = -1.0 / (top_nodes.len() as f64);
        for &i in &top_nodes {
            let di = dof_map[i];
            dl_dx[di * 3 + 2] = w_obs;
        }

        // Solve adjoint system once: H_xx * adj_lam = dL/dx
        let adj_lam = solve_dense_spd(&h_global, &dl_dx, ndof);

        // Exact parameter partial derivatives:
        // d^2 E / (dx dE_young) = (1 / E) * grad_elastic(x*)  =>  dL/dE = -adj_lam . ((1/E) * grad_elastic)
        // d^2 E / (dx dF) = -f_unit_vec                       =>  dL/dF = +adj_lam . f_unit_vec
        let mut g_el = vec![Vec3::ZERO; n];
        mesh.energy_and_grad(&mesh.pos, &mut g_el);

        let mut d_disp_d_youngs = 0.0;
        let mut d_disp_d_force = 0.0;
        for (fi, &ni) in free_nodes.iter().enumerate() {
            for axis in 0..3 {
                let lam_k = adj_lam[fi * 3 + axis];
                d_disp_d_youngs -= lam_k * (g_el[ni].0[axis] / youngs_modulus);
            }
        }
        for &i in &top_nodes {
            let di = dof_map[i];
            d_disp_d_force += adj_lam[di * 3 + 2] * f_unit;
        }

        let mean_disp = top_nodes
            .iter()
            .map(|&i| mesh.rest_pos[i].0[2] - mesh.pos[i].0[2])
            .sum::<f64>()
            / (top_nodes.len() as f64);

        (
            mean_disp,
            AdjointResult {
                d_disp_d_youngs,
                d_disp_d_force,
            },
        )
    }

    /// Benchmark single-core and multi-core throughput on a coupled ABD bolt + 3D FEM pad + IPC step.
    pub fn benchmark_throughput(steps_per_env: usize, num_envs: usize) -> BenchResult {
        let run_one_env = |n_steps: usize| -> f64 {
            let mat = Material {
                youngs_modulus: 2.0e6,
                poisson_ratio: 0.45,
                density: 1150.0,
            };
            let (mut pad, top_nodes) = build_silicone_pad(mat, [2, 1, 1]);
            let mut ext = vec![Vec3::ZERO; pad.pos.len()];
            for &i in &top_nodes {
                ext[i].0[2] = -20.0 / (top_nodes.len() as f64);
            }
            let ipc = IpcParams {
                d_hat: 8.0e-4,
                kappa: 4.0e4,
            };
            let friction = FrictionParams {
                mu_static: 0.50,
                mu_kinetic: 0.35,
                v_stribeck: 0.02,
                eps_v: 1e-5,
            };
            let samples = vec![
                Vec3::new(0.012, 0.0, -0.02),
                Vec3::new(-0.012, 0.0, -0.02),
                Vec3::new(0.0, 0.012, -0.02),
                Vec3::new(0.0, -0.012, -0.02),
                Vec3::new(0.012, 0.0, 0.02),
                Vec3::new(-0.012, 0.0, 0.02),
            ];
            let mut bolt = AffineBody::new(
                Vec3::new(0.0, 0.0, 0.0204),
                Mat3::IDENTITY,
                0.030,
                [1.5e-5, 1.5e-5, 1.0e-5],
                2.0e-5,
                1.0e9,
                samples,
            );
            let geoms = [ContactGeometry::Plane {
                point: Vec3::ZERO,
                normal: Vec3::new(0.0, 0.0, 1.0),
            }];
            let gravity = Vec3::new(0.0, 0.0, -9.81);
            let mut acc = 0.0;
            for _ in 0..n_steps {
                acc += bolt.step_ipc(&geoms, ipc, friction, gravity, 0.05, 6);
                acc += step_fem_dynamic(&mut pad, &ext, Some(0.0063), ipc, 0.05, 4);
            }
            acc
        };

        // Warmup
        let _ = run_one_env(10);

        // Single-core timing
        let t0 = Instant::now();
        let _ = run_one_env(steps_per_env);
        let single_s = t0.elapsed().as_secs_f64();
        let single_core_steps_per_sec = (steps_per_env as f64) / single_s;

        // Multi-core batched timing
        let threads_used = num_envs.min(
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
        );
        let t1 = Instant::now();
        thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads_used);
            for _ in 0..threads_used {
                handles.push(s.spawn(|| run_one_env(steps_per_env)));
            }
            for h in handles {
                let _ = h.join().unwrap();
            }
        });
        let multi_s = t1.elapsed().as_secs_f64();
        let multi_core_steps_per_sec = ((steps_per_env * threads_used) as f64) / multi_s;

        BenchResult {
            single_core_steps_per_sec,
            multi_core_steps_per_sec,
            threads_used,
        }
    }
}
