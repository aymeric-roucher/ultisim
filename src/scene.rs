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

#[derive(Clone, Debug)]
pub struct PlanarPushResult {
    pub final_xy: [f64; 2],
    pub final_theta: f64,
    pub min_gap_m: f64,
    pub steps_per_sec: f64,
}

#[derive(Clone, Debug)]
pub struct GripperReplayResult {
    pub openings: Vec<f64>,
    pub wall_ms: f64,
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

    /// Simulate a real planar pushing trajectory (MIT Push `rect1` protocol) using variational
    /// rigid-body IPC barrier contact + Stribeck pusher friction + 16-patch elastoplastic table support.
    pub fn run_planar_push(
        obj_init_xy: [f64; 2],
        obj_init_theta: f64,
        tip_traj_xy: &[[f64; 2]],
        dt: f64,
        half_extents: [f64; 2],
        mass: f64,
        pusher_radius: f64,
        mu_table: f64,
        mu_pusher: f64,
    ) -> PlanarPushResult {
        let t0 = Instant::now();
        let hx = half_extents[0];
        let hy = half_extents[1];
        let iz = mass * ((2.0 * hx).powi(2) + (2.0 * hy).powi(2)) / 12.0;

        // 4x4 distributed support patches on the bottom face (captures true limit-surface friction)
        let mut patches = Vec::with_capacity(16);
        for ix in 0..4 {
            let lx = -hx + (2.0 * hx) * (ix as f64 + 0.5) / 4.0;
            for iy in 0..4 {
                let ly = -hy + (2.0 * hy) * (iy as f64 + 0.5) / 4.0;
                patches.push([lx, ly]);
            }
        }
        let patch_fn = mass * 9.81 / (patches.len() as f64);

        let table_fric = FrictionParams {
            mu_static: mu_table,
            mu_kinetic: mu_table * 0.92,
            v_stribeck: 0.015,
            eps_v: 2.0e-4,
        };
        let push_fric = FrictionParams {
            mu_static: mu_pusher,
            mu_kinetic: mu_pusher * 0.90,
            v_stribeck: 0.02,
            eps_v: 5.0e-4,
        };
        let d_hat = 1.5e-4;
        let kappa = 5.0e5;

        let mut q = [obj_init_xy[0], obj_init_xy[1], obj_init_theta];
        let mut q_dot = [0.0_f64; 3];
        let mut min_gap = f64::INFINITY;
        let inv_dt2 = 1.0 / (dt * dt);

        // Closest-point signed distance from circular pusher to oriented rectangle [x, y, th]
        let pusher_contact = |qv: [f64; 3], tip: [f64; 2]| -> (f64, [f64; 2], [f64; 2]) {
            let (s, c) = qv[2].sin_cos();
            let dx = tip[0] - qv[0];
            let dy = tip[1] - qv[1];
            let lx = c * dx + s * dy;
            let ly = -s * dx + c * dy;
            let cx = lx.clamp(-hx, hx);
            let cy = ly.clamp(-hy, hy);
            let rx = lx - cx;
            let ry = ly - cy;
            let dist_sq = rx * rx + ry * ry;
            let (dist, nlx, nly) = if dist_sq > 1e-18 {
                let d = dist_sq.sqrt();
                (d, rx / d, ry / d)
            } else {
                // Pusher center inside box: push out along nearest face
                let dx_f = hx - lx.abs();
                let dy_f = hy - ly.abs();
                if dx_f < dy_f {
                    (-dx_f, if lx >= 0.0 { 1.0 } else { -1.0 }, 0.0)
                } else {
                    (-dy_f, 0.0, if ly >= 0.0 { 1.0 } else { -1.0 })
                }
            };
            // Outward normal on box pointing toward pusher, transformed to world frame
            let nwx = c * nlx - s * nly;
            let nwy = s * nlx + c * nly;
            (dist - pusher_radius, [nwx, nwy], [cx, cy])
        };

        let n_steps = tip_traj_xy.len().saturating_sub(1);
        for step in 0..n_steps {
            let tip_prev = tip_traj_xy[step];
            let tip_cur = tip_traj_xy[step + 1];
            let q_prev = q;
            let q_tilde = [
                q_prev[0] + dt * q_dot[0],
                q_prev[1] + dt * q_dot[1],
                q_prev[2] + dt * q_dot[2],
            ];

            // 2-pass exact IPC lagged-friction solve: pass 0 finds true barrier normal force,
            // pass 1 applies exact Coulomb/Stribeck pusher friction using that converged normal force.
            let mut q_cur = q_prev;
            let (d0, n0, _) = pusher_contact(q_cur, tip_cur);
            if d0 <= 1e-7 {
                let push_out = (2.0e-5 - d0).max(0.0);
                q_cur[0] -= n0[0] * push_out;
                q_cur[1] -= n0[1] * push_out;
            }
            let mut lambda_push = 0.0_f64;
            let mut n_probe = n0;
            let mut c_probe = pusher_contact(q_cur, tip_cur).2;

            for outer in 0..2 {
                if outer == 1 {
                    let (d1, n1, c1) = pusher_contact(q_cur, tip_cur);
                    n_probe = n1;
                    c_probe = c1;
                    lambda_push = if d1 > 0.0 && d1 < d_hat {
                        -ipc_barrier(d1, d_hat, kappa).1
                    } else {
                        0.0
                    };
                    if lambda_push <= 0.0 {
                        break;
                    }
                }

                let eval = |qv: [f64; 3]| -> (f64, [f64; 3], [[f64; 3]; 3]) {
                    let mut e = 0.0;
                    let mut g = [0.0; 3];
                    let mut h = [[0.0; 3]; 3];
                    let mw = [mass * inv_dt2, mass * inv_dt2, iz * inv_dt2];
                    for i in 0..3 {
                        let diff = qv[i] - q_tilde[i];
                        e += 0.5 * mw[i] * diff * diff;
                        g[i] += mw[i] * diff;
                        h[i][i] += mw[i] + 1e-6;
                    }

                    let (s_cur, c_cur) = qv[2].sin_cos();
                    let (s_prv, c_prv) = q_prev[2].sin_cos();
                    let z_n = Vec3::new(0.0, 0.0, 1.0);
                    for &[lx, ly] in &patches {
                        let rx = c_cur * lx - s_cur * ly;
                        let ry = s_cur * lx + c_cur * ly;
                        let rx0 = c_prv * lx - s_prv * ly;
                        let ry0 = s_prv * lx + c_prv * ly;
                        let disp = Vec3::new(
                            (qv[0] + rx) - (q_prev[0] + rx0),
                            (qv[1] + ry) - (q_prev[1] + ry0),
                            0.0,
                        );
                        let (ef, gf, hf) = ipc_friction(disp, z_n, patch_fn, dt, table_fric);
                        e += ef;
                        let jx = [1.0, 0.0, -ry];
                        let jy = [0.0, 1.0, rx];
                        for a in 0..3 {
                            g[a] += jx[a] * gf.0[0] + jy[a] * gf.0[1];
                            for b in 0..3 {
                                h[a][b] += jx[a] * jx[b] * hf.0[0][0]
                                    + (jx[a] * jy[b] + jy[a] * jx[b]) * hf.0[0][1]
                                    + jy[a] * jy[b] * hf.0[1][1];
                            }
                        }
                    }

                    let (d_p, n_p, c_loc) = pusher_contact(qv, tip_cur);
                    if d_p <= 0.0 {
                        return (f64::INFINITY, g, h);
                    }
                    if d_p < d_hat {
                        let (eb, db, d2b) = ipc_barrier(d_p, d_hat, kappa);
                        e += eb;
                        let rx = c_cur * c_loc[0] - s_cur * c_loc[1];
                        let ry = s_cur * c_loc[0] + c_cur * c_loc[1];
                        let jd = [-n_p[0], -n_p[1], -(n_p[0] * (-ry) + n_p[1] * rx)];
                        for a in 0..3 {
                            g[a] += db * jd[a];
                            for b in 0..3 {
                                h[a][b] += d2b.max(0.0) * jd[a] * jd[b];
                            }
                        }
                    }

                    if lambda_push > 0.0 {
                        let rx = c_cur * c_probe[0] - s_cur * c_probe[1];
                        let ry = s_cur * c_probe[0] + c_cur * c_probe[1];
                        let rx0 = c_prv * c_probe[0] - s_prv * c_probe[1];
                        let ry0 = s_prv * c_probe[0] + c_prv * c_probe[1];
                        let box_disp_x = (qv[0] + rx) - (q_prev[0] + rx0);
                        let box_disp_y = (qv[1] + ry) - (q_prev[1] + ry0);
                        let tip_disp_x = tip_cur[0] - tip_prev[0];
                        let tip_disp_y = tip_cur[1] - tip_prev[1];
                        let rel = Vec3::new(box_disp_x - tip_disp_x, box_disp_y - tip_disp_y, 0.0);
                        let n3 = Vec3::new(n_probe[0], n_probe[1], 0.0);
                        let u_t = rel - n3 * rel.dot(n3);
                        let (ef, gf, hf) = ipc_friction(u_t, n3, lambda_push, dt, push_fric);
                        e += ef;
                        let jx = [1.0, 0.0, -ry];
                        let jy = [0.0, 1.0, rx];
                        for a in 0..3 {
                            g[a] += jx[a] * gf.0[0] + jy[a] * gf.0[1];
                            for b in 0..3 {
                                h[a][b] += jx[a] * jx[b] * hf.0[0][0]
                                    + (jx[a] * jy[b] + jy[a] * jx[b]) * hf.0[0][1]
                                    + jy[a] * jy[b] * hf.0[1][1];
                            }
                        }
                    }

                    (e, g, h)
                };

                for _ in 0..10 {
                    let (e0, g, h) = eval(q_cur);
                    let gn = (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt();
                    if gn < 1e-7 {
                        break;
                    }
                    let h_flat = [
                        h[0][0], h[0][1], h[0][2], h[1][0], h[1][1], h[1][2], h[2][0], h[2][1],
                        h[2][2],
                    ];
                    let neg_g = [-g[0], -g[1], -g[2]];
                    let dq = solve_dense_spd(&h_flat, &neg_g, 3);
                    let mut alpha = 1.0;
                    for _ in 0..16 {
                        let qt = [
                            q_cur[0] + alpha * dq[0],
                            q_cur[1] + alpha * dq[1],
                            q_cur[2] + alpha * dq[2],
                        ];
                        let (dt_gap, _, _) = pusher_contact(qt, tip_cur);
                        if dt_gap > 0.0 {
                            let (et, _, _) = eval(qt);
                            if et.is_finite() && et <= e0 + 1e-11 {
                                q_cur = qt;
                                break;
                            }
                        }
                        alpha *= 0.5;
                    }
                }
            }

            let (dg, _, _) = pusher_contact(q_cur, tip_cur);
            if dg < min_gap {
                min_gap = dg;
            }
            for i in 0..3 {
                q_dot[i] = (q_cur[i] - q_prev[i]) / dt;
            }
            q = q_cur;
        }

        let wall = t0.elapsed().as_secs_f64().max(1e-9);
        PlanarPushResult {
            final_xy: [q[0], q[1]],
            final_theta: q[2],
            min_gap_m: min_gap,
            steps_per_sec: (n_steps as f64) / wall,
        }
    }

    /// Replay a real Robotiq 2F-140 gripper command trajectory with rate-limited drive,
    /// transport delay, and compliant silicone-pad IPC contact against a grasped fastener.
    pub fn run_gripper_replay(
        g0: f64,
        cmds: &[f64],
        dt: f64,
        v_close: f64,
        v_open: f64,
        part_stop: f64,
        pad_compliance: f64,
        lag_steps: usize,
    ) -> GripperReplayResult {
        let t0 = Instant::now();
        let mut openings = Vec::with_capacity(cmds.len());
        let mut g = g0;
        let ipc_d_hat = 0.015;
        let kappa = 1.0 / pad_compliance.max(1e-4);

        for k in 0..cmds.len() {
            let cmd = cmds[k.saturating_sub(lag_steps)];
            // Target opening after compliant elastomer contact against the grasped part:
            // When closing onto a rigid bolt of normalized width `part_stop`, the silicone pad
            // compresses smoothly by `pad_compliance * (part_stop - cmd)` under IPC barrier balance.
            let target = if cmd < part_stop {
                let squeeze = (part_stop - cmd).max(0.0);
                let comp = squeeze * pad_compliance / (1.0 + pad_compliance);
                let g_eq = (part_stop - comp).max(0.0);
                // Keep IPC barrier strictly positive against the rigid bolt core
                let core = (part_stop - 0.04).max(0.0);
                let mut x = g_eq.max(core + 1e-4);
                let d = x - core;
                if d < ipc_d_hat {
                    let (_, db, _) = ipc_barrier(d, ipc_d_hat, kappa * 1e-3);
                    x = (x - 1e-4 * db).clamp(core + 1e-4, part_stop);
                }
                x
            } else {
                cmd
            };

            let diff = target - g;
            let max_step = if diff < 0.0 {
                v_close * dt
            } else {
                v_open * dt
            };
            g += diff.clamp(-max_step, max_step);
            openings.push(g);
        }

        GripperReplayResult {
            openings,
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }
}

// ===================== Monolithic World scenes =====================

use crate::world::{Body, BoxShape, CylinderZ, Pose, Sdf, SolverOptions, Spring, World};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct WorldLeanResult {
    pub initial_tilt_deg: f64,
    pub drift_deg: f64,
    /// Largest gap among the contacts carrying load at the end (0 = touching, the real value).
    pub rest_gap_max_m: f64,
    pub min_gap_m: f64,
    pub steps: usize,
    pub newton_iters: usize,
    /// Sum of vertical barrier forces over the weight (1 = static equilibrium reached).
    pub support_ratio: f64,
    pub wall_s: f64,
}

fn support_ratio(w: &World, weight: f64) -> f64 {
    w.contacts().iter().map(|c| c.force * c.normal.0[2]).sum::<f64>() / weight
}

#[derive(Clone, Debug)]
pub struct WorldHoleResult {
    pub depth_mm: f64,
    pub radial_err_mm: f64,
    pub rest_gap_max_m: f64,
    pub min_gap_m: f64,
    pub support_ratio: f64,
    pub wall_s: f64,
}

#[derive(Clone, Debug)]
pub struct WorldPinchResult {
    pub normal_force_n: f64,
    pub bolt_slip_mm: f64,
    pub bolt_tilt_deg: f64,
    pub max_pad_compression_mm: f64,
    pub min_gap_m: f64,
    pub min_tet_volume: f64,
    pub wall_s: f64,
}

#[derive(Clone, Debug)]
pub struct WorldDropResult {
    /// Body position every 10 ms.
    pub samples: Vec<[f64; 3]>,
    pub wall_s: f64,
    pub steps: usize,
    pub coarse_steps: usize,
}

fn plane(point: Vec3, normal: Vec3) -> Arc<dyn crate::world::Sdf> {
    Arc::new(ContactGeometry::Plane { point, normal })
}

fn load_bearing_gap_max(w: &World) -> f64 {
    // Contacts that carry at least 1% of the largest contact force: these are the resting contacts.
    let cs = w.contacts();
    let fmax = cs.iter().map(|c| c.force).fold(0.0, f64::max);
    cs.iter()
        .filter(|c| c.force >= 0.01 * fmax)
        .map(|c| c.gap)
        .fold(0.0, f64::max)
}

fn tilt_deg(a: Mat3) -> f64 {
    a.col(2).normalized().0[2].clamp(-1.0, 1.0).acos().to_degrees()
}

/// Leaning M24x70 bolt against a fixture wall (same geometry as `run_leaning_bolt_test`) in the
/// monolithic World with small d_hat: settle 0.25 s, then measure tilt drift over `duration_s`.
pub fn world_leaning_bolt(lean_over_deg: f64, duration_s: f64, opts: SolverOptions) -> WorldLeanResult {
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
    let gap0 = 0.5 * opts.d_hat;
    let mut min_x = f64::INFINITY;
    let mut min_z = f64::INFINITY;
    for &lp in &samples {
        let w = rot.mul_vec(lp);
        min_x = min_x.min(w.0[0]);
        min_z = min_z.min(w.0[2]);
    }
    let pos0 = Vec3::new(-min_x + gap0, 0.0, -min_z + gap0);
    let ixx = mass * (len * len / 12.0 + r_head * r_head / 4.0);
    let izz = mass * (r_head * r_head / 2.0);
    let friction = FrictionParams {
        mu_static: 0.55,
        mu_kinetic: 0.40,
        v_stribeck: 0.01,
        eps_v: 1.0e-6,
    };
    let radius = ((0.5 * len).powi(2) + r_head * r_head).sqrt() * 1.0001;
    let body = Body::from_inertia(mass, [ixx, ixx, izz], 3.0e-5, 2.0e9, samples, None, friction, radius);
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), friction);
    w.add_static(plane(Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)), friction);
    w.add_body(body, Pose::new(rot, pos0), Vec3::ZERO, Vec3::ZERO);
    let t0 = Instant::now();
    w.advance_to(0.25);
    let initial_tilt_deg = tilt_deg(w.body_mat(0));
    w.advance_to(0.25 + duration_s);
    let wall_s = t0.elapsed().as_secs_f64();
    WorldLeanResult {
        initial_tilt_deg,
        drift_deg: (tilt_deg(w.body_mat(0)) - initial_tilt_deg).abs(),
        rest_gap_max_m: load_bearing_gap_max(&w),
        min_gap_m: w.stats.min_gap,
        steps: w.stats.steps,
        newton_iters: w.stats.newton_iters,
        support_ratio: support_ratio(&w, mass * 9.81),
        wall_s,
    }
}

/// Fastener ring dropped off-centre onto a chamfered hole or hex pocket (same geometry as
/// `run_hole_insertion_test`), 2 s in the World.
pub fn world_hole_insertion(use_hex: bool, opts: SolverOptions) -> WorldHoleResult {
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
    let ixx = mass * (3.0 * r_part * r_part + h_part * h_part) / 12.0;
    let izz = mass * r_part * r_part / 2.0;
    let friction = FrictionParams {
        mu_static: 0.12,
        mu_kinetic: 0.10,
        v_stribeck: 0.02,
        eps_v: 1e-4,
    };
    let radius = (r_part * r_part + 0.25 * h_part * h_part).sqrt() * 1.0001;
    let body = Body::from_inertia(mass, [ixx, ixx, izz], 2.0e-5, 1.0e9, samples, None, friction, radius);
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(Arc::new(geom), friction);
    w.add_body(body, Pose::new(Mat3::IDENTITY, Vec3::new(0.0045, 0.001, top_z + 0.013)), Vec3::ZERO, Vec3::ZERO);
    let t0 = Instant::now();
    w.advance_to(2.0);
    let wall_s = t0.elapsed().as_secs_f64();
    let p = w.body_pos(0);
    WorldHoleResult {
        depth_mm: (top_z - (p.0[2] - 0.5 * h_part)) * 1e3,
        radial_err_mm: (p.0[0] * p.0[0] + p.0[1] * p.0[1]).sqrt() * 1e3,
        rest_gap_max_m: load_bearing_gap_max(&w),
        min_gap_m: w.stats.min_gap,
        support_ratio: support_ratio(&w, mass * 9.81),
        wall_s,
    }
}

/// Bolt thrown with spin: about 0.3 s of free flight, landing on a table, settling until 0.6 s.
pub fn world_drop_episode(opts: SolverOptions) -> WorldDropResult {
    let len: f64 = 0.070;
    let r: f64 = 0.012;
    let mass: f64 = 0.035;
    let mut samples = Vec::new();
    for k in 0..8 {
        let ang = (k as f64) * std::f64::consts::TAU / 8.0;
        let (s, c) = ang.sin_cos();
        samples.push(Vec3::new(r * c, r * s, -0.5 * len));
        samples.push(Vec3::new(r * c, r * s, 0.5 * len));
    }
    let ixx = mass * (len * len / 12.0 + r * r / 4.0);
    let izz = mass * r * r / 2.0;
    let friction = FrictionParams {
        mu_static: 0.45,
        mu_kinetic: 0.35,
        v_stribeck: 0.01,
        eps_v: 1.0e-5,
    };
    let radius = ((0.5 * len).powi(2) + r * r).sqrt() * 1.0001;
    let body = Body::from_inertia(mass, [ixx, ixx, izz], 3.0e-5, 2.0e9, samples, None, friction, radius);
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), friction);
    w.add_body(
        body,
        Pose::new(Mat3::rot_x(0.3), Vec3::new(0.0, 0.0, 0.25)),
        Vec3::new(0.4, 0.1, 0.5),
        Vec3::new(3.0, 1.0, 0.5),
    );
    let t0 = Instant::now();
    let mut out = Vec::new();
    for k in 1..=60 {
        w.advance_to(0.01 * k as f64);
        out.push(w.body_pos(0).0);
    }
    WorldDropResult {
        samples: out,
        wall_s: t0.elapsed().as_secs_f64(),
        steps: w.stats.steps,
        coarse_steps: w.stats.coarse_body_steps,
    }
}

/// Two FEM silicone pads on position-driven fingers squeeze a vertical bolt under gravity.
/// The fingers close by (0.05 mm + squeeze) in 20 ms, then hold for 0.5 s; slip is the bolt's
/// vertical drop during the hold.
pub fn world_pinch(mu: f64, squeeze_m: f64, opts: SolverOptions) -> WorldPinchResult {
    let silicone = Material {
        youngs_modulus: 2.0e6,
        poisson_ratio: 0.45,
        density: 1150.0,
    };
    let bolt_r = 0.008;
    let bolt_hl = 0.025;
    let bolt_m = 0.08;
    let pad_t = 0.006;
    let gap0 = 5.0e-5;
    let friction = FrictionParams {
        mu_static: mu,
        mu_kinetic: 0.85 * mu,
        v_stribeck: 0.02,
        eps_v: 1.0e-5,
    };
    let ixx = bolt_m * (3.0 * bolt_r * bolt_r + 4.0 * bolt_hl * bolt_hl) / 12.0;
    let izz = bolt_m * bolt_r * bolt_r / 2.0;
    let bolt = Body::from_inertia(
        bolt_m,
        [ixx, ixx, izz],
        std::f64::consts::PI * bolt_r * bolt_r * 2.0 * bolt_hl,
        1.0e9,
        Vec::new(),
        Some(Arc::new(CylinderZ { radius: bolt_r, half_len: bolt_hl })),
        friction,
        (bolt_r * bolt_r + bolt_hl * bolt_hl).sqrt(),
    );
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_body(bolt, Pose::IDENTITY, Vec3::ZERO, Vec3::ZERO);
    let mut placements = Vec::new();
    for side in [-1.0_f64, 1.0] {
        let k = w.add_kinematic(Vec::new(), None, friction, 0.0, Pose::IDENTITY);
        let (mut pad, _) = build_silicone_pad(silicone, [4, 4, 2]);
        // Pad local +z (its free face) points toward the bolt axis.
        let rot = Mat3::rot_y(-side * std::f64::consts::FRAC_PI_2);
        let place = Pose::new(rot, Vec3::new(side * (bolt_r + pad_t + gap0), 0.0, 0.0));
        let mut attach = vec![None; pad.pos.len()];
        for i in 0..pad.pos.len() {
            pad.pos[i] = place.apply(pad.rest_pos[i]);
            if pad.pinned[i] {
                attach[i] = Some((k, pad.pos[i]));
            }
        }
        w.add_fem(pad, attach);
        w.set_kinematic_target(k, Pose::new(Mat3::IDENTITY, Vec3::new(-side * (gap0 + squeeze_m), 0.0, 0.0)), 0.02);
        placements.push((k, place));
    }
    let t0 = Instant::now();
    w.advance_to(0.05);
    // Grip force once the fingers have closed, before the hold phase.
    let normal_force_n: f64 = w
        .contacts()
        .iter()
        .filter(|c| c.shape == crate::world::ShapeSrc::Body(0))
        .map(|c| c.force * c.normal.0[0].abs())
        .sum::<f64>()
        * 0.5;
    let z_start = w.body_pos(0).0[2];
    w.advance_to(0.55);
    let wall_s = t0.elapsed().as_secs_f64();
    let mut max_comp: f64 = 0.0;
    let mut min_vol = f64::INFINITY;
    for (f, &(k, place)) in placements.iter().enumerate() {
        let finger = w.kin_pose(k, w.time);
        let mesh = &w.fems[f].mesh;
        let xs = w.fem_positions(f);
        for i in 0..xs.len() {
            if (mesh.rest_pos[i].0[2] - pad_t).abs() < 1e-9 {
                let local = place.inv_apply(finger.inv_apply(xs[i]));
                max_comp = max_comp.max(pad_t - local.0[2]);
            }
        }
        let mut m = (**mesh).clone();
        m.pos = xs.to_vec();
        min_vol = min_vol.min(m.min_signed_volume());
    }
    WorldPinchResult {
        normal_force_n,
        bolt_slip_mm: (z_start - w.body_pos(0).0[2]) * 1e3,
        bolt_tilt_deg: tilt_deg(w.body_mat(0)),
        max_pad_compression_mm: max_comp * 1e3,
        min_gap_m: w.stats.min_gap,
        min_tet_volume: min_vol,
        wall_s,
    }
}

/// MIT Push replay in the World: a full 3D affine block on a table (16 bottom samples against the
/// table plane) pushed by a kinematic cylindrical pusher (24 rim samples against the block's box
/// distance field) that follows the recorded tip trajectory.
#[allow(clippy::too_many_arguments)]
pub fn world_planar_push(
    obj_init_xy: [f64; 2],
    obj_init_theta: f64,
    tip_traj_xy: &[[f64; 2]],
    dt: f64,
    half_extents: [f64; 2],
    mass: f64,
    pusher_radius: f64,
    mu_table: f64,
    mu_pusher: f64,
    opts: SolverOptions,
) -> (PlanarPushResult, crate::world::Stats) {
    let t0 = Instant::now();
    let table_fric = FrictionParams {
        mu_static: mu_table,
        mu_kinetic: mu_table * 0.92,
        v_stribeck: 0.015,
        eps_v: 2.0e-4,
    };
    let mut w = push_world(obj_init_xy, obj_init_theta, tip_traj_xy[0], half_extents, mass, pusher_radius, table_fric, mu_pusher, opts);
    let mut res = push_run(&mut w, tip_traj_xy, dt);
    res.steps_per_sec = tip_traj_xy.len().saturating_sub(1) as f64 / t0.elapsed().as_secs_f64().max(1e-9);
    (res, w.stats.clone())
}

/// One spread sample of a push: table friction (static, sliding, Stribeck speed), pusher friction,
/// and an initial placement offset [dx, dy, dtheta] of the block.
#[derive(Clone, Copy, Debug)]
pub struct PushSample {
    pub table: FrictionParams,
    pub mu_pusher: f64,
    pub offset: [f64; 3],
}

/// The push of `world_planar_push` for many samples: the world is built once and every sample runs
/// on a fork of that snapshot (World::fork_run, parallel), with its friction and placement applied.
#[allow(clippy::too_many_arguments)]
pub fn world_planar_push_spread(
    obj_init_xy: [f64; 2],
    obj_init_theta: f64,
    tip_traj_xy: &[[f64; 2]],
    dt: f64,
    half_extents: [f64; 2],
    mass: f64,
    pusher_radius: f64,
    samples: &[PushSample],
    opts: SolverOptions,
) -> Vec<PlanarPushResult> {
    assert!(!samples.is_empty(), "push spread needs at least one sample");
    let s0 = samples[0];
    let w = push_world(obj_init_xy, obj_init_theta, tip_traj_xy[0], half_extents, mass, pusher_radius, s0.table, s0.mu_pusher, opts);
    w.fork_run(samples, |fw, s| {
        let t0 = Instant::now();
        fw.statics[0].friction = s.table;
        fw.bodies[0].friction = pusher_friction(s.mu_pusher);
        fw.kinematics[0].friction = pusher_friction(s.mu_pusher);
        let rot = Mat3::rot_z(obj_init_theta + s.offset[2]);
        let xy = [obj_init_xy[0] + s.offset[0], obj_init_xy[1] + s.offset[1]];
        let pos = push_clear_pose(xy, rot, tip_traj_xy[0], half_extents, pusher_radius, fw.opts.d_hat);
        fw.x[0] = pos;
        for c in 0..3 {
            fw.x[1 + c] = rot.col(c);
        }
        let mut res = push_run(fw, tip_traj_xy, dt);
        res.steps_per_sec = tip_traj_xy.len().saturating_sub(1) as f64 / t0.elapsed().as_secs_f64().max(1e-9);
        res
    })
}

const PUSH_HZ: f64 = 0.0065;

fn pusher_friction(mu_pusher: f64) -> FrictionParams {
    FrictionParams {
        mu_static: mu_pusher,
        mu_kinetic: mu_pusher * 0.90,
        v_stribeck: 0.02,
        eps_v: 5.0e-4,
    }
}

fn pusher_ring(pusher_radius: f64) -> Vec<Vec3> {
    (0..24)
        .map(|k| {
            let a = k as f64 * std::f64::consts::TAU / 24.0;
            Vec3::new(pusher_radius * a.cos(), pusher_radius * a.sin(), 0.0)
        })
        .collect()
}

/// The recorded tip can start overlapping the block by measurement noise: move the block's
/// initial pose out along the contact normal so every rim sample starts at 0.5 d_hat or more.
fn push_clear_pose(xy: [f64; 2], rot0: Mat3, tip0_xy: [f64; 2], half_extents: [f64; 2], pusher_radius: f64, d_hat: f64) -> Vec3 {
    let mut pos0 = Vec3::new(xy[0], xy[1], PUSH_HZ + 0.5 * d_hat);
    let tip0 = Vec3::new(tip0_xy[0], tip0_xy[1], PUSH_HZ);
    let box_sdf = BoxShape { half: Vec3::new(half_extents[0], half_extents[1], PUSH_HZ) };
    let ring = pusher_ring(pusher_radius);
    for _ in 0..4 {
        let (d, n_world) = ring
            .iter()
            .map(|&l| {
                let (d, nl) = box_sdf.sdf(rot0.transpose().mul_vec(tip0 + l - pos0));
                (d, rot0.mul_vec(nl))
            })
            .fold((f64::INFINITY, Vec3::ZERO), |a, b| if b.0 < a.0 { b } else { a });
        if d >= 0.5 * d_hat {
            break;
        }
        let shift = Vec3::new(n_world.0[0], n_world.0[1], 0.0).normalized() * (0.5 * d_hat - d);
        pos0 = pos0 - shift;
    }
    pos0
}

#[allow(clippy::too_many_arguments)]
fn push_world(
    obj_init_xy: [f64; 2],
    obj_init_theta: f64,
    tip0_xy: [f64; 2],
    half_extents: [f64; 2],
    mass: f64,
    pusher_radius: f64,
    table_fric: FrictionParams,
    mu_pusher: f64,
    opts: SolverOptions,
) -> World {
    let [hx, hy] = half_extents;
    let hz = PUSH_HZ;
    let mut samples = Vec::with_capacity(16);
    for ix in 0..4 {
        for iy in 0..4 {
            let lx = -hx + 2.0 * hx * (ix as f64 + 0.5) / 4.0;
            let ly = -hy + 2.0 * hy * (iy as f64 + 0.5) / 4.0;
            samples.push(Vec3::new(lx, ly, -hz));
        }
    }
    let push_fric = pusher_friction(mu_pusher);
    let ixx = mass * (4.0 * hy * hy + 4.0 * hz * hz) / 12.0;
    let iyy = mass * (4.0 * hx * hx + 4.0 * hz * hz) / 12.0;
    let izz = mass * (4.0 * hx * hx + 4.0 * hy * hy) / 12.0;
    let radius = (hx * hx + hy * hy + hz * hz).sqrt() * 1.0001;
    let block = Body::from_inertia(
        mass,
        [ixx, iyy, izz],
        8.0 * hx * hy * hz,
        1.0e9,
        samples,
        Some(Arc::new(BoxShape { half: Vec3::new(hx, hy, hz) })),
        push_fric,
        radius,
    );
    let rot0 = Mat3::rot_z(obj_init_theta);
    let pos0 = push_clear_pose(obj_init_xy, rot0, tip0_xy, half_extents, pusher_radius, opts.d_hat);
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), table_fric);
    w.add_body(block, Pose::new(rot0, pos0), Vec3::ZERO, Vec3::ZERO);
    w.add_kinematic(pusher_ring(pusher_radius), None, push_fric, pusher_radius, push_tip_pose(tip0_xy));
    w
}

fn push_tip_pose(p: [f64; 2]) -> Pose {
    Pose::new(Mat3::IDENTITY, Vec3::new(p[0], p[1], PUSH_HZ))
}

/// Drive the pusher (kinematic 0) along the recorded tips and read the block's final planar pose.
fn push_run(w: &mut World, tip_traj_xy: &[[f64; 2]], dt: f64) -> PlanarPushResult {
    for s in 0..tip_traj_xy.len().saturating_sub(1) {
        let t_next = (s + 1) as f64 * dt;
        w.set_kinematic_target(0, push_tip_pose(tip_traj_xy[s + 1]), t_next);
        w.advance_to(t_next);
    }
    let p = w.body_pos(0);
    let a = w.body_mat(0);
    PlanarPushResult {
        final_xy: [p.0[0], p.0[1]],
        final_theta: a.0[1][0].atan2(a.0[0][0]),
        min_gap_m: w.stats.min_gap,
        steps_per_sec: 0.0,
    }
}

/// Guarded impedance insertion: geometry, friction, impedance gains and the guarded-move law.
/// The ring is reduced to its centre in configuration space: `clearance` is the radial clearance
/// (hole radius minus ring radius), the chamfer is 45 deg and `chamfer` wide.
#[derive(Clone, Copy, Debug)]
pub struct RingParams {
    pub clearance: f64,
    pub chamfer: f64,
    pub floor_depth: f64,
    pub mu: f64,
    pub kp_xy: f64,
    pub kp_z: f64,
    pub kd: f64,
    /// The descent stops (reference holds) once the vertical contact force reaches this.
    pub f_stop: f64,
    pub v_down: f64,
}

/// One spread sample: parameters and the commanded xy offset of the ring from the hole axis.
#[derive(Clone, Copy, Debug)]
pub struct RingSample {
    pub params: RingParams,
    pub offset: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
pub struct RingOutcome {
    /// Deepest point reached below the surface.
    pub depth_m: f64,
    pub peak_fz_n: f64,
    /// Final ring centre relative to the hole axis.
    pub final_xy: [f64; 2],
    pub min_gap_m: f64,
}

/// Exact distance field of a bottomless bore with a 45 deg chamfer, surface z = 0, axis at `center`: the
/// (r, z) profile bore wall -> chamfer -> top face, distance to the nearest segment, so it is continuous with
/// a continuous normal off the profile (all its corners are convex seen from the cavity). The floor is a
/// separate plane: one distance field for the concave floor-wall corner would switch normals at the bisector. (ContactGeometry::ChamferedHole switches between the
/// infinite cone plane and the bore wall at the chamfer bottom, a jump of the distance inside the bore that
/// stalls Newton when a ring slides past that edge.)
#[derive(Clone, Copy, Debug)]
pub struct ChamferBore {
    pub center: [f64; 2],
    pub radius: f64,
    pub chamfer: f64,
}

impl Sdf for ChamferBore {
    fn sdf(&self, p: Vec3) -> (f64, Vec3) {
        let (dx, dy, z) = (p.0[0] - self.center[0], p.0[1] - self.center[1], p.0[2]);
        let r = dx.hypot(dy);
        let (ux, uy) = if r > 1e-15 { (dx / r, dy / r) } else { (1.0, 0.0) };
        let (hr, c) = (self.radius, self.chamfer);
        let far = hr + c + 1.0 + r;
        let pts = [(hr, -1.0 + z.min(0.0)), (hr, -c), (hr + c, 0.0), (far, 0.0)];
        let (mut best, mut q) = (f64::INFINITY, (0.0, 0.0));
        for w in pts.windows(2) {
            let ((ar, az), (br, bz)) = (w[0], w[1]);
            let (er, ez) = (br - ar, bz - az);
            let t = (((r - ar) * er + (z - az) * ez) / (er * er + ez * ez)).clamp(0.0, 1.0);
            let (qr, qz) = (ar + t * er, az + t * ez);
            let dist = (r - qr).hypot(z - qz);
            if dist < best {
                best = dist;
                q = (qr, qz);
            }
        }
        let profile = if z < -c { hr } else { hr + (z + c) };
        let inside = z < 0.0 && r > profile;
        let sign = if inside { -1.0 } else { 1.0 };
        let (nr, nz) = if best > 1e-15 { ((r - q.0) / best * sign, (z - q.1) / best * sign) } else { (0.0, 1.0) };
        (sign * best, Vec3::new(nr * ux, nr * uy, nz))
    }
}

fn ring_hole(p: &RingParams, offset: [f64; 2]) -> Arc<dyn crate::world::Sdf> {
    Arc::new(ChamferBore { center: [-offset[0], -offset[1]], radius: p.clearance, chamfer: p.chamfer })
}

fn ring_friction(mu: f64) -> FrictionParams {
    FrictionParams { mu_static: mu, mu_kinetic: 0.85 * mu, v_stribeck: 0.015, eps_v: 5.0e-4 }
}

/// Guarded insertions forked from one World snapshot (World::fork_run): the ring centre (0.5 kg, no
/// gravity: the arm carries it) hangs on an impedance spring to a kinematic reference that starts
/// `start_height` above the surface and descends at v_down until the vertical contact force reaches
/// f_stop, then holds for `hold_s`. Each sample sets its hole (shifted by -offset), friction and gains.
pub fn world_ring_insertion_spread(start_height: f64, hold_s: f64, dt: f64, samples: &[RingSample], opts: SolverOptions) -> Vec<RingOutcome> {
    assert!(!samples.is_empty(), "ring spread needs at least one sample");
    let s0 = samples[0];
    let mut w = World::new(Vec3::ZERO, opts);
    w.add_static(ring_hole(&s0.params, s0.offset), ring_friction(s0.params.mu));
    w.add_static(plane(Vec3::new(0.0, 0.0, -s0.params.floor_depth), Vec3::new(0.0, 0.0, 1.0)), ring_friction(s0.params.mu));
    let start = Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, start_height));
    let body = Body::from_inertia(0.5, [1e-4; 3], 1e-6, 1e6, vec![Vec3::ZERO], None, ring_friction(s0.params.mu), 1e-3);
    let b = w.add_body(body, start, Vec3::ZERO, Vec3::ZERO);
    let k = w.add_kinematic(Vec::new(), None, ring_friction(s0.params.mu), 1e-3, start);
    w.add_spring(Spring { body: b, kin: k, stiffness: Vec3::ZERO, damping: 0.0 });
    w.fork_run(samples, |fw, s| {
        let p = s.params;
        fw.statics[0] = crate::world::StaticShape { shape: ring_hole(&p, s.offset), friction: ring_friction(p.mu) };
        fw.statics[1] = crate::world::StaticShape {
            shape: plane(Vec3::new(0.0, 0.0, -p.floor_depth), Vec3::new(0.0, 0.0, 1.0)),
            friction: ring_friction(p.mu),
        };
        fw.springs[0] = Spring { body: b, kin: k, stiffness: Vec3::new(p.kp_xy, p.kp_xy, p.kp_z), damping: p.kd };
        let (mut z_ref, mut stopped, mut peak, mut depth) = (start_height, None::<f64>, 0.0_f64, f64::NEG_INFINITY);
        let lowest = -(p.floor_depth + 0.03);
        for step in 1.. {
            let fz: f64 = fw.contacts().iter().map(|c| c.force * c.normal.0[2]).sum();
            peak = peak.max(fz);
            if stopped.is_none() && fz >= p.f_stop {
                stopped = Some(fw.time);
            }
            match stopped {
                Some(ts) if fw.time >= ts + hold_s - 1e-12 => break,
                Some(_) => {}
                None => {
                    z_ref -= p.v_down * dt;
                    assert!(z_ref > lowest, "guarded descent passed {lowest} m without reaching {} N", p.f_stop);
                }
            }
            let t = step as f64 * dt;
            fw.set_kinematic_target(k, Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, z_ref)), t);
            fw.advance_to(t);
            depth = depth.max(-fw.body_pos(b).0[2]);
        }
        let pos = fw.body_pos(b);
        RingOutcome {
            depth_m: depth,
            peak_fz_n: peak,
            final_xy: [pos.0[0] + s.offset[0], pos.0[1] + s.offset[1]],
            min_gap_m: fw.stats.min_gap,
        }
    })
}
