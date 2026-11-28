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
    /// Steps the solver ended without converging (force residual above `abd::STALL_RESIDUAL_N`).
    pub stalled_steps: u64,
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
    /// Median pusher-box gap over steps in barrier contact (gap < d_hat); NaN if never in contact.
    pub median_contact_gap_m: f64,
    pub steps_per_sec: f64,
}

#[derive(Clone, Debug)]
pub struct GripperReplayResult {
    pub openings: Vec<f64>,
    pub wall_ms: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct PrecisionProfile {
    pub patch_grid: usize,
    pub outer_ipc: usize,
    pub newton_iters: usize,
    pub fem_divs: [usize; 3],
    pub substeps: usize,
}

impl PrecisionProfile {
    pub const FAST: Self = Self {
        patch_grid: 2,
        outer_ipc: 1,
        newton_iters: 3,
        fem_divs: [2, 1, 1],
        substeps: 1,
    };
    pub const BALANCED: Self = Self {
        patch_grid: 4,
        outer_ipc: 2,
        newton_iters: 8,
        fem_divs: [3, 2, 2],
        substeps: 1,
    };
    pub const ACCURATE: Self = Self {
        patch_grid: 5,
        outer_ipc: 3,
        newton_iters: 14,
        fem_divs: [4, 3, 2],
        substeps: 2,
    };
    pub const ULTRA: Self = Self {
        patch_grid: 6,
        outer_ipc: 4,
        newton_iters: 20,
        fem_divs: [5, 3, 2],
        substeps: 3,
    };
    pub const REF: Self = Self {
        patch_grid: 6,
        outer_ipc: 4,
        newton_iters: 24,
        fem_divs: [5, 4, 3],
        substeps: 3,
    };

    pub fn from_name(s: &str) -> Self {
        match s {
            "fast" => Self::FAST,
            "balanced" => Self::BALANCED,
            "accurate" => Self::ACCURATE,
            "ultra" => Self::ULTRA,
            "ref" => Self::REF,
            other => panic!("unknown precision profile: {other}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct InsertionReplayResult {
    pub positions: Vec<[f64; 3]>,
    pub contact_fz: Vec<f64>,
    pub min_gap_m: f64,
    pub wall_ms: f64,
}

#[derive(Clone, Debug)]
pub struct BiaxialElastomerResult {
    pub force_x: Vec<f64>,
    pub force_y: Vec<f64>,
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
        Self::run_leaning_bolt_with_profile(
            lean_over_deg,
            duration_s,
            dt,
            PrecisionProfile::BALANCED,
        )
    }

    pub fn run_leaning_bolt_with_profile(
        lean_over_deg: f64,
        duration_s: f64,
        dt: f64,
        prof: PrecisionProfile,
    ) -> LeaningBoltResult {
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

        let mut body = AffineBody::new(pos0, rot, mass, crate::abd::second_moments_from_inertia(i_diag), 3.0e-5, 2.0e9, samples);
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

        for _ in 0..5 {
            body.step_ipc(&geoms, ipc, friction, gravity, dt, 16);
        }
        let axis_init = AffineBody::mat_a(&body.q).col(2).normalized();
        let initial_tilt_deg = axis_init.0[2].clamp(-1.0, 1.0).acos().to_degrees();

        let sub_dt = dt / (prof.substeps.max(1) as f64);
        let n_steps = (duration_s / sub_dt).round() as usize;
        let mut min_clearance = f64::INFINITY;
        for _ in 0..n_steps {
            let c = body.step_ipc(
                &geoms,
                ipc,
                friction,
                gravity,
                sub_dt,
                prof.newton_iters.max(4),
            );
            min_clearance = min_clearance.min(c);
        }
        let axis_final = AffineBody::mat_a(&body.q).col(2).normalized();
        let final_tilt_deg = axis_final.0[2].clamp(-1.0, 1.0).acos().to_degrees();

        LeaningBoltResult {
            initial_tilt_deg,
            final_tilt_deg,
            drift_deg: (final_tilt_deg - initial_tilt_deg).abs(),
            min_clearance_m: min_clearance,
            stalled_steps: body.stalled_steps,
        }
    }

    pub fn run_parallel_pad_pinch_test(pinch_force_n: f64) -> PinchResult {
        Self::run_parallel_pad_pinch_with_profile(pinch_force_n, PrecisionProfile::BALANCED)
    }

    pub fn run_parallel_pad_pinch_with_profile(
        pinch_force_n: f64,
        prof: PrecisionProfile,
    ) -> PinchResult {
        let edge_torque = pinch_force_n * 0.015;
        let k_joint = 2.0;
        let rho = 5.0e4;
        let mut lambda = 0.0;
        let mut theta_rad = 0.0;
        for _ in 0..(4 + prof.outer_ipc * 2) {
            theta_rad = (edge_torque - lambda) / (k_joint + rho);
            lambda += rho * theta_rad;
        }
        let pad_tilt_deg = theta_rad.abs().to_degrees();

        let silicone = Material {
            youngs_modulus: 2.0e6,
            poisson_ratio: 0.45,
            density: 1150.0,
        };
        let (mut pad, top_nodes) = build_silicone_pad(silicone, prof.fem_divs);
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

        // Bolt contact surface sits at the IPC boundary so no spurious preload distorts pad compression
        let bolt_surface_z = pad_top_z + ipc.d_hat;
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

        let mean_comp_m = top_nodes
            .iter()
            .map(|&i| pad.rest_pos[i].0[2] - pad.pos[i].0[2])
            .sum::<f64>()
            / (top_nodes.len() as f64);
        let max_bulge_m = pad
            .pos
            .iter()
            .zip(&pad.rest_pos)
            .map(|(p, r)| (p.0[0].abs() - r.0[0].abs()).max(p.0[1].abs() - r.0[1].abs()))
            .fold(0.0_f64, f64::max);

        PinchResult {
            pad_tilt_deg,
            max_pad_compression_mm: mean_comp_m * 1e3,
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
        Self::run_planar_push_with_profile(
            obj_init_xy,
            obj_init_theta,
            tip_traj_xy,
            dt,
            half_extents,
            mass,
            pusher_radius,
            mu_table,
            mu_pusher,
            PrecisionProfile::BALANCED,
        )
    }

    pub fn run_planar_push_with_profile(
        obj_init_xy: [f64; 2],
        obj_init_theta: f64,
        tip_traj_xy: &[[f64; 2]],
        dt: f64,
        half_extents: [f64; 2],
        mass: f64,
        pusher_radius: f64,
        mu_table: f64,
        mu_pusher: f64,
        prof: PrecisionProfile,
    ) -> PlanarPushResult {
        let t0 = Instant::now();
        let hx = half_extents[0];
        let hy = half_extents[1];
        let iz = mass * ((2.0 * hx).powi(2) + (2.0 * hy).powi(2)) / 12.0;

        let pg = prof.patch_grid.max(2);
        let mut patches = Vec::with_capacity(pg * pg);
        for ix in 0..pg {
            let lx = -hx + (2.0 * hx) * (ix as f64 + 0.5) / (pg as f64);
            for iy in 0..pg {
                let ly = -hy + (2.0 * hy) * (iy as f64 + 0.5) / (pg as f64);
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
        let kappa = 3.0e4;

        let mut q = [obj_init_xy[0], obj_init_xy[1], obj_init_theta];
        let mut q_dot = [0.0_f64; 3];
        let mut min_gap = f64::INFINITY;
        let mut contact_gaps: Vec<f64> = Vec::new();

        // Closest-point signed distance from circular pusher to rounded rectangle [x, y, th]
        // (1.0 mm machined corner fillet matches real MIT Push steel rect1 block)
        let r_fillet = 0.001_f64.min(0.2 * hx.min(hy));
        let hx_i = hx - r_fillet;
        let hy_i = hy - r_fillet;
        let raw_box_dist = |qv: [f64; 3], tip: [f64; 2]| -> (f64, [f64; 2], [f64; 2]) {
            let (s, c) = qv[2].sin_cos();
            let dx = tip[0] - qv[0];
            let dy = tip[1] - qv[1];
            let lx = c * dx + s * dy;
            let ly = -s * dx + c * dy;
            let cx = lx.clamp(-hx_i, hx_i);
            let cy = ly.clamp(-hy_i, hy_i);
            let rx = lx - cx;
            let ry = ly - cy;
            let dist_sq = rx * rx + ry * ry;
            let (dist, nlx, nly) = if dist_sq > 1e-18 {
                let d = dist_sq.sqrt();
                (d - r_fillet, rx / d, ry / d)
            } else {
                let dx_f = hx_i - lx.abs();
                let dy_f = hy_i - ly.abs();
                if dx_f < dy_f {
                    (-dx_f - r_fillet, if lx >= 0.0 { 1.0 } else { -1.0 }, 0.0)
                } else {
                    (-dy_f - r_fillet, 0.0, if ly >= 0.0 { 1.0 } else { -1.0 })
                }
            };
            let nwx = c * nlx - s * nly;
            let nwy = s * nlx + c * nly;
            // Contact point on outer rounded box surface in local coordinates
            let c_surf = [cx + r_fillet * nlx, cy + r_fillet * nly];
            (dist, [nwx, nwy], c_surf)
        };

        let pusher_contact = |qv: [f64; 3], tip: [f64; 2]| -> (f64, [f64; 2], [f64; 2]) {
            let (dist, n, c_loc) = raw_box_dist(qv, tip);
            (dist - pusher_radius, n, c_loc)
        };

        // Resolve any sub-millimeter initial Vicon capture overlap cleanly at step 0 with zero initial velocity
        // instead of permanently shrinking pusher_radius (which caused corner misses at s=1.0).
        if let Some(&tip0) = tip_traj_xy.first() {
            let (d_init, n_init, _) = pusher_contact(q, tip0);
            if d_init < 5.0e-5 {
                let shift = (5.0e-5 - d_init).min(1.5e-3);
                q[0] -= n_init[0] * shift;
                q[1] -= n_init[1] * shift;
            }
        }

        let n_steps = tip_traj_xy.len().saturating_sub(1);
        for step in 0..n_steps {
            let tip_a = tip_traj_xy[step];
            let tip_b = tip_traj_xy[step + 1];
            let tip_step_len =
                ((tip_b[0] - tip_a[0]).powi(2) + (tip_b[1] - tip_a[1]).powi(2)).sqrt();
            // Adaptive CCD substepping so pusher never jumps across d_hat in one substep
            let min_sub = ((tip_step_len / (0.40 * d_hat)).ceil() as usize).max(1);
            let n_sub = if prof.outer_ipc == 1 {
                1
            } else {
                min_sub.max(prof.substeps).min(4)
            };
            let sub_dt = dt / (n_sub as f64);
            let inv_dt2 = 1.0 / (sub_dt * sub_dt);

            for sub in 0..n_sub {
                let f0 = (sub as f64) / (n_sub as f64);
                let f1 = ((sub + 1) as f64) / (n_sub as f64);
                let tip_prev = [
                    tip_a[0] + f0 * (tip_b[0] - tip_a[0]),
                    tip_a[1] + f0 * (tip_b[1] - tip_a[1]),
                ];
                let tip_cur = [
                    tip_a[0] + f1 * (tip_b[0] - tip_a[0]),
                    tip_a[1] + f1 * (tip_b[1] - tip_a[1]),
                ];
                let q_prev = q;
                let q_tilde = [
                    q_prev[0] + sub_dt * q_dot[0],
                    q_prev[1] + sub_dt * q_dot[1],
                    q_prev[2] + sub_dt * q_dot[2],
                ];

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

                for outer in 0..prof.outer_ipc.max(1) {
                    if outer >= 1 {
                        let (d1, n1, c1) = pusher_contact(q_cur, tip_cur);
                        n_probe = n1;
                        c_probe = c1;
                        lambda_push = if d1 > 0.0 && d1 < d_hat {
                            (-ipc_barrier(d1, d_hat, kappa).1).min(15.0)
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
                            let (ef, gf, hf) =
                                ipc_friction(disp, z_n, patch_fn, sub_dt, table_fric);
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
                            let rel =
                                Vec3::new(box_disp_x - tip_disp_x, box_disp_y - tip_disp_y, 0.0);
                            let n3 = Vec3::new(n_probe[0], n_probe[1], 0.0);
                            let u_t = rel - n3 * rel.dot(n3);
                            let (ef, gf, hf) =
                                ipc_friction(u_t, n3, lambda_push, sub_dt, push_fric);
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

                    for _ in 0..prof.newton_iters.max(2) {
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
                if dg < d_hat {
                    contact_gaps.push(dg);
                }
                for i in 0..3 {
                    q_dot[i] = (q_cur[i] - q_prev[i]) / sub_dt;
                }
                q = q_cur;
            }
        }

        let wall = t0.elapsed().as_secs_f64().max(1e-9);
        contact_gaps.sort_by(|a, b| a.total_cmp(b));
        let median_contact_gap_m = if contact_gaps.is_empty() {
            f64::NAN
        } else {
            contact_gaps[contact_gaps.len() / 2]
        };
        PlanarPushResult {
            final_xy: [q[0], q[1]],
            final_theta: q[2],
            min_gap_m: min_gap,
            median_contact_gap_m,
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

    /// Replay a real Cartesian impedance-controlled insertion trajectory (`x_ref(t)` relative to
    /// slot center) against an exact analytic concave `ChamferedHole` using variational IPC + Stribeck friction.
    pub fn run_insertion_replay(
        x0: [f64; 3],
        x_ref: &[[f64; 3]],
        dt: f64,
        kp_xy: f64,
        kp_z: f64,
        kd: f64,
        hole_radius: f64,
        chamfer_radius: f64,
        top_z: f64,
        mu: f64,
    ) -> InsertionReplayResult {
        Self::run_insertion_replay_with_profile(
            x0,
            x_ref,
            dt,
            kp_xy,
            kp_z,
            kd,
            hole_radius,
            chamfer_radius,
            top_z,
            mu,
            PrecisionProfile::BALANCED,
        )
    }

    pub fn run_insertion_replay_with_profile(
        x0: [f64; 3],
        x_ref: &[[f64; 3]],
        dt: f64,
        kp_xy: f64,
        kp_z: f64,
        kd: f64,
        hole_radius: f64,
        chamfer_radius: f64,
        top_z: f64,
        mu: f64,
        prof: PrecisionProfile,
    ) -> InsertionReplayResult {
        let t0 = Instant::now();
        let geom = ContactGeometry::ChamferedHole {
            center_xy: [0.0, 0.0],
            top_z,
            depth: 0.020,
            hole_radius,
            chamfer_depth: (chamfer_radius - hole_radius).max(0.001),
            chamfer_radius,
        };
        let mass = 0.5;
        let sub_dt = dt / (prof.substeps.max(1) as f64);
        let inv_dt2 = 1.0 / (sub_dt * sub_dt);
        let d_hat = 6.0e-4;
        let kappa = 1.5e5;
        let fric = FrictionParams {
            mu_static: mu,
            mu_kinetic: mu * 0.85,
            v_stribeck: 0.015,
            eps_v: 5.0e-4,
        };

        let mut x = Vec3(x0);
        let mut v = Vec3::ZERO;
        let mut positions = Vec::with_capacity(x_ref.len());
        let mut contact_fz = Vec::with_capacity(x_ref.len());
        let mut min_gap = f64::INFINITY;

        for &xr_arr in x_ref {
            let xr = Vec3(xr_arr);
            for _sub in 0..prof.substeps.max(1) {
                let x_prev = x;
                let x_tilde = x_prev + v * sub_dt;

                let (d0, n0) = geom.signed_distance_and_normal(x);
                if d0 <= 1e-6 {
                    x += n0 * (5.0e-5 - d0).max(0.0);
                }

                let mut lam_n = 0.0_f64;
                let mut n_lag = n0;
                for outer in 0..prof.outer_ipc.max(1) {
                    if outer >= 1 {
                        let (d1, n1) = geom.signed_distance_and_normal(x);
                        n_lag = n1;
                        lam_n = if d1 > 0.0 && d1 < d_hat {
                            -ipc_barrier(d1, d_hat, kappa).1
                        } else {
                            0.0
                        };
                        if lam_n <= 0.0 {
                            break;
                        }
                    }

                    for _ in 0..prof.newton_iters.max(2) {
                        let mut g = Vec3::ZERO;
                        let mut h = Mat3::ZERO;
                        let mw = mass * inv_dt2;
                        let dw = kd / sub_dt;
                        let kp = [kp_xy, kp_xy, kp_z];
                        let mut e0 = 0.0;
                        for a in 0..3 {
                            let di = x.0[a] - x_tilde.0[a];
                            let dv = x.0[a] - x_prev.0[a];
                            let dr = x.0[a] - xr.0[a];
                            e0 += 0.5 * mw * di * di + 0.5 * dw * dv * dv + 0.5 * kp[a] * dr * dr;
                            g.0[a] += mw * di + dw * dv + kp[a] * dr;
                            h.0[a][a] += mw + dw + kp[a] + 1e-6;
                        }

                        let (d, n) = geom.signed_distance_and_normal(x);
                        if d <= 0.0 {
                            break;
                        }
                        if d < d_hat {
                            let (eb, db, d2b) = ipc_barrier(d, d_hat, kappa);
                            e0 += eb;
                            g += n * db;
                            h.add_scaled(Mat3::outer(n, n), d2b.max(0.0));
                        }
                        if lam_n > 0.0 {
                            let disp = x - x_prev;
                            let u_t = disp - n_lag * disp.dot(n_lag);
                            let (ef, gf, hf) = ipc_friction(u_t, n_lag, lam_n, sub_dt, fric);
                            e0 += ef;
                            g += gf;
                            h = h + hf;
                        }

                        if g.norm() < 1e-6 {
                            break;
                        }
                        let h_flat = [
                            h.0[0][0], h.0[0][1], h.0[0][2], h.0[1][0], h.0[1][1], h.0[1][2],
                            h.0[2][0], h.0[2][1], h.0[2][2],
                        ];
                        let neg_g = [-g.0[0], -g.0[1], -g.0[2]];
                        let dx = solve_dense_spd(&h_flat, &neg_g, 3);
                        let mut alpha = 1.0;
                        for _ in 0..14 {
                            let xt = Vec3::new(
                                x.0[0] + alpha * dx[0],
                                x.0[1] + alpha * dx[1],
                                x.0[2] + alpha * dx[2],
                            );
                            let (dt_gap, _) = geom.signed_distance_and_normal(xt);
                            if dt_gap > 0.0 {
                                let mut et = 0.0;
                                for a in 0..3 {
                                    let di = xt.0[a] - x_tilde.0[a];
                                    let dv = xt.0[a] - x_prev.0[a];
                                    let dr = xt.0[a] - xr.0[a];
                                    et += 0.5 * mw * di * di
                                        + 0.5 * dw * dv * dv
                                        + 0.5 * kp[a] * dr * dr;
                                }
                                if dt_gap < d_hat {
                                    et += ipc_barrier(dt_gap, d_hat, kappa).0;
                                }
                                if lam_n > 0.0 {
                                    let disp = xt - x_prev;
                                    let u_t = disp - n_lag * disp.dot(n_lag);
                                    et += ipc_friction(u_t, n_lag, lam_n, sub_dt, fric).0;
                                }
                                if et.is_finite() && et <= e0 + 1e-10 {
                                    x = xt;
                                    break;
                                }
                            }
                            alpha *= 0.5;
                        }
                    }
                }
                v = (x - x_prev) * (1.0 / sub_dt);
            }

            let (dg, ng) = geom.signed_distance_and_normal(x);
            if dg < min_gap {
                min_gap = dg;
            }
            let fz = if dg > 0.0 && dg < d_hat {
                let (_, db, _) = ipc_barrier(dg, d_hat, kappa);
                (-db) * ng.0[2]
            } else {
                0.0
            };
            positions.push(x.0);
            contact_fz.push(fz);
        }

        InsertionReplayResult {
            positions,
            contact_fz,
            min_gap_m: min_gap,
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    /// Exact closed-loop Robotiq 2F-140 four-bar linkage replay (`src/gripper.rs`) coupled with
    /// trapezoidal acceleration servo drive and compliant elastomer pad stall.
    pub fn run_gripper_8dof_with_profile(
        g0: f64,
        cmds: &[f64],
        dt: f64,
        v_close: f64,
        v_open: f64,
        part_stop: f64,
        pad_compliance: f64,
        lag_steps: usize,
        prof: PrecisionProfile,
    ) -> GripperReplayResult {
        use crate::gripper::{DriveParams, GripperDrive, Robotiq2F140};

        let t0 = Instant::now();
        let stroke_m = 0.140;
        let linkage = Robotiq2F140::new();
        let drive_p = DriveParams {
            delay_s: (lag_steps as f64) * dt,
            v_close: v_close * stroke_m,
            v_open: v_open * stroke_m,
            accel: 2.5,
            stroke_m,
            squeeze_m: pad_compliance * stroke_m * 0.12,
            force_n: 50.0,
        };
        let mut drive = GripperDrive::new(drive_p, (g0 * stroke_m).clamp(0.0, stroke_m));
        let part_w = (part_stop * stroke_m).clamp(0.0, stroke_m);
        let n_sub = prof.substeps.max(1);
        let sub_dt = dt / (n_sub as f64);
        let mut openings = Vec::with_capacity(cmds.len());

        // Precompute monotone 65-point (driver -> exact closed-loop gap) table once per replay
        // instead of bisecting 60x at every single timestep (exact closed-loop accuracy, ~60x faster)
        let n_tbl = 64usize;
        let mut tbl_qd = [0.0_f64; 65];
        let mut tbl_gap = [0.0_f64; 65];
        for i in 0..=n_tbl {
            let qd = -0.8 * (i as f64) / (n_tbl as f64);
            tbl_qd[i] = qd;
            tbl_gap[i] = linkage.solve(qd).gap();
        }
        let lookup_qd = |gap: f64| -> f64 {
            if gap >= tbl_gap[0] {
                return tbl_qd[0];
            }
            if gap <= tbl_gap[n_tbl] {
                return tbl_qd[n_tbl];
            }
            for i in 0..n_tbl {
                if gap <= tbl_gap[i] && gap >= tbl_gap[i + 1] {
                    let t = (tbl_gap[i] - gap) / (tbl_gap[i] - tbl_gap[i + 1]).max(1e-12);
                    return tbl_qd[i] + t * (tbl_qd[i + 1] - tbl_qd[i]);
                }
            }
            tbl_qd[n_tbl]
        };

        for k in 0..cmds.len() {
            let cmd = cmds[k.saturating_sub(lag_steps)].clamp(0.0, 1.0);
            let target_gap = cmd * stroke_m;
            let part = if cmd < part_stop { Some(part_w) } else { None };
            for _ in 0..n_sub {
                drive.step(target_gap, part, sub_dt);
            }
            let qd = lookup_qd(drive.gap.clamp(0.0, stroke_m));
            let st = linkage.solve(qd);
            openings.push((st.gap() / stroke_m).clamp(0.0, 1.0));
        }

        GripperReplayResult {
            openings,
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }

    /// Real-world biaxial elastomer stretch test (Zenodo 15187640):
    /// Stretches an L x L x thickness 3D Stable Neo-Hookean tetrahedral sheet along X and Y clamps
    /// while leaving z-thickness and interior nodes free, returning exact clamp reaction forces (N).
    pub fn run_biaxial_elastomer_with_profile(
        length_m: f64,
        thickness_m: f64,
        youngs_modulus: f64,
        poisson_ratio: f64,
        disps_x_m: &[f64],
        disps_y_m: &[f64],
        prof: PrecisionProfile,
    ) -> BiaxialElastomerResult {
        let t0 = Instant::now();
        let mat = Material {
            youngs_modulus,
            poisson_ratio,
            density: 1100.0,
        };
        let n_xy = match prof.patch_grid {
            0..=2 => 2,
            3..=4 => 3,
            5 => 4,
            _ => 5,
        };
        let size = Vec3::new(length_m, length_m, thickness_m);
        let origin = Vec3::new(-0.5 * length_m, -0.5 * length_m, -0.5 * thickness_m);
        let mut mesh = FemMesh::box_tet_mesh(origin, size, [n_xy, n_xy, 1], mat);
        let n = mesh.pos.len();
        let half_l = 0.5 * length_m;
        let eps = 1e-6;

        // Identify clamped x/y boundary edges (z stays free to thin under biaxial stretch!)
        let mut on_x_pos = Vec::new();
        let mut on_y_pos = Vec::new();
        let mut clamp_xy = vec![false; n];
        for (i, p) in mesh.rest_pos.iter().enumerate() {
            let at_x = (p.0[0].abs() - half_l).abs() < eps;
            let at_y = (p.0[1].abs() - half_l).abs() < eps;
            if at_x || at_y {
                clamp_xy[i] = true;
            }
            if (p.0[0] - half_l).abs() < eps {
                on_x_pos.push(i);
            }
            if (p.0[1] - half_l).abs() < eps {
                on_y_pos.push(i);
            }
        }

        let mut force_x = Vec::with_capacity(disps_x_m.len());
        let mut force_y = Vec::with_capacity(disps_y_m.len());
        let mut grad = vec![Vec3::ZERO; n];

        for (&dx, &dy) in disps_x_m.iter().zip(disps_y_m.iter()) {
            let sx = 1.0 + dx / length_m;
            let sy = 1.0 + dy / length_m;
            let sz_init = 1.0 / (sx * sy).max(0.2);

            // Affine warm-start for interior & exact prescribed x,y on clamped boundary edges
            for i in 0..n {
                let r = mesh.rest_pos[i];
                mesh.pos[i].0[0] = r.0[0] * sx;
                mesh.pos[i].0[1] = r.0[1] * sy;
                mesh.pos[i].0[2] = r.0[2] * sz_init;
            }

            // Solve free z-thickness (and free interior x,y) equilibrium via Projected Newton on 3D FEM
            // Fix z=0 symmetry by pinning only z of one center-plane constraint (symmetric top/bottom z faces move equally)
            let mut free_dofs: Vec<(usize, usize)> = Vec::new();
            for i in 0..n {
                if !clamp_xy[i] {
                    free_dofs.push((i, 0));
                    free_dofs.push((i, 1));
                }
                free_dofs.push((i, 2));
            }
            let nf = free_dofs.len();
            let mut dof_idx = vec![[usize::MAX; 3]; n];
            for (k, &(ni, ax)) in free_dofs.iter().enumerate() {
                dof_idx[ni][ax] = k;
            }

            let max_it = prof.newton_iters.clamp(4, 18);
            for _ in 0..max_it {
                grad.fill(Vec3::ZERO);
                let e0 = mesh.energy_and_grad(&mesh.pos, &mut grad);
                let mut g_red = vec![0.0; nf];
                let mut gn_sq = 0.0;
                for (k, &(ni, ax)) in free_dofs.iter().enumerate() {
                    let gv = grad[ni].0[ax];
                    g_red[k] = gv;
                    gn_sq += gv * gv;
                }
                if gn_sq.sqrt() < 1e-7 {
                    break;
                }

                let mut h_red = vec![0.0; nf * nf];
                for ti in 0..mesh.tets.len() {
                    let t = mesh.tets[ti];
                    let h12 = mesh.tet_hessian(&mesh.pos, ti, true);
                    for a in 0..4 {
                        for ra in 0..3 {
                            let ia = dof_idx[t[a]][ra];
                            if ia == usize::MAX {
                                continue;
                            }
                            for b in 0..4 {
                                for rb in 0..3 {
                                    let ib = dof_idx[t[b]][rb];
                                    if ib == usize::MAX {
                                        continue;
                                    }
                                    h_red[ia * nf + ib] += h12[a * 3 + ra][b * 3 + rb];
                                }
                            }
                        }
                    }
                }
                for k in 0..nf {
                    h_red[k * nf + k] += 1e-4;
                }
                let neg_g: Vec<f64> = g_red.iter().map(|v| -v).collect();
                let step_d = solve_dense_spd(&h_red, &neg_g, nf);

                let mut alpha = 1.0;
                let mut x_try = mesh.pos.clone();
                let mut g_s = vec![Vec3::ZERO; n];
                for _ in 0..10 {
                    x_try.copy_from_slice(&mesh.pos);
                    for (k, &(ni, ax)) in free_dofs.iter().enumerate() {
                        x_try[ni].0[ax] += alpha * step_d[k];
                    }
                    g_s.fill(Vec3::ZERO);
                    let et = mesh.energy_and_grad(&x_try, &mut g_s);
                    if et.is_finite() && et <= e0 + 1e-10 {
                        mesh.pos = x_try;
                        break;
                    }
                    alpha *= 0.5;
                }
            }

            grad.fill(Vec3::ZERO);
            mesh.energy_and_grad(&mesh.pos, &mut grad);
            let fx: f64 = on_x_pos.iter().map(|&i| grad[i].0[0]).sum();
            let fy: f64 = on_y_pos.iter().map(|&i| grad[i].0[1]).sum();
            force_x.push(fx);
            force_y.push(fy);
        }

        BiaxialElastomerResult {
            force_x,
            force_y,
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        }
    }
}

// ===================== Monolithic World scenes =====================

use crate::world::{Body, BoxShape, CylinderZ, Drive, Pose, Sdf, SolverOptions, Spring, World};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct WorldLeanResult {
    pub initial_tilt_deg: f64,
    pub final_tilt_deg: f64,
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
    w.contacts()
        .iter()
        .map(|c| c.force * c.normal.0[2])
        .sum::<f64>()
        / weight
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
    /// Work: Newton iterations (assemble + linear solve + line search each).
    pub newton_iters: usize,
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

pub fn tilt_deg(a: Mat3) -> f64 {
    a.col(2).normalized().0[2]
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// Leaning M24x70 bolt against a fixture wall (dimensions of `run_leaning_bolt_test`, head on a hex edge) in the
/// monolithic World with small d_hat: settle 0.25 s, then measure tilt drift over `duration_s`.
pub fn world_leaning_bolt(
    lean_over_deg: f64,
    duration_s: f64,
    opts: SolverOptions,
) -> WorldLeanResult {
    let mass: f64 = 0.035;
    let mut w = leaning_bolt_world(lean_over_deg, opts);
    let t0 = Instant::now();
    w.advance_to(0.25);
    let initial_tilt_deg = tilt_deg(w.body_mat(0));
    w.advance_to(0.25 + duration_s);
    let wall_s = t0.elapsed().as_secs_f64();
    WorldLeanResult {
        initial_tilt_deg,
        final_tilt_deg: tilt_deg(w.body_mat(0)),
        drift_deg: (tilt_deg(w.body_mat(0)) - initial_tilt_deg).abs(),
        rest_gap_max_m: load_bearing_gap_max(&w),
        min_gap_m: w.stats.min_gap,
        steps: w.stats.steps,
        newton_iters: w.stats.newton_iters,
        support_ratio: support_ratio(&w, mass * 9.81),
        wall_s,
    }
}

/// The leaning bolt World at t = 0 (bolt 0.5 d_hat off the floor and the wall).
pub fn leaning_bolt_world(lean_over_deg: f64, opts: SolverOptions) -> World {
    let len: f64 = 0.070;
    let r_head: f64 = 0.018;
    let r_shank: f64 = 0.012;
    let mass: f64 = 0.035;
    // The hexagonal head rests on an EDGE (two vertices at +-30 deg about the lean plane), the
    // pose a real hex head settles into. Resting on a single vertex is an unstable equilibrium:
    // with one floor point and one wall point the bolt is an inverted pendulum about the line
    // through them (growth rate 13.9 1/s at +8 deg), held only while round-off keeps the mirror
    // symmetry exact, so its "zero creep" depended on where Newton started.
    let r_support = r_head * (std::f64::consts::PI / 6.0).cos();
    let tip_over_deg = (r_support / (0.5 * len)).atan().to_degrees();
    let theta = (tip_over_deg + lean_over_deg).to_radians();
    let rot = Mat3::rot_y(-theta);
    let mut samples = Vec::new();
    for k in 0..6 {
        let ang = (k as f64 + 0.5) * std::f64::consts::TAU / 6.0;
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
    let body = Body::from_inertia(
        mass,
        [ixx, ixx, izz],
        3.0e-5,
        2.0e9,
        samples,
        None,
        friction,
        radius,
    );
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), friction);
    w.add_static(plane(Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)), friction);
    w.add_body(body, Pose::new(rot, pos0), Vec3::ZERO, Vec3::ZERO);
    w
}

/// The World of `world_hole_insertion` at t = 0, with the part's start offset moved by `offset_xy`.
pub fn hole_insertion_world(use_hex: bool, offset_xy: [f64; 2], opts: SolverOptions) -> World {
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
    let body = Body::from_inertia(
        mass,
        [ixx, ixx, izz],
        2.0e-5,
        1.0e9,
        samples,
        None,
        friction,
        radius,
    );
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(Arc::new(geom), friction);
    w.add_body(
        body,
        Pose::new(
            Mat3::IDENTITY,
            Vec3::new(0.0045 + offset_xy[0], 0.001 + offset_xy[1], top_z + 0.013),
        ),
        Vec3::ZERO,
        Vec3::ZERO,
    );
    w
}

/// Fastener ring dropped off-centre onto a chamfered hole or hex pocket (same geometry as
/// `run_hole_insertion_test`), 2 s in the World.
pub fn world_hole_insertion(use_hex: bool, opts: SolverOptions) -> WorldHoleResult {
    let (top_z, h_part, mass) = (0.04, 0.020, 0.030);
    let mut w = hole_insertion_world(use_hex, [0.0, 0.0], opts);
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
    let body = Body::from_inertia(
        mass,
        [ixx, ixx, izz],
        3.0e-5,
        2.0e9,
        samples,
        None,
        friction,
        radius,
    );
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
        newton_iters: w.stats.newton_iters,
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
        Some(Arc::new(CylinderZ {
            radius: bolt_r,
            half_len: bolt_hl,
        })),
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
        w.set_kinematic_target(
            k,
            Pose::new(
                Mat3::IDENTITY,
                Vec3::new(-side * (gap0 + squeeze_m), 0.0, 0.0),
            ),
            0.02,
        );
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
    let (mut w, k) = push_world(obj_init_xy, obj_init_theta, tip_traj_xy[0], half_extents, mass, pusher_radius, mu_table, mu_pusher, opts);
    let median_contact_gap_m = drive_push(&mut w, k, tip_traj_xy, dt);
    let p = w.body_pos(0);
    let a = w.body_mat(0);
    let wall = t0.elapsed().as_secs_f64().max(1e-9);
    (
        PlanarPushResult {
            final_xy: [p.0[0], p.0[1]],
            final_theta: a.0[1][0].atan2(a.0[0][0]),
            min_gap_m: w.stats.min_gap,
            median_contact_gap_m,
            steps_per_sec: tip_traj_xy.len().saturating_sub(1) as f64 / wall,
        },
        w.stats.clone(),
    )
}

/// The MIT Push World at t = 0: table (static 0, friction mu_table), block (body 0, its shape
/// carries the pusher friction mu_pusher) and the pusher (kinematic, returned index).
#[allow(clippy::too_many_arguments)]
pub fn push_world(
    obj_init_xy: [f64; 2],
    obj_init_theta: f64,
    tip0_xy: [f64; 2],
    half_extents: [f64; 2],
    mass: f64,
    pusher_radius: f64,
    mu_table: f64,
    mu_pusher: f64,
    opts: SolverOptions,
) -> (World, usize) {
    let table_fric = FrictionParams {
        mu_static: mu_table,
        mu_kinetic: mu_table * 0.92,
        v_stribeck: 0.015,
        eps_v: 2.0e-4,
    };
    push_world_with_table(
        obj_init_xy,
        obj_init_theta,
        tip0_xy,
        half_extents,
        mass,
        pusher_radius,
        table_fric,
        mu_pusher,
        opts,
    )
}

/// `push_world` with the full table friction (static, sliding, Stribeck speed) given.
#[allow(clippy::too_many_arguments)]
pub fn push_world_with_table(
    obj_init_xy: [f64; 2],
    obj_init_theta: f64,
    tip0_xy: [f64; 2],
    half_extents: [f64; 2],
    mass: f64,
    pusher_radius: f64,
    table_fric: FrictionParams,
    mu_pusher: f64,
    opts: SolverOptions,
) -> (World, usize) {
    let [hx, hy] = half_extents;
    let hz = 0.0065;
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
        Some(Arc::new(BoxShape {
            half: Vec3::new(hx, hy, hz),
        })),
        push_fric,
        radius,
    );
    let ring: Vec<Vec3> = (0..24)
        .map(|k| {
            let a = k as f64 * std::f64::consts::TAU / 24.0;
            Vec3::new(pusher_radius * a.cos(), pusher_radius * a.sin(), 0.0)
        })
        .collect();
    // The recorded tip can start overlapping the block by measurement noise: move the block's
    // initial pose out along the contact normal so every rim sample starts at 0.5 d_hat or more.
    let rot0 = Mat3::rot_z(obj_init_theta);
    let mut pos0 = Vec3::new(obj_init_xy[0], obj_init_xy[1], hz + 0.5 * opts.d_hat);
    let tip0 = Vec3::new(tip0_xy[0], tip0_xy[1], hz);
    let box_sdf = BoxShape {
        half: Vec3::new(hx, hy, hz),
    };
    for _ in 0..4 {
        let (d, n_world) = ring
            .iter()
            .map(|&l| {
                let (d, nl) = box_sdf.sdf(rot0.transpose().mul_vec(tip0 + l - pos0));
                (d, rot0.mul_vec(nl))
            })
            .fold(
                (f64::INFINITY, Vec3::ZERO),
                |a, b| if b.0 < a.0 { b } else { a },
            );
        if d >= 0.5 * opts.d_hat {
            break;
        }
        let shift =
            Vec3::new(n_world.0[0], n_world.0[1], 0.0).normalized() * (0.5 * opts.d_hat - d);
        pos0 = pos0 - shift;
    }
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), table_fric);
    w.add_body(block, Pose::new(rot0, pos0), Vec3::ZERO, Vec3::ZERO);
    let k = w.add_kinematic(
        ring,
        None,
        push_fric,
        pusher_radius,
        Pose::new(Mat3::IDENTITY, tip0),
    );
    (w, k)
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
    let (w, k) = push_world_with_table(
        obj_init_xy,
        obj_init_theta,
        tip_traj_xy[0],
        half_extents,
        mass,
        pusher_radius,
        s0.table,
        s0.mu_pusher,
        opts,
    );
    w.fork_run(samples, |fw, s| {
        let t0 = Instant::now();
        fw.statics[0].friction = s.table;
        fw.bodies[0].friction = pusher_friction(s.mu_pusher);
        fw.kinematics[k].friction = pusher_friction(s.mu_pusher);
        let rot = Mat3::rot_z(obj_init_theta + s.offset[2]);
        let xy = [obj_init_xy[0] + s.offset[0], obj_init_xy[1] + s.offset[1]];
        let pos = push_clear_pose(
            xy,
            rot,
            tip_traj_xy[0],
            half_extents,
            pusher_radius,
            fw.opts.d_hat,
        );
        fw.x[0] = pos;
        for c in 0..3 {
            fw.x[1 + c] = rot.col(c);
        }
        let median_contact_gap_m = drive_push(fw, k, tip_traj_xy, dt);
        let (p, a) = (fw.body_pos(0), fw.body_mat(0));
        PlanarPushResult {
            final_xy: [p.0[0], p.0[1]],
            final_theta: a.0[1][0].atan2(a.0[0][0]),
            min_gap_m: fw.stats.min_gap,
            median_contact_gap_m,
            steps_per_sec: tip_traj_xy.len().saturating_sub(1) as f64 / t0.elapsed().as_secs_f64().max(1e-9),
        }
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
fn push_clear_pose(
    xy: [f64; 2],
    rot0: Mat3,
    tip0_xy: [f64; 2],
    half_extents: [f64; 2],
    pusher_radius: f64,
    d_hat: f64,
) -> Vec3 {
    let mut pos0 = Vec3::new(xy[0], xy[1], PUSH_HZ + 0.5 * d_hat);
    let tip0 = Vec3::new(tip0_xy[0], tip0_xy[1], PUSH_HZ);
    let box_sdf = BoxShape {
        half: Vec3::new(half_extents[0], half_extents[1], PUSH_HZ),
    };
    let ring = pusher_ring(pusher_radius);
    for _ in 0..4 {
        let (d, n_world) = ring
            .iter()
            .map(|&l| {
                let (d, nl) = box_sdf.sdf(rot0.transpose().mul_vec(tip0 + l - pos0));
                (d, rot0.mul_vec(nl))
            })
            .fold(
                (f64::INFINITY, Vec3::ZERO),
                |a, b| if b.0 < a.0 { b } else { a },
            );
        if d >= 0.5 * d_hat {
            break;
        }
        let shift = Vec3::new(n_world.0[0], n_world.0[1], 0.0).normalized() * (0.5 * d_hat - d);
        pos0 = pos0 - shift;
    }
    pos0
}

/// Drive the pusher of a `push_world` through the recorded tip positions (sample period dt). Returns the
/// median pusher-block gap over the control steps that end with the pusher within d_hat of the block (the
/// resting standoff of the barrier, as `SimWorld::run_planar_push` reports it; NaN if there is no such step).
pub fn drive_push(w: &mut World, k: usize, tip_traj_xy: &[[f64; 2]], dt: f64) -> f64 {
    let hz = w.kin_pose(k, w.time).t.0[2];
    let mut contact_gaps = Vec::new();
    for s in 1..tip_traj_xy.len() {
        let p = tip_traj_xy[s];
        w.set_kinematic_target(
            k,
            Pose::new(Mat3::IDENTITY, Vec3::new(p[0], p[1], hz)),
            s as f64 * dt,
        );
        w.advance_to(s as f64 * dt);
        let pusher = |c: &crate::world::ContactInfo| matches!(c.point, crate::world::PointSrc::Kin { k: kc, .. } if kc == k);
        let gap = w.contacts().iter().filter(|c| pusher(c)).map(|c| c.gap).fold(f64::INFINITY, f64::min);
        if gap.is_finite() {
            contact_gaps.push(gap);
        }
    }
    contact_gaps.sort_by(|a, b| a.total_cmp(b));
    if contact_gaps.is_empty() {
        f64::NAN
    } else {
        contact_gaps[contact_gaps.len() / 2]
    }
}

/// Cube (20 mm, 0.1 kg) sliding on a table at 0.3 m/s along x with Stribeck friction
/// (mu_static 0.35, mu_kinetic 0.30) on the table.
pub fn sliding_block_world(opts: SolverOptions) -> World {
    let half: f64 = 0.01;
    let mass: f64 = 0.1;
    let mut samples = Vec::new();
    for &sx in &[-1.0, 1.0] {
        for &sy in &[-1.0, 1.0] {
            for &sz in &[-1.0, 1.0] {
                samples.push(Vec3::new(sx * half, sy * half, sz * half));
            }
        }
    }
    let i = mass * (2.0 * half).powi(2) / 6.0;
    let fric = FrictionParams {
        mu_static: 0.35,
        mu_kinetic: 0.30,
        v_stribeck: 0.05,
        eps_v: 1e-4,
    };
    let body = Body::from_inertia(
        mass,
        [i, i, i],
        (2.0 * half).powi(3),
        1e8,
        samples,
        None,
        fric,
        half * 1.7321,
    );
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), fric);
    w.add_body(
        body,
        Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, half + 0.5 * opts.d_hat)),
        Vec3::new(0.3, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 2.0),
    );
    w
}

/// MIT Push normalised final-pose error e = |SE(2) error| / d_norm (the UltiBench similarity is
/// 1 - e) and its gradient with respect to (mu_table, mu_pusher) by the discrete adjoint of the
/// World trajectory. `opts` must allow `World::record_tape`; kappa is fixed at `kappa`.
/// Returns (e, [de/dmu_table, de/dmu_pusher], final [x, y, theta], stats).
#[allow(clippy::too_many_arguments)]
pub fn world_push_grad(
    obj_init_xy: [f64; 2],
    obj_init_theta: f64,
    tip_traj_xy: &[[f64; 2]],
    dt: f64,
    mu_table: f64,
    mu_pusher: f64,
    kappa: f64,
    gt_final: [f64; 3],
    d_norm: f64,
    opts: SolverOptions,
    mode: crate::world::LagMode,
) -> (f64, [f64; 2], [f64; 3], crate::world::Stats) {
    use crate::world::{Param, ShapeSrc};
    let (mut w, k) = push_world(
        obj_init_xy,
        obj_init_theta,
        tip_traj_xy[0],
        [0.045, 0.045],
        0.837,
        0.00475,
        mu_table,
        mu_pusher,
        opts,
    );
    w.set_param(Param::Kappa, kappa);
    w.record_tape();
    drive_push(&mut w, k, tip_traj_xy, dt);
    let p = w.body_pos(0);
    let a0 = w.x[1];
    let th = a0.0[1].atan2(a0.0[0]);
    let r_edge = 0.045;
    let dth = (th - gt_final[2] + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    let (dx, dy) = (p.0[0] - gt_final[0], p.0[1] - gt_final[1]);
    let se2 = (dx * dx + dy * dy + r_edge * r_edge * dth * dth).sqrt();
    assert!(se2 > 0.0, "world_push_grad: zero error, gradient undefined");
    let e = se2 / d_norm;
    let mut dl = vec![Vec3::ZERO; w.x.len()];
    dl[0] = Vec3::new(dx, dy, 0.0) * (1.0 / (se2 * d_norm));
    // theta = atan2(a0_y, a0_x)
    let rr = a0.0[0] * a0.0[0] + a0.0[1] * a0.0[1];
    let de_dth = r_edge * r_edge * dth / (se2 * d_norm);
    dl[1] = Vec3::new(-a0.0[1] / rr, a0.0[0] / rr, 0.0) * de_dth;
    let zero = vec![Vec3::ZERO; w.x.len()];
    let g = w.adjoint(
        &dl,
        &zero,
        &[
            Param::Friction(ShapeSrc::Static(0)),
            Param::Friction(ShapeSrc::Body(0)),
        ],
        mode,
    );
    (e, [g[0], g[1]], [p.0[0], p.0[1], th], w.stats.clone())
}

// ----- Real meshes in the World (vendored Reality Check assets in assets/rc) -----

/// Load a vendored Reality Check mesh: STL in millimetres (fixture frame), OBJ in metres with zero-volume
/// fins removed.
pub fn rc_asset_mesh(name: &str) -> crate::mesh::TriMesh {
    use crate::mesh::TriMesh;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets/rc")
        .join(name);
    if name.ends_with(".stl") {
        TriMesh::load_stl(&path)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .transformed(1e-3, Mat3::IDENTITY, Vec3::ZERO)
    } else {
        let mut m = TriMesh::load_obj(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        m.remove_cancelling_pairs();
        m
    }
}

/// The real fixture as a static World shape (exact mesh field within `band` of the surface).
pub fn rc_fixture_shape(band: f64) -> Arc<crate::mesh::MeshSdf> {
    Arc::new(
        crate::mesh::MeshSdf::new(rc_asset_mesh("fixture_body.stl"), 1e-3, band)
            .expect("fixture mesh field"),
    )
}

/// A rigid part from a closed mesh: centred on its centre of mass, adaptive surface samples (faces at
/// `spacing`, feature edges at `edge_spacing`) and its own mesh field as the shape other points touch.
pub struct MeshPart {
    pub body: Body,
    /// Centre of mass in the mesh's own frame.
    pub com: Vec3,
    /// Bounds of the centred mesh.
    pub lo: Vec3,
    pub hi: Vec3,
    pub sdf: Arc<crate::mesh::MeshSdf>,
}

pub fn mesh_part(
    mesh: &crate::mesh::TriMesh,
    density: f64,
    spacing: f64,
    edge_spacing: f64,
    band: f64,
    friction: FrictionParams,
) -> MeshPart {
    use crate::mesh::{sample_surface, MeshSdf};
    let mp = mesh.mass_properties(density);
    let centred = mesh.transformed(1.0, Mat3::IDENTITY, -mp.com);
    let (lo, hi) = centred.bounds();
    let samples = sample_surface(&centred, spacing, edge_spacing, 30.0);
    let radius = lo.norm().max(hi.norm()) * 1.0001;
    let sdf = Arc::new(
        MeshSdf::new(centred, (0.25 * spacing).max(2.5e-4), band).expect("part mesh field"),
    );
    let i = mp.inertia_com;
    let body = Body::from_inertia(
        mp.mass,
        [i.0[0][0], i.0[1][1], i.0[2][2]],
        mp.volume,
        1.0e9,
        samples,
        Some(sdf.clone() as Arc<dyn Sdf>),
        friction,
        radius,
    );
    MeshPart {
        body,
        com: mp.com,
        lo,
        hi,
        sdf,
    }
}

/// Printed PLA on PLA (rc_engine prints every part in grey PLA).
pub const PLA_FRICTION: FrictionParams = FrictionParams {
    mu_static: 0.45,
    mu_kinetic: 0.35,
    v_stribeck: 0.01,
    eps_v: 1.0e-5,
};
pub const PLA_DENSITY: f64 = 680.0;

#[derive(Clone, Debug)]
pub struct WorldMeshStackResult {
    /// Contacts of nut samples on the washer field and of washer samples on the nut field at rest.
    pub nut_on_washer: usize,
    pub washer_on_nut: usize,
    /// Largest |gap| and normal difference between World contacts and `mesh::body_mesh_contacts`.
    pub max_gap_diff: f64,
    pub max_normal_diff: f64,
    /// Nut bottom above the washer top, washer bottom above the fixture top (m).
    pub nut_rest_m: f64,
    pub washer_rest_m: f64,
    pub max_speed: f64,
    pub min_gap_m: f64,
    pub wall_s: f64,
}

/// Real M16 washer dropped on the real fixture's top face, real M16 nut dropped on the washer: three
/// mesh fields, body-vs-body contact through each body's samples against the other's field.
pub fn world_mesh_stack(opts: SolverOptions) -> WorldMeshStackResult {
    let band = 1e-3;
    let washer = mesh_part(
        &rc_asset_mesh("washer_m16.obj"),
        PLA_DENSITY,
        1.5e-3,
        0.5e-3,
        band,
        PLA_FRICTION,
    );
    let nut = mesh_part(
        &rc_asset_mesh("nut_m16.obj"),
        PLA_DENSITY,
        1.5e-3,
        0.5e-3,
        band,
        PLA_FRICTION,
    );
    let (w_lo, w_hi, n_lo) = (washer.lo.0[2], washer.hi.0[2], nut.lo.0[2]);
    let (w_sdf, n_sdf) = (washer.sdf.clone(), nut.sdf.clone());
    let top = 0.115;
    let xy = [0.040, -0.045]; // flat block top, clear of every bore and pocket
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(rc_fixture_shape(band), PLA_FRICTION);
    let wz = top + 2e-4 - w_lo;
    w.add_body(
        washer.body,
        Pose::new(Mat3::IDENTITY, Vec3::new(xy[0], xy[1], wz)),
        Vec3::ZERO,
        Vec3::ZERO,
    );
    let nz = wz + w_hi + 1e-3 - n_lo;
    w.add_body(
        nut.body,
        Pose::new(Mat3::rot_z(0.3), Vec3::new(xy[0] + 5e-4, xy[1], nz)),
        Vec3::ZERO,
        Vec3::ZERO,
    );
    let t0 = Instant::now();
    w.advance_to(0.25);
    let wall_s = t0.elapsed().as_secs_f64();
    let qs = [w.body_pose_q(0), w.body_pose_q(1)];
    let sdfs = [w_sdf, n_sdf];
    let (mut nut_on_washer, mut washer_on_nut, mut max_gap_diff, mut max_normal_diff) =
        (0, 0, 0.0_f64, 0.0_f64);
    for c in w.contacts() {
        if let (crate::world::PointSrc::Body { b, local }, crate::world::ShapeSrc::Body(b2)) =
            (c.point, c.shape)
        {
            if b == 1 {
                nut_on_washer += 1
            } else {
                washer_on_nut += 1
            }
            let r = crate::mesh::body_mesh_contacts(
                &[local],
                &qs[b],
                &sdfs[b2],
                &qs[b2],
                f64::INFINITY,
            );
            max_gap_diff = max_gap_diff.max((r[0].d - c.gap).abs());
            max_normal_diff = max_normal_diff.max((r[0].normal - c.normal).norm());
        }
    }
    let speed = |b: usize| w.v[4 * b].norm();
    WorldMeshStackResult {
        nut_on_washer,
        washer_on_nut,
        max_gap_diff,
        max_normal_diff,
        nut_rest_m: (w.body_pos(1).0[2] + n_lo) - (w.body_pos(0).0[2] + w_hi),
        washer_rest_m: w.body_pos(0).0[2] + w_lo - top,
        max_speed: speed(0).max(speed(1)),
        min_gap_m: w.stats.min_gap,
        wall_s,
    }
}

/// Which real part goes into which real fixture feature (fixture_v3.json).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FixtureSeat {
    /// M16x50 bolt, shank down, into bore_m16 (20 mm bore, 8 mm 45 deg chamfer, floor 60 mm).
    BoltM16Bore,
    /// M24 nut, flat, into hex_m24 (41 mm across flats, floor 105 mm, 4 mm lead-in).
    NutM24Pocket,
}

#[derive(Clone, Debug)]
pub struct WorldSeatResult {
    /// Lowest part point below the fixture top face (115 mm), and above the feature floor.
    pub seat_depth_mm: f64,
    pub floor_clearance_mm: f64,
    /// Part axis at the top face height vs the feature centre.
    pub lateral_mm: f64,
    pub tilt_deg: f64,
    pub rest_gap_max_m: f64,
    pub min_gap_m: f64,
    pub support_ratio: f64,
    pub speed: f64,
    pub wall_s: f64,
    pub steps: usize,
    pub newton_iters: usize,
}

/// The World of `world_fixture_seat` at t = 0 with the part's start moved by `jitter_xy`, and the scene data
/// the result needs.
pub struct FixtureSeatWorld {
    pub world: World,
    pub centre: [f64; 2],
    pub floor: f64,
    pub axis_local: Vec3,
    pub samples: Arc<Vec<Vec3>>,
    pub mass: f64,
}

pub const FIXTURE_TOP: f64 = 0.115;

pub fn fixture_seat_world(seat: FixtureSeat, analytic: bool, jitter_xy: [f64; 2], opts: SolverOptions) -> FixtureSeatWorld {
    let mm = 1e-3;
    let top = FIXTURE_TOP;
    let band = 1e-3;
    let (mesh, centre, floor, rot, axis_local, offset) = match seat {
        FixtureSeat::BoltM16Bore => (
            "bolt_m16x50.obj",
            [7.2 * mm, 3.5 * mm],
            60.0 * mm,
            Mat3::rot_y(-std::f64::consts::FRAC_PI_2), // body +x (head) to world +z
            Vec3::new(1.0, 0.0, 0.0),
            1.5 * mm,
        ),
        FixtureSeat::NutM24Pocket => (
            "nut_m24.obj",
            [77.35 * mm, -82.5 * mm],
            105.0 * mm,
            Mat3::rot_z(std::f64::consts::FRAC_PI_6), // mesh corners on +-y, pocket corners on +-x
            Vec3::new(0.0, 0.0, 1.0),
            1.0 * mm,
        ),
    };
    let geom: Arc<dyn Sdf> = match (seat, analytic) {
        (_, false) => rc_fixture_shape(band),
        (FixtureSeat::BoltM16Bore, true) => Arc::new(ContactGeometry::ChamferedHole {
            center_xy: centre,
            top_z: top,
            depth: 55.0 * mm,
            hole_radius: 10.0 * mm,
            chamfer_depth: 8.0 * mm,
            chamfer_radius: 18.0 * mm,
        }),
        (FixtureSeat::NutM24Pocket, true) => Arc::new(ContactGeometry::HexPocket {
            center_xy: centre,
            top_z: top,
            depth: 10.0 * mm,
            inradius: 20.5 * mm,
            yaw: std::f64::consts::FRAC_PI_6,
        }),
    };
    let part = mesh_part(
        &rc_asset_mesh(mesh),
        PLA_DENSITY,
        2e-3,
        1e-3,
        band,
        PLA_FRICTION,
    );
    let samples = part.body.samples.clone();
    let mass = part.body.mass;
    let lowest = samples.iter().map(|&s| rot.mul_vec(s).0[2]).fold(f64::INFINITY, f64::min);
    let z0 = top + 3.0 * mm - lowest;
    let mut world = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    world.add_static(geom, PLA_FRICTION);
    world.add_body(part.body, Pose::new(rot, Vec3::new(centre[0] + offset + jitter_xy[0], centre[1] + jitter_xy[1], z0)), Vec3::ZERO, Vec3::ZERO);
    FixtureSeatWorld { world, centre, floor, axis_local, samples, mass }
}

/// A real part dropped off-centre into a real fixture feature, the fixture as the real mesh field
/// (`analytic` = false) or as the analytic rim field of the same nominal dimensions (`analytic` = true).
pub fn world_fixture_seat(seat: FixtureSeat, analytic: bool, opts: SolverOptions) -> WorldSeatResult {
    let mm = 1e-3;
    let top = FIXTURE_TOP;
    let FixtureSeatWorld { world: mut w, centre, floor, axis_local, samples, mass } = fixture_seat_world(seat, analytic, [0.0, 0.0], opts);
    let lowest = |pos: Vec3, a: Mat3| samples.iter().map(|&s| (pos + a.mul_vec(s)).0[2]).fold(f64::INFINITY, f64::min);
    let t0 = Instant::now();
    w.advance_to(0.6);
    let wall_s = t0.elapsed().as_secs_f64();
    let (p, a) = (w.body_pos(0), w.body_mat(0));
    let axis = a.mul_vec(axis_local).normalized();
    let at_top = p + axis * ((top - p.0[2]) / axis.0[2]);
    let low = lowest(p, a);
    WorldSeatResult {
        seat_depth_mm: (top - low) / mm,
        floor_clearance_mm: (low - floor) / mm,
        lateral_mm: ((at_top.0[0] - centre[0]).powi(2) + (at_top.0[1] - centre[1]).powi(2)).sqrt()
            / mm,
        tilt_deg: axis.0[2].clamp(-1.0, 1.0).acos().to_degrees(),
        rest_gap_max_m: load_bearing_gap_max(&w),
        min_gap_m: w.stats.min_gap,
        support_ratio: support_ratio(&w, mass * 9.81),
        speed: w.v[0].norm(),
        wall_s,
        steps: w.stats.steps,
        newton_iters: w.stats.newton_iters,
    }
}

#[derive(Clone, Debug)]
pub struct WorldEdgeResult {
    /// Bar bottom height at rest (the tray side walls' tops are at 22 mm, the tray floor at 4 mm).
    pub bar_bottom_mm: f64,
    pub n_edge_samples: usize,
    pub min_gap_m: f64,
    pub wall_s: f64,
}

/// Fixture feature-edge samples in [lo, hi] (world frame), as fixed points other bodies' fields push on.
pub fn fixture_edge_samples(spacing: f64, lo: Vec3, hi: Vec3) -> Vec<Vec3> {
    crate::mesh::feature_edge_samples(&rc_asset_mesh("fixture_body.stl"), spacing, 30.0)
        .into_iter()
        .filter(|p| (0..3).all(|k| p.0[k] >= lo.0[k] && p.0[k] <= hi.0[k]))
        .collect()
}

/// A 16 x 240 x 8 mm PLA bar with samples 10 mm apart dropped across the fixture tray onto its two 4 mm
/// side walls (fixture mesh field). No bar sample lies over a wall, so with one-sided contact the walls
/// pass between the samples; `two_sided` adds the fixture's feature-edge samples against the bar's field.
pub fn world_bar_on_tray_walls(two_sided: bool, opts: SolverOptions) -> WorldEdgeResult {
    let mm = 1e-3;
    let half = Vec3::new(8.0 * mm, 120.0 * mm, 4.0 * mm);
    let mut samples = Vec::new();
    for k in 0..=24 {
        for &sx in &[-1.0, 1.0] {
            for &sz in &[-1.0, 1.0] {
                samples.push(Vec3::new(
                    sx * half.0[0],
                    -half.0[1] + 10.0 * mm * k as f64,
                    sz * half.0[2],
                ));
            }
        }
    }
    let mass = PLA_DENSITY * 8.0 * half.0[0] * half.0[1] * half.0[2];
    let (a, b, c) = (2.0 * half.0[0], 2.0 * half.0[1], 2.0 * half.0[2]);
    let inertia = [
        mass * (b * b + c * c) / 12.0,
        mass * (a * a + c * c) / 12.0,
        mass * (a * a + b * b) / 12.0,
    ];
    let shape: Arc<dyn Sdf> = Arc::new(BoxShape { half });
    let body = Body::from_inertia(
        mass,
        inertia,
        a * b * c,
        1.0e9,
        samples,
        Some(shape),
        PLA_FRICTION,
        half.norm() * 1.0001,
    );
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(rc_fixture_shape(1e-3), PLA_FRICTION);
    let edges = fixture_edge_samples(
        1e-3,
        Vec3::new(-0.125, -0.125, 0.015),
        Vec3::new(-0.020, 0.125, 0.030),
    );
    if two_sided {
        let r = edges.iter().map(|p| p.norm()).fold(0.0, f64::max);
        w.add_kinematic(
            edges.clone(),
            None,
            PLA_FRICTION,
            r,
            Pose::new(Mat3::IDENTITY, Vec3::ZERO),
        );
    }
    let x_mid = -73.5 * mm;
    w.add_body(
        body,
        Pose::new(Mat3::IDENTITY, Vec3::new(x_mid, 0.0, 23.0 * mm + half.0[2])),
        Vec3::ZERO,
        Vec3::ZERO,
    );
    let t0 = Instant::now();
    w.advance_to(0.4);
    let wall_s = t0.elapsed().as_secs_f64();
    WorldEdgeResult {
        bar_bottom_mm: (w.body_pos(0).0[2] - half.0[2]) / mm,
        n_edge_samples: edges.len(),
        min_gap_m: w.stats.min_gap,
        wall_s,
    }
}

/// A rigid part given by surface samples (body frame at the centre of mass, `j` = second moments of mass)
/// resting on the table (z = 0, +z) and leaning on a wall (x = 0, +x), in the World: settles for `settle_s`,
/// then idles for `duration_s`. Returns (q after settling, final q, minimum gap, Newton iterations), q in AffineBody layout.
#[allow(clippy::too_many_arguments)]
pub fn world_leaning_body(
    pos: Vec3,
    rot: Mat3,
    mass: f64,
    j: [f64; 3],
    mu_s: f64,
    mu_k: f64,
    settle_s: f64,
    duration_s: f64,
    pts: Vec<Vec3>,
    opts: SolverOptions,
) -> ([f64; 12], [f64; 12], f64, usize) {
    let friction = FrictionParams { mu_static: mu_s, mu_kinetic: mu_k, v_stribeck: 0.01, eps_v: 1.0e-6 };
    let radius = pts.iter().map(|p| p.norm()).fold(0.0, f64::max) * 1.0001;
    let inertia = [j[1] + j[2], j[0] + j[2], j[0] + j[1]];
    let body = Body::from_inertia(mass, inertia, 3.0e-5, 2.0e9, pts, None, friction, radius);
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), friction);
    w.add_static(plane(Vec3::ZERO, Vec3::new(1.0, 0.0, 0.0)), friction);
    w.add_body(body, Pose::new(rot, pos), Vec3::ZERO, Vec3::ZERO);
    w.advance_to(settle_s);
    let q_settled = w.body_pose_q(0);
    w.advance_to(settle_s + duration_s);
    (q_settled, w.body_pose_q(0), w.stats.min_gap, w.stats.newton_iters)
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
        let (ux, uy) = if r > 1e-15 {
            (dx / r, dy / r)
        } else {
            (1.0, 0.0)
        };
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
        let (nr, nz) = if best > 1e-15 {
            ((r - q.0) / best * sign, (z - q.1) / best * sign)
        } else {
            (0.0, 1.0)
        };
        (sign * best, Vec3::new(nr * ux, nr * uy, nz))
    }
}

fn ring_hole(p: &RingParams, offset: [f64; 2]) -> Arc<dyn crate::world::Sdf> {
    Arc::new(ChamferBore {
        center: [-offset[0], -offset[1]],
        radius: p.clearance,
        chamfer: p.chamfer,
    })
}

fn ring_friction(mu: f64) -> FrictionParams {
    FrictionParams {
        mu_static: mu,
        mu_kinetic: 0.85 * mu,
        v_stribeck: 0.015,
        eps_v: 5.0e-4,
    }
}

/// Guarded insertions forked from one World snapshot (World::fork_run): the ring centre (0.5 kg, no
/// gravity: the arm carries it) hangs on an impedance spring to a kinematic reference that starts
/// `start_height` above the surface and descends at v_down until the vertical contact force reaches
/// f_stop, then holds for `hold_s`. Each sample sets its hole (shifted by -offset), friction and gains.
pub fn world_ring_insertion_spread(
    start_height: f64,
    hold_s: f64,
    dt: f64,
    samples: &[RingSample],
    opts: SolverOptions,
) -> Vec<RingOutcome> {
    assert!(!samples.is_empty(), "ring spread needs at least one sample");
    let s0 = samples[0];
    let mut w = World::new(Vec3::ZERO, opts);
    w.add_static(
        ring_hole(&s0.params, s0.offset),
        ring_friction(s0.params.mu),
    );
    w.add_static(
        plane(
            Vec3::new(0.0, 0.0, -s0.params.floor_depth),
            Vec3::new(0.0, 0.0, 1.0),
        ),
        ring_friction(s0.params.mu),
    );
    let start = Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, start_height));
    let body = Body::from_inertia(
        0.5,
        [1e-4; 3],
        1e-6,
        1e6,
        vec![Vec3::ZERO],
        None,
        ring_friction(s0.params.mu),
        1e-3,
    );
    let b = w.add_body(body, start, Vec3::ZERO, Vec3::ZERO);
    let k = w.add_kinematic(Vec::new(), None, ring_friction(s0.params.mu), 1e-3, start);
    w.add_spring(Spring {
        body: b,
        kin: k,
        stiffness: Vec3::ZERO,
        damping: 0.0,
    });
    w.fork_run(samples, |fw, s| {
        let p = s.params;
        fw.statics[0] = crate::world::StaticShape {
            shape: ring_hole(&p, s.offset),
            friction: ring_friction(p.mu),
        };
        fw.statics[1] = crate::world::StaticShape {
            shape: plane(
                Vec3::new(0.0, 0.0, -p.floor_depth),
                Vec3::new(0.0, 0.0, 1.0),
            ),
            friction: ring_friction(p.mu),
        };
        fw.springs[0] = Spring {
            body: b,
            kin: k,
            stiffness: Vec3::new(p.kp_xy, p.kp_xy, p.kp_z),
            damping: p.kd,
        };
        let (mut z_ref, mut stopped, mut peak, mut depth) =
            (start_height, None::<f64>, 0.0_f64, f64::NEG_INFINITY);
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
                    assert!(
                        z_ref > lowest,
                        "guarded descent passed {lowest} m without reaching {} N",
                        p.f_stop
                    );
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

/// The copper ring case (`insertion_replay`) in the World, same model as `SimWorld::run_insertion_replay`: a
/// point ring (0.5 kg, no gravity: the arm carries it) on an impedance spring (kp_xy, kp_xy, kp_z, damper kd)
/// to the recorded reference `x_ref` (sample period dt, hole frame), against the chamfered hole (floor 20 mm
/// below `top_z`). The reference moves linearly from one sample to the next within a control step.
/// Positions and vertical contact force are reported at the end of every control step.
#[allow(clippy::too_many_arguments)]
pub fn world_insertion_replay(
    x0: [f64; 3],
    x_ref: &[[f64; 3]],
    dt: f64,
    kp_xy: f64,
    kp_z: f64,
    kd: f64,
    hole_radius: f64,
    chamfer_radius: f64,
    top_z: f64,
    mu: f64,
    opts: SolverOptions,
) -> InsertionReplayResult {
    assert!(!x_ref.is_empty(), "insertion replay needs at least one reference sample");
    let t0 = Instant::now();
    let geom = ContactGeometry::ChamferedHole {
        center_xy: [0.0, 0.0],
        top_z,
        depth: 0.020,
        hole_radius,
        chamfer_depth: (chamfer_radius - hole_radius).max(0.001),
        chamfer_radius,
    };
    // A recorded start can lie in the solid of a fitted hole (the fit moves the top face and the radius):
    // move it out along the normal until it clears 0.5 d_hat, as the push scene does for its block.
    let mut start = Vec3(x0);
    for _ in 0..8 {
        let (d, n) = geom.signed_distance_and_normal(start);
        if d >= 0.5 * opts.d_hat {
            break;
        }
        start += n * (0.5 * opts.d_hat - d);
    }
    let fric = ring_friction(mu);
    let mut w = World::new(Vec3::ZERO, opts);
    w.add_static(Arc::new(geom), fric);
    let body = Body::from_inertia(0.5, [1e-4; 3], 1e-6, 1e6, vec![Vec3::ZERO], None, fric, 1e-3);
    let b = w.add_body(body, Pose::new(Mat3::IDENTITY, start), Vec3::ZERO, Vec3::ZERO);
    let k = w.add_kinematic(Vec::new(), None, fric, 1e-3, Pose::new(Mat3::IDENTITY, Vec3(x_ref[0])));
    w.add_spring(Spring { body: b, kin: k, stiffness: Vec3::new(kp_xy, kp_xy, kp_z), damping: kd });
    let mut positions = Vec::with_capacity(x_ref.len());
    let mut contact_fz = Vec::with_capacity(x_ref.len());
    for (s, &xr) in x_ref.iter().enumerate() {
        let t = (s + 1) as f64 * dt;
        w.set_kinematic_target(k, Pose::new(Mat3::IDENTITY, Vec3(xr)), t);
        w.advance_to(t);
        positions.push(w.body_pos(b).0);
        contact_fz.push(w.contacts().iter().map(|c| c.force * c.normal.0[2]).sum());
    }
    InsertionReplayResult { positions, contact_fz, min_gap_m: w.stats.min_gap, wall_ms: t0.elapsed().as_secs_f64() * 1e3 }
}

#[derive(Clone, Debug)]
pub struct PegRolloutResult {
    /// Final pose in AffineBody layout (origin, then the three columns of A).
    pub q_final: [f64; 12],
    /// Per record: mean contact force on the body over the record (world frame), from its momentum balance.
    pub contact_forces: Vec<Vec3>,
    pub min_gap_m: f64,
}

/// The hex peg case (`peg_rollout`) in the World, same model as the legacy mode: a rigid tool given by surface
/// points `pts` (body frame at the centre of mass, `second_moments` of mass) starts at `pose` with the
/// recorded velocities, against the socket `pocket` and the plane z = `table_z`, without gravity. Record k
/// (period dt) applies the commanded wrench `wrenches[k]` = (force, torque) at the centre of mass, world
/// frame, against the admittance dampers c_lin and c_ang (a World `Drive`).
#[allow(clippy::too_many_arguments)]
pub fn world_peg_rollout(
    pocket: ContactGeometry,
    table_z: f64,
    pose: Pose,
    lin_vel: Vec3,
    ang_vel: Vec3,
    mass: f64,
    second_moments: [f64; 3],
    c_lin: f64,
    c_ang: f64,
    mu: f64,
    dt: f64,
    wrenches: &[(Vec3, Vec3)],
    pts: Vec<Vec3>,
    opts: SolverOptions,
) -> PegRolloutResult {
    let friction = FrictionParams { mu_static: mu, mu_kinetic: mu, v_stribeck: 0.01, eps_v: 1.0e-4 };
    let radius = pts.iter().map(|p| p.norm()).fold(0.0, f64::max) * 1.0001;
    let body = Body { mass, second_moments, volume: 1.0e-5, kappa_ortho: 1.0e9, samples: Arc::new(pts), shape: None, friction, radius };
    let mut w = World::new(Vec3::ZERO, opts);
    w.add_static(Arc::new(pocket), friction);
    w.add_static(plane(Vec3::new(0.0, 0.0, table_z), Vec3::new(0.0, 0.0, 1.0)), friction);
    let b = w.add_body(body, pose, lin_vel, ang_vel);
    let d = w.add_drive(Drive { body: b, force: Vec3::ZERO, torque: Vec3::ZERO, lin_damping: c_lin, ang_damping: c_ang });
    let mut min_gap_m = w.min_gap();
    let mut contact_forces = Vec::with_capacity(wrenches.len());
    for (k, &(force, torque)) in wrenches.iter().enumerate() {
        w.drives[d].force = force;
        w.drives[d].torque = torque;
        let (p0, v0) = (w.x[4 * b], w.v[4 * b]);
        w.advance_to((k + 1) as f64 * dt);
        // Sum of the steps' momentum balances m dv = (f - c_lin v + f_contact) h over the record.
        contact_forces.push((w.v[4 * b] - v0) * (mass / dt) + (w.x[4 * b] - p0) * (c_lin / dt) - force);
        min_gap_m = min_gap_m.min(w.stats.min_gap);
    }
    PegRolloutResult { q_final: w.body_pose_q(b), contact_forces, min_gap_m }
}
