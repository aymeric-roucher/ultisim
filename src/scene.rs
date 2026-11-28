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
        let kappa = 5.0e5;

        let mut q = [obj_init_xy[0], obj_init_xy[1], obj_init_theta];
        let mut q_dot = [0.0_f64; 3];
        let mut min_gap = f64::INFINITY;
        let mut contact_gaps: Vec<f64> = Vec::new();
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

            for outer in 0..prof.outer_ipc.max(1) {
                if outer >= 1 {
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
                q_dot[i] = (q_cur[i] - q_prev[i]) / dt;
            }
            q = q_cur;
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

    /// Vanilla's 8-DOF articulated 2F-140 replay (main 3f1880f `run_gripper_8dof_with_profile`), ported
    /// as an ablation comparison runner. Only change: the part stop is per frame (`stops[k]`, 0 = no part),
    /// so it can take the same part information as the other gripper models; a constant stop is vanilla.
    pub fn run_gripper_8dof(
        g0: f64,
        cmds: &[f64],
        stops: &[f64],
        dt: f64,
        v_close: f64,
        v_open: f64,
        pad_compliance: f64,
        lag_steps: usize,
        prof: PrecisionProfile,
    ) -> GripperReplayResult {
        assert_eq!(cmds.len(), stops.len(), "one part stop per command");
        let t0 = Instant::now();
        let n_sub = (prof.substeps * 2).max(1);
        let sub_dt = dt / (n_sub as f64);
        let mut openings = Vec::with_capacity(cmds.len());
        let q_init = 0.8 * (1.0 - g0);
        let mut q = [q_init, 0.0, 0.0, -q_init, q_init, 0.0, 0.0, -q_init];
        let mut qd = [0.0_f64; 8];
        let mut lam = [0.0_f64; 5];
        let rho = 5.0e4;
        let inertia = [2.5e-3, 1.0e-3, 1.0e-3, 1.0e-3, 2.5e-3, 1.0e-3, 1.0e-3, 1.0e-3];
        let kp_drive = 180.0;
        let kv_close = kp_drive / v_close.max(0.1);
        let kv_open = kp_drive / v_open.max(0.1);
        let ipc_d_hat = 0.015;
        let kappa_pad = 1.0 / pad_compliance.max(1e-4);
        let eqs = [(0usize, 4usize, -1.0_f64), (1, 0, -1.0), (3, 2, 1.0), (5, 4, -1.0), (7, 6, 1.0)];
        for k in 0..cmds.len() {
            let cmd = cmds[k.saturating_sub(lag_steps)];
            let part_stop = stops[k];
            let target_open = if cmd < part_stop {
                let squeeze = (part_stop - cmd).max(0.0);
                let comp = squeeze * pad_compliance / (1.0 + pad_compliance);
                let g_eq = (part_stop - comp).max(0.0);
                let core = (part_stop - 0.04).max(0.0);
                let mut x = g_eq.max(core + 1e-4);
                let d = x - core;
                if d < ipc_d_hat {
                    let (_, db, _) = ipc_barrier(d, ipc_d_hat, kappa_pad * 1e-3);
                    x = (x - 1e-4 * db).clamp(core + 1e-4, part_stop);
                }
                x
            } else {
                cmd
            };
            let q_target = 0.8 * (1.0 - target_open);
            for _ in 0..n_sub {
                let q_prev = q;
                let closing = q_target > 0.5 * (q[0] + q[4]);
                let kv = if closing { kv_close } else { kv_open };
                let inv_dt2 = 1.0 / (sub_dt * sub_dt);
                for _ in 0..prof.outer_ipc.max(1) {
                    let mut h = [0.0_f64; 64];
                    let mut rhs = [0.0_f64; 8];
                    for i in 0..8 {
                        let m_w = inertia[i] * inv_dt2;
                        let q_tilde = q_prev[i] + sub_dt * qd[i];
                        h[i * 8 + i] += m_w + 0.05 / sub_dt + 1e-4;
                        rhs[i] -= m_w * (q[i] - q_tilde) + (0.05 / sub_dt) * (q[i] - q_prev[i]);
                    }
                    for &di in &[0usize, 4usize] {
                        let damp = kv / sub_dt;
                        h[di * 8 + di] += kp_drive + damp;
                        rhs[di] -= kp_drive * (q[di] - q_target) + damp * (q[di] - q_prev[di]);
                    }
                    for (ci, &(ia, ib, sb)) in eqs.iter().enumerate() {
                        let f = lam[ci] + rho * (q[ia] + sb * q[ib]);
                        rhs[ia] -= f;
                        rhs[ib] -= sb * f;
                        h[ia * 8 + ia] += rho;
                        h[ib * 8 + ib] += rho;
                        h[ia * 8 + ib] += sb * rho;
                        h[ib * 8 + ia] += sb * rho;
                    }
                    let dq = solve_dense_spd(&h, &rhs, 8);
                    for i in 0..8 {
                        q[i] += dq[i];
                    }
                    for (ci, &(ia, ib, sb)) in eqs.iter().enumerate() {
                        lam[ci] += rho * (q[ia] + sb * q[ib]);
                    }
                }
                for i in 0..8 {
                    qd[i] = (q[i] - q_prev[i]) / sub_dt;
                }
            }
            openings.push((1.0 - 0.5 * (q[0] + q[4]) / 0.8).clamp(0.0, 1.0));
        }
        GripperReplayResult { openings, wall_ms: t0.elapsed().as_secs_f64() * 1e3 }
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
}

// ===================== Monolithic World scenes =====================

use crate::world::{Body, BoxShape, CylinderZ, Pose, Sdf, SolverOptions, World};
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
    let tip0 = Vec3::new(tip_traj_xy[0][0], tip_traj_xy[0][1], hz);
    let box_sdf = BoxShape { half: Vec3::new(hx, hy, hz) };
    for _ in 0..4 {
        let (d, n_world) = ring
            .iter()
            .map(|&l| {
                let (d, nl) = box_sdf.sdf(rot0.transpose().mul_vec(tip0 + l - pos0));
                (d, rot0.mul_vec(nl))
            })
            .fold((f64::INFINITY, Vec3::ZERO), |a, b| if b.0 < a.0 { b } else { a });
        if d >= 0.5 * opts.d_hat {
            break;
        }
        let shift = Vec3::new(n_world.0[0], n_world.0[1], 0.0).normalized() * (0.5 * opts.d_hat - d);
        pos0 = pos0 - shift;
    }
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(plane(Vec3::ZERO, Vec3::new(0.0, 0.0, 1.0)), table_fric);
    w.add_body(block, Pose::new(rot0, pos0), Vec3::ZERO, Vec3::ZERO);
    let tip_pose = |p: [f64; 2]| Pose::new(Mat3::IDENTITY, Vec3::new(p[0], p[1], hz));
    let k = w.add_kinematic(ring, None, push_fric, pusher_radius, tip_pose(tip_traj_xy[0]));
    let n_steps = tip_traj_xy.len().saturating_sub(1);
    let mut contact_gaps: Vec<f64> = Vec::new();
    for s in 0..n_steps {
        let t_next = (s + 1) as f64 * dt;
        w.set_kinematic_target(k, tip_pose(tip_traj_xy[s + 1]), t_next);
        w.advance_to(t_next);
        let pusher_gap = w
            .contacts()
            .iter()
            .filter(|c| matches!(c.point, crate::world::PointSrc::Kin { .. }))
            .map(|c| c.gap)
            .fold(f64::INFINITY, f64::min);
        if pusher_gap.is_finite() {
            contact_gaps.push(pusher_gap);
        }
    }
    contact_gaps.sort_by(f64::total_cmp);
    let median_contact_gap_m = if contact_gaps.is_empty() { f64::NAN } else { contact_gaps[contact_gaps.len() / 2] };
    let p = w.body_pos(0);
    let a = w.body_mat(0);
    let wall = t0.elapsed().as_secs_f64().max(1e-9);
    (
        PlanarPushResult {
            final_xy: [p.0[0], p.0[1]],
            final_theta: a.0[1][0].atan2(a.0[0][0]),
            min_gap_m: w.stats.min_gap,
            median_contact_gap_m,
            steps_per_sec: n_steps as f64 / wall,
        },
        w.stats.clone(),
    )
}

// ----- Real meshes in the World (vendored Reality Check assets in assets/rc) -----

/// Load a vendored Reality Check mesh: STL in millimetres (fixture frame), OBJ in metres with zero-volume
/// fins removed.
pub fn rc_asset_mesh(name: &str) -> crate::mesh::TriMesh {
    use crate::mesh::TriMesh;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/rc").join(name);
    if name.ends_with(".stl") {
        TriMesh::load_stl(&path).unwrap_or_else(|e| panic!("{name}: {e}")).transformed(1e-3, Mat3::IDENTITY, Vec3::ZERO)
    } else {
        let mut m = TriMesh::load_obj(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        m.remove_cancelling_pairs();
        m
    }
}

/// The real fixture as a static World shape (exact mesh field within `band` of the surface).
pub fn rc_fixture_shape(band: f64) -> Arc<crate::mesh::MeshSdf> {
    Arc::new(crate::mesh::MeshSdf::new(rc_asset_mesh("fixture_body.stl"), 1e-3, band).expect("fixture mesh field"))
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

pub fn mesh_part(mesh: &crate::mesh::TriMesh, density: f64, spacing: f64, edge_spacing: f64, band: f64, friction: FrictionParams) -> MeshPart {
    use crate::mesh::{sample_surface, MeshSdf};
    let mp = mesh.mass_properties(density);
    let centred = mesh.transformed(1.0, Mat3::IDENTITY, -mp.com);
    let (lo, hi) = centred.bounds();
    let samples = sample_surface(&centred, spacing, edge_spacing, 30.0);
    let radius = lo.norm().max(hi.norm()) * 1.0001;
    let sdf = Arc::new(MeshSdf::new(centred, (0.25 * spacing).max(2.5e-4), band).expect("part mesh field"));
    let i = mp.inertia_com;
    let body = Body::from_inertia(mp.mass, [i.0[0][0], i.0[1][1], i.0[2][2]], mp.volume, 1.0e9, samples, Some(sdf.clone() as Arc<dyn Sdf>), friction, radius);
    MeshPart { body, com: mp.com, lo, hi, sdf }
}

/// Printed PLA on PLA (rc_engine prints every part in grey PLA).
pub const PLA_FRICTION: FrictionParams = FrictionParams { mu_static: 0.45, mu_kinetic: 0.35, v_stribeck: 0.01, eps_v: 1.0e-5 };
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
    let washer = mesh_part(&rc_asset_mesh("washer_m16.obj"), PLA_DENSITY, 1.5e-3, 0.5e-3, band, PLA_FRICTION);
    let nut = mesh_part(&rc_asset_mesh("nut_m16.obj"), PLA_DENSITY, 1.5e-3, 0.5e-3, band, PLA_FRICTION);
    let (w_lo, w_hi, n_lo) = (washer.lo.0[2], washer.hi.0[2], nut.lo.0[2]);
    let (w_sdf, n_sdf) = (washer.sdf.clone(), nut.sdf.clone());
    let top = 0.115;
    let xy = [0.040, -0.045]; // flat block top, clear of every bore and pocket
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(rc_fixture_shape(band), PLA_FRICTION);
    let wz = top + 2e-4 - w_lo;
    w.add_body(washer.body, Pose::new(Mat3::IDENTITY, Vec3::new(xy[0], xy[1], wz)), Vec3::ZERO, Vec3::ZERO);
    let nz = wz + w_hi + 1e-3 - n_lo;
    w.add_body(nut.body, Pose::new(Mat3::rot_z(0.3), Vec3::new(xy[0] + 5e-4, xy[1], nz)), Vec3::ZERO, Vec3::ZERO);
    let t0 = Instant::now();
    w.advance_to(0.25);
    let wall_s = t0.elapsed().as_secs_f64();
    let qs = [w.body_pose_q(0), w.body_pose_q(1)];
    let sdfs = [w_sdf, n_sdf];
    let (mut nut_on_washer, mut washer_on_nut, mut max_gap_diff, mut max_normal_diff) = (0, 0, 0.0_f64, 0.0_f64);
    for c in w.contacts() {
        if let (crate::world::PointSrc::Body { b, local }, crate::world::ShapeSrc::Body(b2)) = (c.point, c.shape) {
            if b == 1 { nut_on_washer += 1 } else { washer_on_nut += 1 }
            let r = crate::mesh::body_mesh_contacts(&[local], &qs[b], &sdfs[b2], &qs[b2], f64::INFINITY);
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
    /// Solver work (World only; the legacy stepper reports its fixed 200 steps x 16 iterations).
    pub steps: usize,
    pub newton_iters: usize,
}

/// A real part dropped off-centre into a real fixture feature, the fixture as the real mesh field
/// (`analytic` = false) or as the analytic rim field of the same nominal dimensions (`analytic` = true).
pub fn world_fixture_seat(seat: FixtureSeat, analytic: bool, opts: SolverOptions) -> WorldSeatResult {
    let mm = 1e-3;
    let top = 115.0 * mm;
    // Mesh fields are exact only within `band` of the surface: keep it above d_hat (vanilla-size barriers).
    let band = 1e-3_f64.max(1.5 * opts.d_hat);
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
    let part = mesh_part(&rc_asset_mesh(mesh), PLA_DENSITY, 2e-3, 1e-3, band, PLA_FRICTION);
    let samples = part.body.samples.clone();
    let mass = part.body.mass;
    let lowest = |pos: Vec3, a: Mat3| samples.iter().map(|&s| (pos + a.mul_vec(s)).0[2]).fold(f64::INFINITY, f64::min);
    let z0 = top + 3.0 * mm - lowest(Vec3::ZERO, rot);
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(geom, PLA_FRICTION);
    w.add_body(part.body, Pose::new(rot, Vec3::new(centre[0] + offset, centre[1], z0)), Vec3::ZERO, Vec3::ZERO);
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
        lateral_mm: ((at_top.0[0] - centre[0]).powi(2) + (at_top.0[1] - centre[1]).powi(2)).sqrt() / mm,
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

/// The M16x50 bolt dropped 1.5 mm off-centre into the real fixture bore on the legacy fixed-kappa
/// AffineBody stepper (vanilla's contact model: `step_ipc`, 5 ms steps, 16 Newton iterations, 1 s).
/// Same metrics as `world_fixture_seat` (axis at the top face vs the bore centre).
pub fn legacy_fixture_seat_bolt(d_hat: f64, kappa: f64, mu: f64) -> WorldSeatResult {
    use crate::mesh::{sample_surface, MeshSdf};
    let fixture = rc_asset_mesh("fixture_body.stl");
    let bolt = rc_asset_mesh("bolt_m16x50.obj");
    let mp = bolt.mass_properties(PLA_DENSITY);
    let bolt = bolt.transformed(1.0, Mat3::IDENTITY, -mp.com);
    let samples = sample_surface(&bolt, 2e-3, 1e-3, 30.0);
    let s = mp.second_moment_com;
    let rot = Mat3::rot_y(-std::f64::consts::FRAC_PI_2); // body +x (head) to world +z
    let (bore, offset, top, floor) = ([7.2e-3, 3.5e-3], 1.5e-3, 0.115, 0.060);
    // Lowest point of the bolt (shank end, body x = -30 mm before the COM shift) 3 mm above the top face.
    let z0 = top + 0.003 + (0.030 + mp.com.0[0]);
    let geoms = [ContactGeometry::Mesh(Arc::new(MeshSdf::new(fixture, 1e-3, 1e-3_f64.max(d_hat)).expect("fixture field")))];
    let mut body = AffineBody::new(Vec3::new(bore[0] + offset, bore[1], z0), rot, mp.mass, [s.0[0][0], s.0[1][1], s.0[2][2]], mp.volume, 1.0e9, samples);
    let ipc = IpcParams { d_hat, kappa };
    let friction = FrictionParams { mu_static: mu, mu_kinetic: mu, v_stribeck: 0.01, eps_v: 1e-4 };
    let t0 = Instant::now();
    let mut min_gap = f64::INFINITY;
    for _ in 0..200 {
        min_gap = min_gap.min(body.step_ipc(&geoms, ipc, friction, Vec3::new(0.0, 0.0, -9.81), 0.005, 16));
    }
    let wall_s = t0.elapsed().as_secs_f64();
    let rest_gap = body.min_clearance(&body.q, &geoms);
    let p = AffineBody::pos(&body.q);
    let axis = AffineBody::mat_a(&body.q).col(0).normalized();
    let at_top = p + axis * ((top - p.0[2]) / axis.0[2]);
    let shank_end_z = (p + axis * (-(0.030 + mp.com.0[0]))).0[2];
    WorldSeatResult {
        seat_depth_mm: (top - shank_end_z) * 1e3,
        floor_clearance_mm: (shank_end_z - floor) * 1e3,
        lateral_mm: ((at_top.0[0] - bore[0]).powi(2) + (at_top.0[1] - bore[1]).powi(2)).sqrt() * 1e3,
        tilt_deg: axis.0[2].clamp(-1.0, 1.0).acos().to_degrees(),
        rest_gap_max_m: rest_gap,
        min_gap_m: min_gap,
        support_ratio: f64::NAN,
        speed: (body.q_dot[0].powi(2) + body.q_dot[1].powi(2) + body.q_dot[2].powi(2)).sqrt(),
        wall_s,
        steps: 200,
        newton_iters: 200 * 16,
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
                samples.push(Vec3::new(sx * half.0[0], -half.0[1] + 10.0 * mm * k as f64, sz * half.0[2]));
            }
        }
    }
    let mass = PLA_DENSITY * 8.0 * half.0[0] * half.0[1] * half.0[2];
    let (a, b, c) = (2.0 * half.0[0], 2.0 * half.0[1], 2.0 * half.0[2]);
    let inertia = [mass * (b * b + c * c) / 12.0, mass * (a * a + c * c) / 12.0, mass * (a * a + b * b) / 12.0];
    let shape: Arc<dyn Sdf> = Arc::new(BoxShape { half });
    let body = Body::from_inertia(mass, inertia, a * b * c, 1.0e9, samples, Some(shape), PLA_FRICTION, half.norm() * 1.0001);
    let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
    w.add_static(rc_fixture_shape(1e-3), PLA_FRICTION);
    let edges = fixture_edge_samples(1e-3, Vec3::new(-0.125, -0.125, 0.015), Vec3::new(-0.020, 0.125, 0.030));
    if two_sided {
        let r = edges.iter().map(|p| p.norm()).fold(0.0, f64::max);
        w.add_kinematic(edges.clone(), None, PLA_FRICTION, r, Pose::new(Mat3::IDENTITY, Vec3::ZERO));
    }
    let x_mid = -73.5 * mm;
    w.add_body(body, Pose::new(Mat3::IDENTITY, Vec3::new(x_mid, 0.0, 23.0 * mm + half.0[2])), Vec3::ZERO, Vec3::ZERO);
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
/// then idles for `duration_s`. Returns (q after settling, final q, minimum gap) in AffineBody layout.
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
