use crate::ipc::{ipc_barrier, ipc_friction_majorized, ContactGeometry, FrictionParams, IpcParams};
use crate::math::{project_sym_psd, Mat3, Vec3};
use crate::solver::solve_dense_spd;

/// Force residual (N) above which a finished Newton loop counts as not converged.
pub const STALL_RESIDUAL_N: f64 = 1.0e-6;

/// 3D Affine Body (12 generalized coordinates: translation p + 3x3 affine matrix A).
/// Any local surface point X maps linearly to world space: x(q) = p + A * X.
/// Maintains persistent elastoplastic friction anchors (return-mapping Coulomb/Stribeck stick-slip)
/// so static contacts exhibit strictly zero viscous creep over arbitrary durations.
#[derive(Clone, Debug)]
pub struct AffineBody {
    pub q: [f64; 12],
    pub q_dot: [f64; 12],
    pub mass: f64,
    pub second_moments: [f64; 3],
    pub volume: f64,
    pub kappa_ortho: f64,
    pub sample_points: Vec<Vec3>,
    /// Constant world-frame force at the origin and torque, applied over each step (default zero).
    pub ext_force: Vec3,
    pub ext_torque: Vec3,
    /// Implicit linear (N s/m) and angular (N m s/rad) velocity damping, e.g. an admittance controller.
    pub lin_damping: f64,
    pub ang_damping: f64,
    pub(crate) anchors: Vec<Option<Vec3>>,
    /// Steps whose Newton loop ended (failed line search or iteration cap) with the force residual still
    /// above `STALL_RESIDUAL_N`, and the largest such residual (N): those steps are not converged.
    pub stalled_steps: u64,
    pub max_stall_residual: f64,
}

impl AffineBody {
    pub fn new(
        pos: Vec3,
        rot: Mat3,
        mass: f64,
        second_moments: [f64; 3],
        volume: f64,
        kappa_ortho: f64,
        sample_points: Vec<Vec3>,
    ) -> Self {
        let mut q = [0.0; 12];
        q[0..3].copy_from_slice(&pos.0);
        for c in 0..3 {
            let col = rot.col(c);
            q[3 + c * 3..6 + c * 3].copy_from_slice(&col.0);
        }
        Self {
            q,
            q_dot: [0.0; 12],
            mass,
            second_moments,
            volume,
            kappa_ortho,
            sample_points,
            ext_force: Vec3::ZERO,
            ext_torque: Vec3::ZERO,
            lin_damping: 0.0,
            ang_damping: 0.0,
            anchors: Vec::new(),
            stalled_steps: 0,
            max_stall_residual: 0.0,
        }
    }

    #[inline]
    pub fn pos(q: &[f64; 12]) -> Vec3 {
        Vec3([q[0], q[1], q[2]])
    }

    #[inline]
    pub fn mat_a(q: &[f64; 12]) -> Mat3 {
        Mat3::from_cols(
            Vec3([q[3], q[4], q[5]]),
            Vec3([q[6], q[7], q[8]]),
            Vec3([q[9], q[10], q[11]]),
        )
    }

    #[inline]
    pub fn world_point(q: &[f64; 12], local: Vec3) -> Vec3 {
        Self::pos(q) + Self::mat_a(q).mul_vec(local)
    }

    /// Block diagonal weights of the 12x12 ABD mass matrix M = diag(m I3, Sx I3, Sy I3, Sz I3), with S the
    /// second moments of mass along the body axes (NOT the moments of inertia: Ix = Sy + Sz).
    #[inline]
    pub fn mass_weights(&self) -> [f64; 4] {
        [
            self.mass,
            self.second_moments[0],
            self.second_moments[1],
            self.second_moments[2],
        ]
    }

    /// Orthogonal elasticity E_ortho(A) = 0.5 * kappa_ortho * V * ||A^T A - I||_F^2.
    fn ortho_energy_grad_hess(&self, q: &[f64; 12]) -> (f64, [f64; 12], [[f64; 12]; 12]) {
        ortho_energy_grad_hess(q, self.kappa_ortho * self.volume, project_sym_psd::<9>)
    }

    /// Compute minimum signed distance across all sample points and geometries.
    pub fn min_clearance(&self, q: &[f64; 12], geoms: &[ContactGeometry]) -> f64 {
        let mut min_d = f64::INFINITY;
        for &lp in &self.sample_points {
            let wp = Self::world_point(q, lp);
            for g in geoms {
                let (d, _) = g.signed_distance_and_normal(wp);
                if d < min_d {
                    min_d = d;
                }
            }
        }
        min_d
    }

    /// One implicit variational ABD + IPC barrier + CCD + Stribeck friction step.
    /// Returns the minimum contact clearance encountered during the step.
    pub fn step_ipc(
        &mut self,
        geoms: &[ContactGeometry],
        ipc: IpcParams,
        friction: FrictionParams,
        gravity: Vec3,
        dt: f64,
        max_newton: usize,
    ) -> f64 {
        let q_prev = self.q;
        let mut q_tilde = [0.0; 12];
        for i in 0..12 {
            q_tilde[i] = q_prev[i] + dt * self.q_dot[i];
        }
        // Apply gravity acceleration to translation predictive pose
        for axis in 0..3 {
            q_tilde[axis] += dt * dt * gravity.0[axis];
        }
        let mw = self.mass_weights();
        let inv_dt2 = 1.0 / (dt * dt);
        // External wrench as a linear potential -Q . q, with the torque's generalized force on A lagged at
        // q_prev: Q_A = 0.5 [tau]x A (Frobenius pairing with dA = [dtheta]x A gives tau . dtheta).
        let a_prev = Self::mat_a(&q_prev);
        let t = self.ext_torque.0;
        let tau_x = Mat3([[0.0, -t[2], t[1]], [t[2], 0.0, -t[0]], [-t[1], t[0], 0.0]]);
        let q_a = tau_x.mul_mat(a_prev) * 0.5;
        let mut q_ext = [0.0; 12];
        q_ext[0..3].copy_from_slice(&self.ext_force.0);
        for c in 0..3 {
            q_ext[3 + c * 3..6 + c * 3].copy_from_slice(&q_a.col(c).0);
        }
        // Implicit damping 0.5 (c/dt) |dp|^2 + 0.5 (c_ang / (2 dt)) |dA|_F^2 (|[w]x A|_F^2 = 2 |w|^2).
        let damp = [
            self.lin_damping / dt,
            0.5 * self.ang_damping / dt,
            0.5 * self.ang_damping / dt,
            0.5 * self.ang_damping / dt,
        ];

        // Ensure persistent elastoplastic anchor table matches sample_points x geoms
        let n_slots = self.sample_points.len() * geoms.len();
        if self.anchors.len() != n_slots {
            self.anchors.resize(n_slots, None);
        }

        // Snapshot lagged normal forces, normals, and persistent stick anchors (elastoplastic Coulomb)
        let mut lagged: Vec<(usize, usize, f64, Vec3, Vec3)> = Vec::new();
        for (pi, &lp) in self.sample_points.iter().enumerate() {
            let wp = Self::world_point(&q_prev, lp);
            for (gi, geom) in geoms.iter().enumerate() {
                let slot = pi * geoms.len() + gi;
                let (d, n) = geom.signed_distance_and_normal(wp);
                if d > 0.0 && d < ipc.d_hat {
                    let (_, db, _) = ipc_barrier(d, ipc.d_hat, ipc.kappa);
                    let lambda_n = -db;
                    if lambda_n > 0.0 {
                        let anchor = *self.anchors[slot].get_or_insert(wp);
                        lagged.push((pi, gi, lambda_n, n, anchor));
                    }
                } else {
                    self.anchors[slot] = None;
                }
            }
        }

        let eval_total = |q: &[f64; 12], need_hess: bool| -> (f64, [f64; 12], [[f64; 12]; 12]) {
            let mut e = 0.0;
            let mut grad = [0.0; 12];
            let mut hess = [[0.0; 12]; 12];

            // 1. Inertia: 0.5 / dt^2 * (q - q_tilde)^T M (q - q_tilde)
            for b in 0..4 {
                let w = mw[b] * inv_dt2;
                for axis in 0..3 {
                    let idx = b * 3 + axis;
                    let diff = q[idx] - q_tilde[idx];
                    let dq = q[idx] - q_prev[idx];
                    e += 0.5 * w * diff * diff + 0.5 * damp[b] * dq * dq - q_ext[idx] * q[idx];
                    grad[idx] += w * diff + damp[b] * dq - q_ext[idx];
                    if need_hess {
                        hess[idx][idx] += w + damp[b];
                    }
                }
            }

            // 2. Orthogonal elasticity
            let (eo, go, ho) = self.ortho_energy_grad_hess(q);
            e += eo;
            for i in 0..12 {
                grad[i] += go[i];
            }
            if need_hess {
                for i in 0..12 {
                    for j in 0..12 {
                        hess[i][j] += ho[i][j];
                    }
                }
            }

            // 3. IPC barrier contact
            for &lp in &self.sample_points {
                let wp = Self::world_point(q, lp);
                let jc = [1.0, lp.0[0], lp.0[1], lp.0[2]];
                for geom in geoms {
                    let (d, n) = geom.signed_distance_and_normal(wp);
                    if d <= 0.0 {
                        return (f64::INFINITY, grad, hess);
                    }
                    if d < ipc.d_hat {
                        let (eb, db, d2b) = ipc_barrier(d, ipc.d_hat, ipc.kappa);
                        e += eb;
                        let gw = n * db;
                        for a in 0..4 {
                            let ca = jc[a];
                            for axis in 0..3 {
                                grad[a * 3 + axis] += ca * gw.0[axis];
                            }
                        }
                        if need_hess {
                            let hw = Mat3::outer(n, n) * d2b.max(0.0);
                            for a in 0..4 {
                                for b in 0..4 {
                                    let cab = jc[a] * jc[b];
                                    for r in 0..3 {
                                        for c in 0..3 {
                                            hess[a * 3 + r][b * 3 + c] += cab * hw.0[r][c];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 4. Elastoplastic Stribeck/Coulomb friction against persistent stick anchors
            for &(pi, _gi, lambda_n, n, anchor) in &lagged {
                let lp = self.sample_points[pi];
                let wp = Self::world_point(q, lp);
                let disp = wp - anchor;
                let u_t = disp - n * disp.dot(n);
                let (ef, gf, hf) = ipc_friction_majorized(u_t, n, lambda_n, dt, friction);
                e += ef;
                let jc = [1.0, lp.0[0], lp.0[1], lp.0[2]];
                for a in 0..4 {
                    let ca = jc[a];
                    for axis in 0..3 {
                        grad[a * 3 + axis] += ca * gf.0[axis];
                    }
                }
                if need_hess {
                    for a in 0..4 {
                        for b in 0..4 {
                            let cab = jc[a] * jc[b];
                            for r in 0..3 {
                                for c in 0..3 {
                                    hess[a * 3 + r][b * 3 + c] += cab * hf.0[r][c];
                                }
                            }
                        }
                    }
                }
            }

            (e, grad, hess)
        };

        let mut q = q_prev;
        let mut min_clearance = self.min_clearance(&q, geoms);

        for _ in 0..max_newton {
            let (e0, grad, hess) = eval_total(&q, true);
            let gnorm: f64 = grad.iter().map(|v| v * v).sum::<f64>().sqrt();
            if gnorm < 1e-8 {
                break;
            }
            let mut h_flat = [0.0; 144];
            let mut neg_g = [0.0; 12];
            for i in 0..12 {
                neg_g[i] = -grad[i];
                for j in 0..12 {
                    h_flat[i * 12 + j] = hess[i][j];
                }
                h_flat[i * 12 + i] += 1e-9;
            }
            let dq = solve_dense_spd(&h_flat, &neg_g, 12);

            // CCD conservative feasibility + Armijo backtracking line-search
            let mut alpha = 1.0;
            let mut accepted = false;
            for _ in 0..24 {
                let mut q_try = [0.0; 12];
                for i in 0..12 {
                    q_try[i] = q[i] + alpha * dq[i];
                }
                let clr = self.min_clearance(&q_try, geoms);
                if clr > 0.0 {
                    let (e_try, _, _) = eval_total(&q_try, false);
                    if e_try.is_finite() && e_try <= e0 + 1e-12 {
                        q = q_try;
                        min_clearance = min_clearance.min(clr);
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }
        let residual: f64 = eval_total(&q, false).1.iter().map(|v| v * v).sum::<f64>().sqrt();
        let stalled = residual > STALL_RESIDUAL_N;

        // Elastoplastic return-mapping update for friction anchors:
        // Use a physical asperity micro-stick floor (5e-8 m) independent of substep dt so
        // finer temporal substeps never degrade static Coulomb equilibrium.
        let eps_u = (friction.eps_v * dt).max(5.0e-8);
        for &(pi, gi, _lambda_n, n, anchor) in &lagged {
            let slot = pi * geoms.len() + gi;
            let wp = Self::world_point(&q, self.sample_points[pi]);
            let disp = wp - anchor;
            let u_t = disp - n * disp.dot(n);
            let r = u_t.norm();
            if r > eps_u {
                // Plastic slip: pull anchor onto the friction cone boundary
                let slip = u_t * (1.0 - eps_u / r);
                self.anchors[slot] = Some(anchor + slip);
            }
        }

        if stalled {
            self.stalled_steps += 1;
            self.max_stall_residual = self.max_stall_residual.max(residual);
        }
        self.q = q;
        for i in 0..12 {
            self.q_dot[i] = (q[i] - q_prev[i]) / dt;
        }
        min_clearance
    }
}

/// Second moments of mass along the principal axes from the principal moments of inertia
/// (Ix = Sy + Sz and cyclic), the weights the affine body mass matrix needs.
pub fn second_moments_from_inertia(inertia: [f64; 3]) -> [f64; 3] {
    let [ix, iy, iz] = inertia;
    let s = [0.5 * (iy + iz - ix), 0.5 * (ix + iz - iy), 0.5 * (ix + iy - iz)];
    assert!(s.iter().all(|&v| v > 0.0), "inertia {inertia:?} violates the triangle inequality");
    s
}

/// Orthogonal elasticity with coeff = kappa_ortho * volume: E_ortho(A) = 0.5 * coeff * ||A^T A - I||_F^2, its gradient
/// and its 9x9 Hessian in A projected to PSD by `project` (vanilla `project_sym_psd`, World `project_sym_psd_rel`).
pub fn ortho_energy_grad_hess(
    q: &[f64; 12],
    coeff: f64,
    project: fn(&[[f64; 9]; 9], f64) -> [[f64; 9]; 9],
) -> (f64, [f64; 12], [[f64; 12]; 12]) {
    let a = AffineBody::mat_a(q);
    let g = a.transpose().mul_mat(a) - Mat3::IDENTITY;
    let energy = 0.5 * coeff * g.frobenius_sq();
    let da = a.mul_mat(g) * (2.0 * coeff);

    let mut grad = [0.0; 12];
    for c in 0..3 {
        let col = da.col(c);
        grad[3 + c * 3..6 + c * 3].copy_from_slice(&col.0);
    }

    // Exact 9x9 Hessian wrt A columns, projected to PSD for guaranteed Newton descent
    let mut h9 = [[0.0; 9]; 9];
    for col_idx in 0..9 {
        let mut da_basis = [[0.0; 3]; 3];
        da_basis[col_idx % 3][col_idx / 3] = 1.0;
        let da_m = Mat3(da_basis);
        let dg = da_m.transpose().mul_mat(a) + a.transpose().mul_mat(da_m);
        let d_grad = (da_m.mul_mat(g) + a.mul_mat(dg)) * (2.0 * coeff);
        for row_idx in 0..9 {
            h9[row_idx][col_idx] = d_grad.0[row_idx % 3][row_idx / 3];
        }
    }
    let h9_psd = project(&h9, 0.0);
    let mut h12 = [[0.0; 12]; 12];
    for i in 0..9 {
        for j in 0..9 {
            h12[3 + i][3 + j] = h9_psd[i][j];
        }
    }
    (energy, grad, h12)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A free body under a constant torque about a principal axis must spin up at torque / inertia.
    #[test]
    fn torque_spins_body_at_torque_over_inertia() {
        let inertia = [4.0e-5, 4.0e-5, 6.0e-6];
        for (axis, tau) in [(0usize, 1.0e-4), (2usize, 1.0e-5)] {
            let mut body = AffineBody::new(Vec3::ZERO, Mat3::IDENTITY, 0.035, second_moments_from_inertia(inertia), 3.0e-5, 2.0e9, Vec::new());
            body.ext_torque.0[axis] = tau;
            let (dt, steps) = (1.0e-3, 20);
            let ipc = IpcParams { d_hat: 1.0e-4, kappa: 1.0 };
            let fr = FrictionParams { mu_static: 0.0, mu_kinetic: 0.0, v_stribeck: 0.01, eps_v: 1.0e-6 };
            for _ in 0..steps {
                body.step_ipc(&[], ipc, fr, Vec3::ZERO, dt, 20);
            }
            // omega from A_dot = [omega]x A: with a small rotation about `axis`, the off-diagonal rate.
            let (r, c) = [(2, 1), (0, 2), (1, 0)][axis];
            let omega = body.q_dot[3 + c * 3 + r];
            let expected = tau * dt * steps as f64 / inertia[axis];
            assert!((omega - expected).abs() < 0.02 * expected, "axis {axis}: omega {omega} vs {expected}");
        }
    }
}
