//! Affine body coordinates q = (p, a_1, a_2, a_3): origin, then the three columns of the affine matrix A.

use crate::fem::isotropic_hessian_psd;
use crate::math::{Mat3, Vec3};

#[inline]
pub fn pos(q: &[f64; 12]) -> Vec3 {
    Vec3([q[0], q[1], q[2]])
}

#[inline]
pub fn mat_a(q: &[f64; 12]) -> Mat3 {
    Mat3::from_cols(Vec3([q[3], q[4], q[5]]), Vec3([q[6], q[7], q[8]]), Vec3([q[9], q[10], q[11]]))
}

#[inline]
pub fn world_point(q: &[f64; 12], local: Vec3) -> Vec3 {
    pos(q) + mat_a(q).mul_vec(local)
}

/// Orthogonal elasticity with coeff = kappa_ortho * volume: E_ortho(A) = 0.5 * coeff * ||A^T A - I||_F^2, its gradient
/// and its 9x9 Hessian in A projected to PSD.
pub fn ortho_energy_grad_hess(q: &[f64; 12], coeff: f64) -> (f64, [f64; 12], [[f64; 12]; 12]) {
    let a = mat_a(q);
    let g = a.transpose().mul_mat(a) - Mat3::IDENTITY;
    let energy = 0.5 * coeff * g.frobenius_sq();
    let da = a.mul_mat(g) * (2.0 * coeff);

    let mut grad = [0.0; 12];
    for c in 0..3 {
        let col = da.col(c);
        grad[3 + c * 3..6 + c * 3].copy_from_slice(&col.0);
    }

    // E = 0.5 coeff sum_i (s_i^2 - 1)^2 in the singular values of A: an isotropic energy, projected in closed form.
    let h9_psd = isotropic_hessian_psd(a, |s| {
        let mut d = [[0.0; 3]; 3];
        let (mut twist, mut flip) = ([0.0; 3], [0.0; 3]);
        for (i, j, k) in [(0usize, 1usize, 2usize), (0, 2, 1), (1, 2, 0)] {
            d[k][k] = coeff * (6.0 * s[k] * s[k] - 2.0);
            twist[k] = 2.0 * coeff * (s[i] * s[i] - s[i] * s[j] + s[j] * s[j] - 1.0);
            flip[k] = 2.0 * coeff * (s[i] * s[i] + s[i] * s[j] + s[j] * s[j] - 1.0);
        }
        (d, twist, flip)
    });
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
    use crate::math::project_sym_psd_rel;

    /// The Hessian must equal the eigenvalue projection of the exact one, near and far from a rotation.
    #[test]
    fn ortho_hessian_is_the_psd_projection_of_the_exact_hessian() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for case in 0..500 {
            let mut q = [0.0; 12];
            let rot = Mat3::rot_x(rnd() * 3.0).mul_mat(Mat3::rot_z(rnd() * 3.0));
            for i in 0..9 {
                q[3 + i] = rot.0[i % 3][i / 3] + [1e-6, 0.05, 0.6][case % 3] * rnd();
            }
            // Exact Hessian by central differences of the (exact) gradient.
            let mut h9 = [[0.0; 9]; 9];
            for c in 0..9 {
                let (mut qp, mut qm) = (q, q);
                qp[3 + c] += 1e-6;
                qm[3 + c] -= 1e-6;
                let (gp, gm) = (ortho_energy_grad_hess(&qp, 1.0).1, ortho_energy_grad_hess(&qm, 1.0).1);
                for r in 0..9 {
                    h9[r][c] = (gp[3 + r] - gm[3 + r]) / 2e-6;
                }
            }
            let (reference, h12) = (project_sym_psd_rel(&h9, 0.0), ortho_energy_grad_hess(&q, 1.0).2);
            for i in 0..9 {
                for j in 0..9 {
                    assert!((h12[3 + i][3 + j] - reference[i][j]).abs() < 1e-6 * (1.0 + reference[i][i].abs()), "case {case} ({i},{j})");
                }
            }
        }
    }
}
