//! Affine body coordinates q = (p, a_1, a_2, a_3): origin, then the three columns of the affine matrix A.

use crate::math::{project_sym_psd_rel, Mat3, Vec3};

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
    let h9_psd = project_sym_psd_rel(&h9, 0.0);
    let mut h12 = [[0.0; 12]; 12];
    for i in 0..9 {
        for j in 0..9 {
            h12[3 + i][3 + j] = h9_psd[i][j];
        }
    }
    (energy, grad, h12)
}
