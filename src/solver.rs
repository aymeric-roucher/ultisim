use crate::math::{invert_spd_3x3, Mat3, Vec3};

pub struct SolverConfig {
    pub dt: f64,
    pub max_newton_iters: usize,
    pub grad_tol: f64,
}

/// Solve an n x n symmetric positive definite dense linear system via Cholesky (with adaptive diagonal shift).
pub fn solve_dense_spd(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut shift = 0.0;
    let mut l = vec![0.0; n * n];
    for attempt in 0..8 {
        l.fill(0.0);
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                if i == j {
                    sum += shift;
                }
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if sum <= 1e-15 {
                        ok = false;
                        break;
                    }
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            break;
        }
        shift = if attempt == 0 { 1e-6 } else { shift * 100.0 };
    }

    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * x[k];
        }
        x[i] = s / l[i * n + i];
    }
    x
}

/// Matrix-free Block-Jacobi Preconditioned Conjugate Gradient for 3D nodal systems.
/// Avoids assembling a global dense matrix while achieving fast convergence on stiff FEM + IPC systems.
pub fn solve_block_jacobi_pcg<F>(
    n_nodes: usize,
    pinned: &[bool],
    diag_blocks: &[Mat3],
    rhs: &[Vec3],
    matvec: F,
    tol: f64,
    max_iters: usize,
) -> Vec<Vec3>
where
    F: Fn(&[Vec3], &mut [Vec3]),
{
    let inv_diag: Vec<Mat3> = (0..n_nodes)
        .map(|i| {
            if pinned[i] {
                Mat3::ZERO
            } else {
                invert_spd_3x3(diag_blocks[i])
            }
        })
        .collect();

    let mut x = vec![Vec3::ZERO; n_nodes];
    let mut r: Vec<Vec3> = (0..n_nodes)
        .map(|i| if pinned[i] { Vec3::ZERO } else { rhs[i] })
        .collect();
    let r0_norm: f64 = r.iter().map(|v| v.norm_sq()).sum::<f64>().sqrt();
    if r0_norm < 1e-15 {
        return x;
    }

    let mut z: Vec<Vec3> = (0..n_nodes).map(|i| inv_diag[i].mul_vec(r[i])).collect();
    let mut p = z.clone();
    let mut ap = vec![Vec3::ZERO; n_nodes];
    let mut rz: f64 = r.iter().zip(&z).map(|(ri, zi)| ri.dot(*zi)).sum();

    for _ in 0..max_iters {
        ap.fill(Vec3::ZERO);
        matvec(&p, &mut ap);
        for i in 0..n_nodes {
            if pinned[i] {
                ap[i] = Vec3::ZERO;
            }
        }
        let pap: f64 = p.iter().zip(&ap).map(|(pi, api)| pi.dot(*api)).sum();
        if pap <= 1e-24 {
            break;
        }
        let alpha = rz / pap;
        let mut r_norm_sq = 0.0;
        for i in 0..n_nodes {
            x[i] += p[i] * alpha;
            r[i] -= ap[i] * alpha;
            r_norm_sq += r[i].norm_sq();
        }
        if r_norm_sq.sqrt() <= tol * r0_norm.max(1.0) {
            break;
        }
        let mut rz_new = 0.0;
        for i in 0..n_nodes {
            z[i] = inv_diag[i].mul_vec(r[i]);
            rz_new += r[i].dot(z[i]);
        }
        let beta = rz_new / rz.max(1e-30);
        for i in 0..n_nodes {
            p[i] = z[i] + p[i] * beta;
        }
        rz = rz_new;
    }
    x
}
