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

/// Strict dense Cholesky solve of an SPD system. Panics if the matrix is not positive definite,
/// so an indefinite Newton Hessian is reported instead of being silently shifted.
pub fn solve_dense_spd_strict(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let l = cholesky_strict(a, n);
    cholesky_solve(&l, b, n)
}

pub fn cholesky_strict(a: &[f64], n: usize) -> Vec<f64> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                assert!(
                    sum > 0.0 && sum.is_finite(),
                    "cholesky: matrix not positive definite at pivot {i} (value {sum:e})"
                );
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    l
}

pub fn cholesky_solve(l: &[f64], b: &[f64], n: usize) -> Vec<f64> {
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

/// Dense LU solve with partial pivoting of a general n x n system. Panics on a singular matrix.
pub fn solve_dense_lu(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut m = a.to_vec();
    let mut x = b.to_vec();
    let scale = m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    for k in 0..n {
        let piv = (k..n).max_by(|&i, &j| m[i * n + k].abs().partial_cmp(&m[j * n + k].abs()).expect("finite")).expect("rows");
        assert!(m[piv * n + k].abs() > 1e-14 * scale, "solve_dense_lu: singular matrix at column {k}");
        if piv != k {
            for c in 0..n {
                m.swap(k * n + c, piv * n + c);
            }
            x.swap(k, piv);
        }
        for i in k + 1..n {
            let f = m[i * n + k] / m[k * n + k];
            if f != 0.0 {
                for c in k..n {
                    m[i * n + c] -= f * m[k * n + c];
                }
                x[i] -= f * x[k];
            }
        }
    }
    for k in (0..n).rev() {
        let mut s = x[k];
        for c in k + 1..n {
            s -= m[k * n + c] * x[c];
        }
        x[k] = s / m[k * n + k];
    }
    x
}

/// Symmetric block-sparse matrix of 3x3 blocks in compressed sparse row form.
/// Assembled from (row block, col block, 3x3) triplets; duplicates are summed.
#[derive(Clone, Debug, Default)]
pub struct BlockCsr {
    pub n_blocks: usize,
    pub row_start: Vec<usize>,
    pub cols: Vec<usize>,
    pub vals: Vec<Mat3>,
}

impl BlockCsr {
    pub fn from_triplets(n_blocks: usize, mut trip: Vec<(usize, usize, Mat3)>) -> Self {
        trip.sort_unstable_by_key(|t| (t.0, t.1));
        let mut row_start = vec![0usize; n_blocks + 1];
        let mut cols: Vec<usize> = Vec::with_capacity(trip.len());
        let mut vals: Vec<Mat3> = Vec::with_capacity(trip.len());
        let mut rows: Vec<usize> = Vec::with_capacity(trip.len());
        for (r, c, m) in trip {
            assert!(r < n_blocks && c < n_blocks, "BlockCsr: block index out of range");
            if let (Some(&lr), Some(&lc)) = (rows.last(), cols.last()) {
                if lr == r && lc == c {
                    let last = vals.last_mut().expect("vals non-empty");
                    *last = *last + m;
                    continue;
                }
            }
            rows.push(r);
            cols.push(c);
            vals.push(m);
        }
        for &r in &rows {
            row_start[r + 1] += 1;
        }
        for i in 0..n_blocks {
            row_start[i + 1] += row_start[i];
        }
        Self {
            n_blocks,
            row_start,
            cols,
            vals,
        }
    }

    pub fn matvec(&self, v: &[Vec3], out: &mut [Vec3]) {
        for i in 0..self.n_blocks {
            let mut acc = Vec3::ZERO;
            for k in self.row_start[i]..self.row_start[i + 1] {
                acc += self.vals[k].mul_vec(v[self.cols[k]]);
            }
            out[i] = acc;
        }
    }

    pub fn block(&self, i: usize, j: usize) -> Mat3 {
        for k in self.row_start[i]..self.row_start[i + 1] {
            if self.cols[k] == j {
                return self.vals[k];
            }
        }
        Mat3::ZERO
    }

    pub fn to_dense(&self) -> Vec<f64> {
        let n = self.n_blocks * 3;
        let mut a = vec![0.0; n * n];
        for i in 0..self.n_blocks {
            for k in self.row_start[i]..self.row_start[i + 1] {
                let j = self.cols[k];
                for r in 0..3 {
                    for c in 0..3 {
                        a[(i * 3 + r) * n + j * 3 + c] += self.vals[k].0[r][c];
                    }
                }
            }
        }
        a
    }
}

/// Group preconditioner: exact inverse of each diagonal group of blocks (a 3x3 node block for
/// Jacobi, or all 4 blocks of an affine body for the body-block preconditioner).
pub struct GroupPrecond {
    groups: Vec<Vec<usize>>,
    chol: Vec<Vec<f64>>,
}

impl GroupPrecond {
    pub fn new(a: &BlockCsr, groups: Vec<Vec<usize>>) -> Self {
        let chol = groups
            .iter()
            .map(|g| {
                let n = g.len() * 3;
                let mut d = vec![0.0; n * n];
                for (gi, &bi) in g.iter().enumerate() {
                    for (gj, &bj) in g.iter().enumerate() {
                        let m = a.block(bi, bj);
                        for r in 0..3 {
                            for c in 0..3 {
                                d[(gi * 3 + r) * n + gj * 3 + c] = m.0[r][c];
                            }
                        }
                    }
                }
                cholesky_strict(&d, n)
            })
            .collect();
        Self { groups, chol }
    }

    pub fn apply(&self, r: &[Vec3], z: &mut [Vec3]) {
        for (g, l) in self.groups.iter().zip(&self.chol) {
            let n = g.len() * 3;
            let mut b = vec![0.0; n];
            for (gi, &bi) in g.iter().enumerate() {
                b[gi * 3..gi * 3 + 3].copy_from_slice(&r[bi].0);
            }
            let x = cholesky_solve(l, &b, n);
            for (gi, &bi) in g.iter().enumerate() {
                z[bi] = Vec3([x[gi * 3], x[gi * 3 + 1], x[gi * 3 + 2]]);
            }
        }
    }
}

/// Preconditioned conjugate gradient on a BlockCsr system. Returns (solution, iterations, converged).
/// Stops when ||r|| <= rel_tol * ||b||.
pub fn pcg_block(
    a: &BlockCsr,
    pre: &GroupPrecond,
    b: &[Vec3],
    rel_tol: f64,
    max_iters: usize,
) -> (Vec<Vec3>, usize, bool) {
    let n = a.n_blocks;
    let dot = |u: &[Vec3], v: &[Vec3]| -> f64 { u.iter().zip(v).map(|(x, y)| x.dot(*y)).sum() };
    let mut x = vec![Vec3::ZERO; n];
    let mut r = b.to_vec();
    let b_norm = dot(b, b).sqrt();
    if b_norm == 0.0 {
        return (x, 0, true);
    }
    let mut z = vec![Vec3::ZERO; n];
    pre.apply(&r, &mut z);
    let mut p = z.clone();
    let mut ap = vec![Vec3::ZERO; n];
    let mut rz = dot(&r, &z);
    for it in 0..max_iters {
        a.matvec(&p, &mut ap);
        let pap = dot(&p, &ap);
        assert!(pap > 0.0, "pcg: matrix not positive definite along search direction (pAp = {pap:e})");
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += p[i] * alpha;
            r[i] -= ap[i] * alpha;
        }
        if dot(&r, &r).sqrt() <= rel_tol * b_norm {
            return (x, it + 1, true);
        }
        pre.apply(&r, &mut z);
        let rz_new = dot(&r, &z);
        let beta = rz_new / rz;
        for i in 0..n {
            p[i] = z[i] + p[i] * beta;
        }
        rz = rz_new;
    }
    (x, max_iters, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg_matches_dense_cholesky_for_both_preconditioners() {
        // 4-block SPD system with off-diagonal coupling
        let mut trip = Vec::new();
        for i in 0..4 {
            trip.push((i, i, Mat3::IDENTITY * (4.0 + i as f64)));
        }
        let c = Mat3([[0.5, 0.1, 0.0], [0.1, 0.3, 0.2], [0.0, 0.2, 0.4]]);
        for &(i, j) in &[(0usize, 1usize), (1, 2), (0, 3)] {
            trip.push((i, j, c));
            trip.push((j, i, c.transpose()));
        }
        let a = BlockCsr::from_triplets(4, trip);
        let b: Vec<Vec3> = (0..4).map(|i| Vec3::new(1.0, -(i as f64), 0.5)).collect();
        let flat_b: Vec<f64> = b.iter().flat_map(|v| v.0).collect();
        let exact = solve_dense_spd_strict(&a.to_dense(), &flat_b, 12);
        for groups in [vec![vec![0], vec![1], vec![2], vec![3]], vec![vec![0, 1, 2, 3]]] {
            let pre = GroupPrecond::new(&a, groups);
            let (x, _, ok) = pcg_block(&a, &pre, &b, 1e-12, 100);
            assert!(ok);
            for i in 0..4 {
                for k in 0..3 {
                    assert!((x[i].0[k] - exact[i * 3 + k]).abs() < 1e-10);
                }
            }
        }
    }
}
