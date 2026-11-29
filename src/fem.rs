use crate::math::{project_sym_psd, Mat3, Vec3};

#[derive(Clone, Copy, Debug)]
pub struct Material {
    pub youngs_modulus: f64,
    pub poisson_ratio: f64,
    pub density: f64,
}

impl Material {
    #[inline]
    pub fn lame(&self) -> (f64, f64) {
        let e = self.youngs_modulus;
        let nu = self.poisson_ratio;
        let mu = e / (2.0 * (1.0 + nu));
        let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        (mu, lam)
    }

    /// Coefficients (mu, lambda') of the energy 0.5 mu (|F|^2 - 3) - mu (J - 1) + 0.5 lambda' (J - 1)^2.
    /// Its small-strain limit is mu eps:eps + 0.5 (lambda' - mu) tr(eps)^2, so lambda' = lambda + mu
    /// reproduces the material's Young's modulus and Poisson ratio.
    #[inline]
    pub fn stable_neo_hookean(&self) -> (f64, f64) {
        let (mu, lam) = self.lame();
        (mu, lam + mu)
    }
}

#[derive(Clone, Debug)]
pub struct TetPrecomp {
    pub dm_inv: Mat3,
    pub rest_vol: f64,
}

#[derive(Clone, Debug)]
pub struct FemMesh {
    pub rest_pos: Vec<Vec3>,
    pub pos: Vec<Vec3>,
    pub vel: Vec<Vec3>,
    pub mass: Vec<f64>,
    pub tets: Vec<[usize; 4]>,
    pub precomp: Vec<TetPrecomp>,
    pub pinned: Vec<bool>,
    pub material: Material,
}

impl FemMesh {
    /// Generate a conforming 6-tet-per-cell Freudenthal tetrahedral mesh for a 3D box.
    pub fn box_tet_mesh(origin: Vec3, size: Vec3, divs: [usize; 3], material: Material) -> Self {
        let [nx, ny, nz] = divs;
        let mut rest_pos = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for iz in 0..=nz {
            let z = origin.0[2] + size.0[2] * (iz as f64) / (nz as f64);
            for iy in 0..=ny {
                let y = origin.0[1] + size.0[1] * (iy as f64) / (ny as f64);
                for ix in 0..=nx {
                    let x = origin.0[0] + size.0[0] * (ix as f64) / (nx as f64);
                    rest_pos.push(Vec3::new(x, y, z));
                }
            }
        }
        let idx =
            |ix: usize, iy: usize, iz: usize| -> usize { (iz * (ny + 1) + iy) * (nx + 1) + ix };

        let mut tets = Vec::with_capacity(6 * nx * ny * nz);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let v000 = idx(ix, iy, iz);
                    let v100 = idx(ix + 1, iy, iz);
                    let v010 = idx(ix, iy + 1, iz);
                    let v110 = idx(ix + 1, iy + 1, iz);
                    let v001 = idx(ix, iy, iz + 1);
                    let v101 = idx(ix + 1, iy, iz + 1);
                    let v011 = idx(ix, iy + 1, iz + 1);
                    let v111 = idx(ix + 1, iy + 1, iz + 1);

                    // 6 Kuhn tetrahedra oriented with strictly positive signed volume
                    let cell_tets = [
                        [v000, v100, v110, v111],
                        [v000, v100, v111, v101],
                        [v000, v010, v111, v110],
                        [v000, v010, v011, v111],
                        [v000, v001, v101, v111],
                        [v000, v001, v111, v011],
                    ];
                    for t in cell_tets {
                        let dm = Mat3::from_cols(
                            rest_pos[t[1]] - rest_pos[t[0]],
                            rest_pos[t[2]] - rest_pos[t[0]],
                            rest_pos[t[3]] - rest_pos[t[0]],
                        );
                        debug_assert!(dm.det() > 0.0);
                        tets.push(t);
                    }
                }
            }
        }

        let n = rest_pos.len();
        let mut mass = vec![0.0; n];
        let mut precomp = Vec::with_capacity(tets.len());
        for &t in &tets {
            let dm = Mat3::from_cols(
                rest_pos[t[1]] - rest_pos[t[0]],
                rest_pos[t[2]] - rest_pos[t[0]],
                rest_pos[t[3]] - rest_pos[t[0]],
            );
            let vol = dm.det() / 6.0;
            let m_node = 0.25 * vol * material.density;
            for &vi in &t {
                mass[vi] += m_node;
            }
            precomp.push(TetPrecomp {
                dm_inv: dm.inv(),
                rest_vol: vol,
            });
        }

        Self {
            pos: rest_pos.clone(),
            vel: vec![Vec3::ZERO; n],
            rest_pos,
            mass,
            tets,
            precomp,
            pinned: vec![false; n],
            material,
        }
    }

    pub fn min_signed_volume(&self) -> f64 {
        let mut min_v = f64::INFINITY;
        for &t in &self.tets {
            let ds = Mat3::from_cols(
                self.pos[t[1]] - self.pos[t[0]],
                self.pos[t[2]] - self.pos[t[0]],
                self.pos[t[3]] - self.pos[t[0]],
            );
            min_v = min_v.min(ds.det() / 6.0);
        }
        min_v
    }

    /// Evaluate Stable Neo-Hookean elastic energy and exact nodal gradient for a position vector.
    pub fn energy_and_grad(&self, x: &[Vec3], grad: &mut [Vec3]) -> f64 {
        let (mu, lam) = self.material.stable_neo_hookean();
        let mut energy = 0.0;
        for (ti, &t) in self.tets.iter().enumerate() {
            let pc = &self.precomp[ti];
            let ds = Mat3::from_cols(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]);
            let f = ds.mul_mat(pc.dm_inv);
            let j = f.det();
            let cof = f.cofactor();
            let psi = 0.5 * mu * (f.frobenius_sq() - 3.0) - mu * (j - 1.0)
                + 0.5 * lam * (j - 1.0) * (j - 1.0);
            energy += pc.rest_vol * psi;

            let p = f * mu + cof * (lam * (j - 1.0) - mu);
            let h = p.mul_mat(pc.dm_inv.transpose()) * pc.rest_vol;
            let g1 = h.col(0);
            let g2 = h.col(1);
            let g3 = h.col(2);
            let g0 = -(g1 + g2 + g3);
            grad[t[0]] += g0;
            grad[t[1]] += g1;
            grad[t[2]] += g2;
            grad[t[3]] += g3;
        }
        energy
    }

    /// Compute the exact 12x12 element Hessian d^2 E_tet / dx^2, optionally projected to PSD (as a 12x12 matrix)
    /// for Newton descent. Vanilla solvers use this one.
    pub fn tet_hessian(&self, x: &[Vec3], ti: usize, project_psd: bool) -> [[f64; 12]; 12] {
        let h12 = self.tet_hessian_impl(x, ti, false);
        if project_psd {
            project_sym_psd(&h12, 0.0)
        } else {
            h12
        }
    }

    /// Element Hessian with dP/dF projected to PSD in F-space (9x9) before mapping to nodes: PSD by construction
    /// and equal to the exact Hessian wherever dP/dF is PSD. The World solver uses this one.
    pub fn tet_hessian_fspace_psd(&self, x: &[Vec3], ti: usize) -> [[f64; 12]; 12] {
        self.tet_hessian_impl(x, ti, true)
    }

    fn tet_hessian_impl(&self, x: &[Vec3], ti: usize, fspace_psd: bool) -> [[f64; 12]; 12] {
        let (mu, lam) = self.material.stable_neo_hookean();
        let t = self.tets[ti];
        let pc = &self.precomp[ti];
        let ds = Mat3::from_cols(x[t[1]] - x[t[0]], x[t[2]] - x[t[0]], x[t[3]] - x[t[0]]);
        let f = ds.mul_mat(pc.dm_inv);
        let j = f.det();
        let cof = f.cofactor();
        let c_cof = lam * (j - 1.0) - mu;
        let f0 = f.col(0);
        let f1 = f.col(1);
        let f2 = f.col(2);

        // Linear map dF/dx_k for each of the 12 local DOFs (4 nodes x 3 coords)
        let dm_inv = pc.dm_inv;
        let mut df_basis = [Mat3::ZERO; 12];
        for a in 0..4 {
            for axis in 0..3 {
                let mut d_ds = [[0.0; 3]; 3];
                if a == 0 {
                    d_ds[axis][0] = -1.0;
                    d_ds[axis][1] = -1.0;
                    d_ds[axis][2] = -1.0;
                } else {
                    d_ds[axis][a - 1] = 1.0;
                }
                df_basis[a * 3 + axis] = Mat3(d_ds).mul_mat(dm_inv);
            }
        }

        let dp_of = |df: Mat3| -> Mat3 {
            let df0 = df.col(0);
            let df1 = df.col(1);
            let df2 = df.col(2);
            let dcof = Mat3::from_cols(
                df1.cross(f2) + f1.cross(df2),
                df2.cross(f0) + f2.cross(df0),
                df0.cross(f1) + f0.cross(df1),
            );
            df * mu + cof * (lam * cof.ddot(df)) + dcof * c_cof
        };

        if fspace_psd {
            // Project the 9x9 dP/dF to PSD (closed form), then map to nodes: H = vol * B^T proj(dP/dF) B.
            // PSD by construction and equal to the exact Hessian wherever dP/dF is already PSD.
            let h9 = snh_dpdf_psd(f, mu, lam);
            let mut b = [[0.0; 9]; 12];
            for k in 0..12 {
                for r in 0..9 {
                    b[k][r] = df_basis[k].0[r % 3][r / 3];
                }
            }
            let mut hb = [[0.0; 9]; 12];
            for k in 0..12 {
                for c in 0..9 {
                    let mut acc = 0.0;
                    for r in 0..9 {
                        acc += b[k][r] * h9[r][c];
                    }
                    hb[k][c] = acc;
                }
            }
            let mut h12 = [[0.0; 12]; 12];
            for k in 0..12 {
                for l in k..12 {
                    let mut acc = 0.0;
                    for c in 0..9 {
                        acc += hb[k][c] * b[l][c];
                    }
                    h12[k][l] = acc * pc.rest_vol;
                    h12[l][k] = h12[k][l];
                }
            }
            return h12;
        }

        let mut h12 = [[0.0; 12]; 12];
        for col in 0..12 {
            let dp = dp_of(df_basis[col]);
            let d_force = dp.mul_mat(dm_inv.transpose()) * pc.rest_vol;
            let dg1 = d_force.col(0);
            let dg2 = d_force.col(1);
            let dg3 = d_force.col(2);
            let dg0 = -(dg1 + dg2 + dg3);
            let dgs = [dg0, dg1, dg2, dg3];
            for a in 0..4 {
                for axis in 0..3 {
                    h12[a * 3 + axis][col] = dgs[a].0[axis];
                }
            }
        }
        h12
    }
}

/// Eigenvalues and eigenvectors (columns of the returned matrix) of a symmetric 3x3 matrix, by Jacobi sweeps.
fn sym_eig3(a: Mat3) -> ([f64; 3], Mat3) {
    let mut d = a.0;
    let mut v = Mat3::IDENTITY.0;
    for _ in 0..30 {
        let off = d[0][1].abs() + d[0][2].abs() + d[1][2].abs();
        if off <= 1e-15 * (d[0][0].abs() + d[1][1].abs() + d[2][2].abs()) {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if d[p][q] == 0.0 {
                continue;
            }
            let tau = (d[q][q] - d[p][p]) / (2.0 * d[p][q]);
            let t = tau.signum() / (tau.abs() + (1.0 + tau * tau).sqrt());
            let c = 1.0 / (1.0 + t * t).sqrt();
            let sn = t * c;
            for k in 0..3 {
                let (dkp, dkq) = (d[k][p], d[k][q]);
                d[k][p] = c * dkp - sn * dkq;
                d[k][q] = sn * dkp + c * dkq;
            }
            for k in 0..3 {
                let (dpk, dqk) = (d[p][k], d[q][k]);
                d[p][k] = c * dpk - sn * dqk;
                d[q][k] = sn * dpk + c * dqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - sn * vkq;
                v[k][q] = sn * vkp + c * vkq;
            }
        }
    }
    ([d[0][0], d[1][1], d[2][2]], Mat3(v))
}

/// Rotation-variant SVD F = U diag(s) V^T with U and V rotations (det +1): the smallest singular value carries
/// the sign of det F. Singular values are sorted in decreasing magnitude.
fn svd3_rotations(f: Mat3) -> (Mat3, [f64; 3], Mat3) {
    let (vals, vecs) = sym_eig3(f.transpose().mul_mat(f));
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]));
    let v0 = vecs.col(order[0]);
    let v1 = vecs.col(order[1]);
    let v2 = v0.cross(v1); // right-handed V
    let s0 = vals[order[0]].max(0.0).sqrt();
    let s1 = vals[order[1]].max(0.0).sqrt();
    let u0 = if s0 > 0.0 { f.mul_vec(v0) * (1.0 / s0) } else { Vec3::new(1.0, 0.0, 0.0) };
    // Gram-Schmidt keeps U orthonormal when singular values are close or tiny.
    let mut u1 = f.mul_vec(v1);
    u1 -= u0 * u0.dot(u1);
    let u1 = if u1.norm() > 1e-12 * s0.max(1e-300) {
        u1.normalized()
    } else {
        let pick = if u0.0[0].abs() < 0.9 { Vec3::new(1.0, 0.0, 0.0) } else { Vec3::new(0.0, 1.0, 0.0) };
        (pick - u0 * u0.dot(pick)).normalized()
    };
    let u2 = u0.cross(u1); // right-handed U
    let s2 = u2.dot(f.mul_vec(v2)); // signed
    (Mat3::from_cols(u0, u1, u2), [s0, s1, s2], Mat3::from_cols(v0, v1, v2))
}

/// Hessian of an isotropic energy of a 3x3 matrix, projected to PSD in closed form (9x9, index row + 3 * column).
/// In the frame of the rotation-variant SVD F = U diag(s) V^T it splits into one 3x3 block on the diagonal
/// entries (`blocks` returns it) and three 2x2 blocks on the off-diagonal pairs, each with a twist and a flip
/// eigenvalue (`blocks` returns them indexed by the pair's third axis); clamping every block's eigenvalues at
/// zero is the exact PSD projection (Smith, de Goes, Kim 2019).
pub fn isotropic_hessian_psd(f: Mat3, blocks: impl Fn([f64; 3]) -> ([[f64; 3]; 3], [f64; 3], [f64; 3])) -> [[f64; 9]; 9] {
    let (u, s, v) = svd3_rotations(f);
    let (a, twist, flip) = blocks(s);
    let mut k = [[0.0; 9]; 9];
    let (ev, evec) = sym_eig3(Mat3(a));
    for i in 0..3 {
        for jx in 0..3 {
            k[i * 4][jx * 4] = (0..3).map(|e| ev[e].max(0.0) * evec.0[i][e] * evec.0[jx][e]).sum();
        }
    }
    for (i, jx, kk) in [(0usize, 1usize, 2usize), (0, 2, 1), (1, 2, 0)] {
        let (tw, fl) = (twist[kk].max(0.0), flip[kk].max(0.0)); // eigenvectors (1, -1) and (1, 1) / sqrt 2
        let (diag, off) = (0.5 * (tw + fl), 0.5 * (fl - tw));
        let (ij, ji) = (i + 3 * jx, jx + 3 * i);
        k[ij][ij] = diag;
        k[ji][ji] = diag;
        k[ij][ji] = off;
        k[ji][ij] = off;
    }
    // Rotate back: R[(r, cc), (i, jx)] = U[r][i] V[cc][jx]; H = R K R^T.
    let mut r = [[0.0; 9]; 9];
    for row in 0..3 {
        for cc in 0..3 {
            for i in 0..3 {
                for jx in 0..3 {
                    r[row + 3 * cc][i + 3 * jx] = u.0[row][i] * v.0[cc][jx];
                }
            }
        }
    }
    let mut rk = [[0.0; 9]; 9];
    for a_i in 0..9 {
        for b_i in 0..9 {
            let mut acc = 0.0;
            for m in 0..9 {
                acc += r[a_i][m] * k[m][b_i];
            }
            rk[a_i][b_i] = acc;
        }
    }
    let mut h = [[0.0; 9]; 9];
    for a_i in 0..9 {
        for b_i in 0..9 {
            let mut acc = 0.0;
            for m in 0..9 {
                acc += rk[a_i][m] * r[b_i][m];
            }
            h[a_i][b_i] = acc;
        }
    }
    h
}

/// dP/dF of the Stable Neo-Hookean energy, projected to PSD: mu I + lam g g^T + c d2J/dF2 with g = dJ/dF and
/// c = lam (J - 1) - mu, whose twist and flip eigenvalues are mu + c s_k and mu - c s_k.
pub fn snh_dpdf_psd(f: Mat3, mu: f64, lam: f64) -> [[f64; 9]; 9] {
    isotropic_hessian_psd(f, |s| {
        let c = lam * (s[0] * s[1] * s[2] - 1.0) - mu;
        let g = [s[1] * s[2], s[0] * s[2], s[0] * s[1]];
        let mut a = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                a[i][j] = lam * g[i] * g[j] + if i == j { mu } else { c * s[3 - i - j] };
            }
        }
        (a, s.map(|sk| mu + c * sk), s.map(|sk| mu - c * sk))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::project_sym_psd_rel;

    /// The closed-form projection must equal the Jacobi eigenvalue projection of the exact dP/dF, for stretched,
    /// compressed, sheared, rotated, nearly degenerate and inverted deformation gradients.
    #[test]
    fn closed_form_psd_projection_matches_eigenvalue_projection() {
        let mat = Material { youngs_modulus: 2.0e6, poisson_ratio: 0.45, density: 1150.0 };
        let (mu, lam) = mat.stable_neo_hookean();
        let mut seed = 12345u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        let mut worst = 0.0_f64;
        for case in 0..2000 {
            let amp = [0.05, 0.3, 1.0, 2.0][case % 4];
            let mut f = Mat3::IDENTITY;
            for r in 0..3 {
                for c in 0..3 {
                    f.0[r][c] += amp * rnd();
                }
            }
            if case % 7 == 0 {
                f = Mat3::rot_x(rnd() * 3.0).mul_mat(f).mul_mat(Mat3::rot_z(rnd() * 3.0));
            }
            if case % 11 == 0 {
                for r in 0..3 {
                    f.0[r][2] = f.0[r][0] * (1.0 + 1e-9 * rnd()); // nearly rank deficient
                }
            }
            let j = f.det();
            let cof = f.cofactor();
            let c_cof = lam * (j - 1.0) - mu;
            let (f0, f1, f2) = (f.col(0), f.col(1), f.col(2));
            let mut h9 = [[0.0; 9]; 9];
            for c in 0..9 {
                let mut e = [[0.0; 3]; 3];
                e[c % 3][c / 3] = 1.0;
                let df = Mat3(e);
                let (d0, d1, d2) = (df.col(0), df.col(1), df.col(2));
                let dcof = Mat3::from_cols(d1.cross(f2) + f1.cross(d2), d2.cross(f0) + f2.cross(d0), d0.cross(f1) + f0.cross(d1));
                let dp = df * mu + cof * (lam * cof.ddot(df)) + dcof * c_cof;
                for r in 0..9 {
                    h9[r][c] = dp.0[r % 3][r / 3];
                }
            }
            let reference = project_sym_psd_rel(&h9, 0.0);
            let closed = snh_dpdf_psd(f, mu, lam);
            let scale = reference.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
            for r in 0..9 {
                for c in 0..9 {
                    worst = worst.max((reference[r][c] - closed[r][c]).abs() / scale);
                }
            }
        }
        assert!(worst < 1e-8, "closed-form projection differs from the eigenvalue projection by {worst:e} (relative)");
    }


    #[test]
    fn projected_hessian_equals_exact_when_psd_and_is_psd_when_inverted() {
        let mat = Material {
            youngs_modulus: 2.0e6,
            poisson_ratio: 0.45,
            density: 1150.0,
        };
        let mesh = FemMesh::box_tet_mesh(Vec3::ZERO, Vec3::new(0.01, 0.01, 0.01), [1, 1, 1], mat);
        // Mild stretch: dP/dF stays PSD, so both Hessians agree.
        let x: Vec<Vec3> = mesh.rest_pos.iter().map(|p| Vec3::new(p.0[0] * 1.02, p.0[1], p.0[2] * 0.99)).collect();
        let exact = mesh.tet_hessian(&x, 0, false);
        let proj = mesh.tet_hessian_fspace_psd(&x, 0);
        let scale = exact.iter().flatten().map(|v| v.abs()).fold(0.0, f64::max);
        for i in 0..12 {
            for j in 0..12 {
                assert!((exact[i][j] - proj[i][j]).abs() < 1e-9 * scale, "({i},{j}) {} vs {}", exact[i][j], proj[i][j]);
            }
        }
        // Inverted element: projected Hessian must be PSD.
        let xi: Vec<Vec3> = mesh.rest_pos.iter().map(|p| Vec3::new(p.0[0], p.0[1], -0.5 * p.0[2])).collect();
        let h = mesh.tet_hessian_fspace_psd(&xi, 0);
        let check = project_sym_psd(&h, f64::NEG_INFINITY);
        let back = project_sym_psd(&h, 0.0);
        for i in 0..12 {
            for j in 0..12 {
                assert!((check[i][j] - back[i][j]).abs() < 1e-6 * scale);
            }
        }
    }

    /// Small uniaxial stretch e with lateral contraction c * e: the stored energy must be 0.5 E e^2 V at
    /// c = nu, and c = nu must be the energy minimum (zero lateral stress), for any Poisson ratio.
    #[test]
    fn small_strain_response_matches_youngs_modulus_and_poisson_ratio() {
        for nu in [0.2, 0.3, 0.45] {
            let mat = Material { youngs_modulus: 2.0e6, poisson_ratio: nu, density: 1150.0 };
            let size = Vec3::new(0.02, 0.01, 0.01);
            let mesh = FemMesh::box_tet_mesh(Vec3::ZERO, size, [2, 1, 1], mat);
            let vol = size.0[0] * size.0[1] * size.0[2];
            let e = 1.0e-4;
            let energy = |c: f64| -> f64 {
                let x: Vec<Vec3> = mesh
                    .rest_pos
                    .iter()
                    .map(|p| Vec3::new(p.0[0] * (1.0 + e), p.0[1] * (1.0 - c * e), p.0[2] * (1.0 - c * e)))
                    .collect();
                let mut g = vec![Vec3::ZERO; x.len()];
                mesh.energy_and_grad(&x, &mut g)
            };
            let w = energy(nu);
            let expected = 0.5 * mat.youngs_modulus * e * e * vol;
            assert!((w - expected).abs() < 0.01 * expected, "nu {nu}: energy {w:e} vs 0.5 E e^2 V = {expected:e}");
            assert!(energy(nu - 0.03) > w && energy(nu + 0.03) > w, "nu {nu}: lateral contraction {nu} is not the energy minimum");
        }
    }
}
