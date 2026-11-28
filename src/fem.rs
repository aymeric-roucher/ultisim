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
        let (mu, lam) = self.material.lame();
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

    /// Compute the exact 12x12 element Hessian d^2 E_tet / dx^2, optionally projected to PSD for Newton descent.
    pub fn tet_hessian(&self, x: &[Vec3], ti: usize, project_psd: bool) -> [[f64; 12]; 12] {
        let (mu, lam) = self.material.lame();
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

        let mut h12 = [[0.0; 12]; 12];
        for col in 0..12 {
            let df = df_basis[col];
            let df0 = df.col(0);
            let df1 = df.col(1);
            let df2 = df.col(2);
            let dcof = Mat3::from_cols(
                df1.cross(f2) + f1.cross(df2),
                df2.cross(f0) + f2.cross(df0),
                df0.cross(f1) + f0.cross(df1),
            );
            let dp = df * mu + cof * (lam * cof.ddot(df)) + dcof * c_cof;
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

        if project_psd {
            project_sym_psd(&h12, 0.0)
        } else {
            h12
        }
    }
}
