use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vec3(pub [f64; 3]);

impl Vec3 {
    pub const ZERO: Self = Self([0.0, 0.0, 0.0]);

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self([x, y, z])
    }

    #[inline]
    pub fn dot(self, o: Self) -> f64 {
        self.0[0] * o.0[0] + self.0[1] * o.0[1] + self.0[2] * o.0[2]
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self([
            self.0[1] * o.0[2] - self.0[2] * o.0[1],
            self.0[2] * o.0[0] - self.0[0] * o.0[2],
            self.0[0] * o.0[1] - self.0[1] * o.0[0],
        ])
    }

    #[inline]
    pub fn norm_sq(self) -> f64 {
        self.dot(self)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sq().sqrt()
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let n = self.norm();
        if n > 1e-15 {
            self * (1.0 / n)
        } else {
            Self::ZERO
        }
    }
}

impl Add for Vec3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        Self([self.0[0] + o.0[0], self.0[1] + o.0[1], self.0[2] + o.0[2]])
    }
}

impl AddAssign for Vec3 {
    #[inline]
    fn add_assign(&mut self, o: Self) {
        self.0[0] += o.0[0];
        self.0[1] += o.0[1];
        self.0[2] += o.0[2];
    }
}

impl Sub for Vec3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self([self.0[0] - o.0[0], self.0[1] - o.0[1], self.0[2] - o.0[2]])
    }
}

impl SubAssign for Vec3 {
    #[inline]
    fn sub_assign(&mut self, o: Self) {
        self.0[0] -= o.0[0];
        self.0[1] -= o.0[1];
        self.0[2] -= o.0[2];
    }
}

impl Neg for Vec3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2]])
    }
}

impl Mul<f64> for Vec3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        Self([self.0[0] * s, self.0[1] * s, self.0[2] * s])
    }
}

impl Mul<Vec3> for f64 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        v * self
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Mat3(pub [[f64; 3]; 3]);

impl Mat3 {
    pub const ZERO: Self = Self([[0.0; 3]; 3]);
    pub const IDENTITY: Self = Self([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);

    #[inline]
    pub fn from_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Self {
        Self([
            [c0.0[0], c1.0[0], c2.0[0]],
            [c0.0[1], c1.0[1], c2.0[1]],
            [c0.0[2], c1.0[2], c2.0[2]],
        ])
    }

    #[inline]
    pub fn col(self, j: usize) -> Vec3 {
        Vec3([self.0[0][j], self.0[1][j], self.0[2][j]])
    }

    #[inline]
    pub fn transpose(self) -> Self {
        Self([
            [self.0[0][0], self.0[1][0], self.0[2][0]],
            [self.0[0][1], self.0[1][1], self.0[2][1]],
            [self.0[0][2], self.0[1][2], self.0[2][2]],
        ])
    }

    #[inline]
    pub fn mul_vec(self, v: Vec3) -> Vec3 {
        Vec3([
            self.0[0][0] * v.0[0] + self.0[0][1] * v.0[1] + self.0[0][2] * v.0[2],
            self.0[1][0] * v.0[0] + self.0[1][1] * v.0[1] + self.0[1][2] * v.0[2],
            self.0[2][0] * v.0[0] + self.0[2][1] * v.0[1] + self.0[2][2] * v.0[2],
        ])
    }

    #[inline]
    pub fn mul_mat(self, o: Self) -> Self {
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] =
                    self.0[i][0] * o.0[0][j] + self.0[i][1] * o.0[1][j] + self.0[i][2] * o.0[2][j];
            }
        }
        Self(r)
    }

    #[inline]
    pub fn det(self) -> f64 {
        self.col(0).dot(self.col(1).cross(self.col(2)))
    }

    #[inline]
    pub fn cofactor(self) -> Self {
        let c0 = self.col(1).cross(self.col(2));
        let c1 = self.col(2).cross(self.col(0));
        let c2 = self.col(0).cross(self.col(1));
        Self::from_cols(c0, c1, c2)
    }

    #[inline]
    pub fn inv(self) -> Self {
        let cof = self.cofactor();
        let d = self.det();
        cof.transpose() * (1.0 / d)
    }

    #[inline]
    pub fn frobenius_sq(self) -> f64 {
        let mut s = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                s += self.0[i][j] * self.0[i][j];
            }
        }
        s
    }

    #[inline]
    pub fn ddot(self, o: Self) -> f64 {
        let mut s = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                s += self.0[i][j] * o.0[i][j];
            }
        }
        s
    }

    #[inline]
    pub fn outer(a: Vec3, b: Vec3) -> Self {
        Self([
            [a.0[0] * b.0[0], a.0[0] * b.0[1], a.0[0] * b.0[2]],
            [a.0[1] * b.0[0], a.0[1] * b.0[1], a.0[1] * b.0[2]],
            [a.0[2] * b.0[0], a.0[2] * b.0[1], a.0[2] * b.0[2]],
        ])
    }

    #[inline]
    pub fn rot_x(a: f64) -> Self {
        let (s, c) = a.sin_cos();
        Self([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    }

    #[inline]
    pub fn rot_y(a: f64) -> Self {
        let (s, c) = a.sin_cos();
        Self([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    }

    #[inline]
    pub fn rot_z(a: f64) -> Self {
        let (s, c) = a.sin_cos();
        Self([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    }

    pub fn add_scaled(&mut self, o: Self, s: f64) {
        for i in 0..3 {
            for j in 0..3 {
                self.0[i][j] += o.0[i][j] * s;
            }
        }
    }
}

impl Add for Mat3 {
    type Output = Self;
    #[inline]
    fn add(self, o: Self) -> Self {
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.0[i][j] + o.0[i][j];
            }
        }
        Self(r)
    }
}

impl Sub for Mat3 {
    type Output = Self;
    #[inline]
    fn sub(self, o: Self) -> Self {
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.0[i][j] - o.0[i][j];
            }
        }
        Self(r)
    }
}

impl Mul<f64> for Mat3 {
    type Output = Self;
    #[inline]
    fn mul(self, s: f64) -> Self {
        let mut r = [[0.0; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = self.0[i][j] * s;
            }
        }
        Self(r)
    }
}

/// Exact symmetric eigenvalue projection onto PSD (eigenvalues >= min_eig) via Jacobi sweeps, converged when the
/// largest off-diagonal is below 1e-12 (absolute). Vanilla solvers use this one.
pub fn project_sym_psd<const N: usize>(a: &[[f64; N]; N], min_eig: f64) -> [[f64; N]; N] {
    jacobi_project_psd(a, min_eig, 1e-12, 0.0)
}

/// Same projection, converged when off-diagonals are at round-off relative to the matrix scale (1e-14 of the
/// largest entry), so stiff and soft matrices converge alike. The World solver uses this one.
pub fn project_sym_psd_rel<const N: usize>(a: &[[f64; N]; N], min_eig: f64) -> [[f64; N]; N] {
    jacobi_project_psd(a, min_eig, 0.0, 1e-14)
}

/// Jacobi sweeps stop when max_off < abs_tol or max_off <= rel_tol * scale.
fn jacobi_project_psd<const N: usize>(a: &[[f64; N]; N], min_eig: f64, abs_tol: f64, rel_tol: f64) -> [[f64; N]; N] {
    let mut d = [[0.0; N]; N];
    let mut v = [[0.0; N]; N];
    for i in 0..N {
        v[i][i] = 1.0;
        for j in 0..N {
            d[i][j] = 0.5 * (a[i][j] + a[j][i]);
        }
    }
    let mut scale = 0.0_f64;
    for i in 0..N {
        for j in 0..N {
            scale = scale.max(d[i][j].abs());
        }
    }
    for _ in 0..12 {
        let mut max_off = 0.0_f64;
        for p in 0..N {
            for q in (p + 1)..N {
                let apq = d[p][q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-14 {
                    continue;
                }
                let tau = (d[q][q] - d[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let app = d[p][p];
                let aqq = d[q][q];
                d[p][p] = app - t * apq;
                d[q][q] = aqq + t * apq;
                d[p][q] = 0.0;
                d[q][p] = 0.0;
                for r in 0..N {
                    if r != p && r != q {
                        let arp = d[r][p];
                        let arq = d[r][q];
                        d[r][p] = c * arp - s * arq;
                        d[p][r] = d[r][p];
                        d[r][q] = s * arp + c * arq;
                        d[q][r] = d[r][q];
                    }
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < abs_tol || max_off <= rel_tol * scale {
            break;
        }
    }
    let mut out = [[0.0; N]; N];
    for k in 0..N {
        let lam = d[k][k].max(min_eig);
        for i in 0..N {
            let vik = v[i][k] * lam;
            for j in 0..N {
                out[i][j] += vik * v[j][k];
            }
        }
    }
    out
}

/// Invert a symmetric positive definite 3x3 matrix cleanly (for Block-Jacobi preconditioning).
#[inline]
pub fn invert_spd_3x3(m: Mat3) -> Mat3 {
    let det = m.det();
    if det.abs() > 1e-24 {
        m.inv()
    } else {
        let reg = m + Mat3::IDENTITY * 1e-6;
        reg.inv()
    }
}

impl Mat3 {
    /// Rotation matrix exp([w]x) via Rodrigues' formula.
    pub fn exp_so3(w: Vec3) -> Self {
        let th = w.norm();
        let k = Self([
            [0.0, -w.0[2], w.0[1]],
            [w.0[2], 0.0, -w.0[0]],
            [-w.0[1], w.0[0], 0.0],
        ]);
        let (a, b) = if th < 1e-8 {
            (1.0 - th * th / 6.0, 0.5 - th * th / 24.0)
        } else {
            (th.sin() / th, (1.0 - th.cos()) / (th * th))
        };
        Self::IDENTITY + k * a + k.mul_mat(k) * b
    }

    /// Rotation vector of a rotation matrix (inverse of exp_so3), valid for angles below pi.
    pub fn log_so3(self) -> Vec3 {
        let m = self.0;
        let c = ((m[0][0] + m[1][1] + m[2][2] - 1.0) * 0.5).clamp(-1.0, 1.0);
        let th = c.acos();
        assert!(
            th < std::f64::consts::PI - 1e-6,
            "log_so3: rotation angle {th} too close to pi for a unique log"
        );
        let v = Vec3::new(m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]);
        let s = if th < 1e-8 { 0.5 + th * th / 12.0 } else { th / (2.0 * th.sin()) };
        v * s
    }

    /// Rotation factor R of the polar decomposition M = R S (det M > 0), via Higham's Newton iteration.
    pub fn polar_rotation(self) -> Self {
        assert!(self.det() > 0.0, "polar_rotation: det must be positive, got {}", self.det());
        let mut x = self;
        for _ in 0..30 {
            let next = (x + x.inv().transpose()) * 0.5;
            let diff = (next - x).frobenius_sq();
            x = next;
            if diff < 1e-30 {
                return x;
            }
        }
        panic!("polar_rotation: Newton iteration did not converge");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn so3_exp_log_roundtrip_and_polar() {
        for w in [Vec3::new(0.3, -0.2, 0.9), Vec3::new(1e-10, 0.0, 0.0), Vec3::new(0.0, 2.5, 0.1)] {
            let r = Mat3::exp_so3(w);
            assert!((r.transpose().mul_mat(r) - Mat3::IDENTITY).frobenius_sq() < 1e-24);
            assert!((r.log_so3() - w).norm() < 1e-9);
            let s = Mat3([[1.2, 0.1, 0.0], [0.1, 0.9, 0.05], [0.0, 0.05, 1.1]]);
            assert!((r.mul_mat(s).polar_rotation() - r).frobenius_sq() < 1e-20);
        }
    }
}
