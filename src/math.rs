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

/// Exact symmetric eigenvalue projection onto PSD (eigenvalues >= min_eig) via Jacobi sweeps.
pub fn project_sym_psd<const N: usize>(a: &[[f64; N]; N], min_eig: f64) -> [[f64; N]; N] {
    let mut d = [[0.0; N]; N];
    let mut v = [[0.0; N]; N];
    for i in 0..N {
        v[i][i] = 1.0;
        for j in 0..N {
            d[i][j] = 0.5 * (a[i][j] + a[j][i]);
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
        if max_off < 1e-12 {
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
