//! Real part geometry: OBJ / binary STL loading, exact point-triangle and edge-edge distances with
//! gradients, exact signed distance to closed meshes (BVH + angle-weighted pseudo-normals), a sparse
//! narrow-band grid for fast far-field culling, adaptive surface sampling, and body-vs-body contact.

use std::path::Path;

use crate::math::{Mat3, Vec3};

#[derive(Clone, Debug)]
pub struct TriMesh {
    pub verts: Vec<Vec3>,
    pub tris: Vec<[usize; 3]>,
}

impl TriMesh {
    pub fn load_obj(_path: &Path) -> Result<Self, String> {
        todo!()
    }
    pub fn load_stl(_path: &Path) -> Result<Self, String> {
        todo!()
    }
}

/// Closest feature of a triangle (a, b, c): vertex k, edge k (from vertex k to k+1 mod 3), or interior.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TriFeature {
    Vertex(usize),
    Edge(usize),
    Face,
}

/// Barycentric coordinates of the point of triangle (a, b, c) closest to p, and the feature it lies on
/// (Ericson, Real-Time Collision Detection, 5.1.5). Panics on a zero-area triangle in the face region.
pub fn closest_point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> ([f64; 3], TriFeature) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return ([1.0, 0.0, 0.0], TriFeature::Vertex(0));
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return ([0.0, 1.0, 0.0], TriFeature::Vertex(1));
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([1.0 - v, v, 0.0], TriFeature::Edge(0));
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return ([0.0, 0.0, 1.0], TriFeature::Vertex(2));
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([1.0 - w, 0.0, w], TriFeature::Edge(2));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([0.0, 1.0 - w, w], TriFeature::Edge(1));
    }
    let sum = va + vb + vc;
    assert!(sum > 0.0, "closest_point_triangle: degenerate triangle {a:?} {b:?} {c:?}");
    let v = vb / sum;
    let w = vc / sum;
    ([1.0 - v - w, v, w], TriFeature::Face)
}

/// Squared point-triangle distance and its gradient wrt (p, a, b, c). By Danskin's theorem the gradient
/// of the minimum over the triangle is the gradient at the minimiser: 2 r for p and -2 w_k r for vertex k,
/// with r = p - closest point. This is what an IPC barrier b(d^2) needs; it is exact wherever the closest
/// point is unique.
pub fn point_triangle_dist2_grad(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f64, [Vec3; 4]) {
    let (w, _) = closest_point_triangle(p, a, b, c);
    let r = p - (a * w[0] + b * w[1] + c * w[2]);
    (r.norm_sq(), [r * 2.0, r * (-2.0 * w[0]), r * (-2.0 * w[1]), r * (-2.0 * w[2])])
}

/// Closest parameters (s, t) in [0, 1]^2 between segments a0-a1 and b0-b1 (Ericson 5.1.9).
pub fn closest_params_segment_segment(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> (f64, f64) {
    let d1 = a1 - a0;
    let d2 = b1 - b0;
    let r = a0 - b0;
    let aa = d1.norm_sq();
    let ee = d2.norm_sq();
    let ff = d2.dot(r);
    assert!(aa > 0.0 && ee > 0.0, "closest_params_segment_segment: zero-length segment");
    let cc = d1.dot(r);
    let bb = d1.dot(d2);
    let denom = aa * ee - bb * bb;
    let mut s = if denom > 1e-14 * aa * ee { ((bb * ff - cc * ee) / denom).clamp(0.0, 1.0) } else { 0.0 };
    let mut t = (bb * s + ff) / ee;
    if t < 0.0 {
        t = 0.0;
        s = (-cc / aa).clamp(0.0, 1.0);
    } else if t > 1.0 {
        t = 1.0;
        s = ((bb - cc) / aa).clamp(0.0, 1.0);
    }
    (s, t)
}

/// Squared segment-segment distance and its gradient wrt (a0, a1, b0, b1), from the minimiser (Danskin).
/// Exact wherever the closest pair is unique (not for exactly parallel overlapping segments, which IPC
/// handles with its edge mollifier).
pub fn edge_edge_dist2_grad(a0: Vec3, a1: Vec3, b0: Vec3, b1: Vec3) -> (f64, [Vec3; 4]) {
    let (s, t) = closest_params_segment_segment(a0, a1, b0, b1);
    let r = (a0 + (a1 - a0) * s) - (b0 + (b1 - b0) * t);
    (
        r.norm_sq(),
        [r * (2.0 * (1.0 - s)), r * (2.0 * s), r * (-2.0 * (1.0 - t)), r * (-2.0 * t)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
        }
        fn vec(&mut self, s: f64) -> Vec3 {
            Vec3::new(s * (2.0 * self.next() - 1.0), s * (2.0 * self.next() - 1.0), s * (2.0 * self.next() - 1.0))
        }
    }

    fn fd_grad4(f: &dyn Fn([Vec3; 4]) -> f64, x: [Vec3; 4]) -> [Vec3; 4] {
        let eps = 1e-7;
        let mut g = [Vec3::ZERO; 4];
        for i in 0..4 {
            for k in 0..3 {
                let mut xp = x;
                let mut xm = x;
                xp[i].0[k] += eps;
                xm[i].0[k] -= eps;
                g[i].0[k] = (f(xp) - f(xm)) / (2.0 * eps);
            }
        }
        g
    }

    /// Exact primitives vs brute-force minimisation over a dense parameter grid, and gradients vs central
    /// finite differences, on random configurations (point-triangle, then edge-edge).
    #[test]
    fn primitives_match_brute_force_and_finite_differences() {
        let mut rng = Lcg(7);
        let n = 120;
        for case in 0..400 {
            let x = [rng.vec(1.0), rng.vec(1.0), rng.vec(1.0), rng.vec(1.0)];
            let edge_edge = case % 2 == 1;
            let f = |y: [Vec3; 4]| {
                if edge_edge {
                    edge_edge_dist2_grad(y[0], y[1], y[2], y[3]).0
                } else {
                    point_triangle_dist2_grad(y[0], y[1], y[2], y[3]).0
                }
            };
            let (d2, g) = if edge_edge {
                edge_edge_dist2_grad(x[0], x[1], x[2], x[3])
            } else {
                point_triangle_dist2_grad(x[0], x[1], x[2], x[3])
            };
            let mut brute = f64::INFINITY;
            for i in 0..=n {
                for j in 0..=n {
                    let (s, t) = (i as f64 / n as f64, j as f64 / n as f64);
                    let q = if edge_edge {
                        (x[0] + (x[1] - x[0]) * s) - (x[2] + (x[3] - x[2]) * t)
                    } else {
                        if s + t > 1.0 {
                            continue;
                        }
                        x[0] - (x[1] + (x[2] - x[1]) * s + (x[3] - x[1]) * t)
                    };
                    brute = brute.min(q.norm_sq());
                }
            }
            let (d, b) = (d2.sqrt(), brute.sqrt());
            assert!(d <= b + 1e-12, "case {case}: exact {d} above brute force {b}");
            assert!(b - d < 0.03, "case {case}: exact {d} far below brute force {b}");
            let gfd = fd_grad4(&f, x);
            for i in 0..4 {
                let err = (g[i] - gfd[i]).norm();
                assert!(err < 1e-5 * (1.0 + g[i].norm()), "case {case} grad {i}: {:?} vs fd {:?}", g[i], gfd[i]);
            }
        }
    }
}
