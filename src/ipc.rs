use std::sync::Arc;

use crate::math::{Mat3, Vec3};
use crate::mesh::MeshSdf;
use crate::thread::IsoThread;

#[derive(Clone, Copy, Debug)]
pub struct IpcParams {
    pub d_hat: f64,
    pub kappa: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct FrictionParams {
    pub mu_static: f64,
    pub mu_kinetic: f64,
    pub v_stribeck: f64,
    pub eps_v: f64,
}

impl FrictionParams {
    #[inline]
    pub fn mu_at_speed(&self, v_t: f64) -> f64 {
        let ratio = v_t / self.v_stribeck.max(1e-9);
        self.mu_kinetic + (self.mu_static - self.mu_kinetic) * (-ratio * ratio).exp()
    }
}

/// C2-smooth IPC logarithmic barrier b(d) = -(d - d_hat)^2 ln(d / d_hat) for 0 < d < d_hat.
/// Returns (energy, d_energy/dd, d^2_energy/dd^2).
#[inline]
pub fn ipc_barrier(d: f64, d_hat: f64, kappa: f64) -> (f64, f64, f64) {
    if d >= d_hat {
        return (0.0, 0.0, 0.0);
    }
    if d <= 0.0 {
        return (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
    }
    let u = d - d_hat;
    let ln_r = (d / d_hat).ln();
    let e = -u * u * ln_r;
    let de = -2.0 * u * ln_r - (u * u) / d;
    let d2e = -2.0 * ln_r - 4.0 * u / d + (u * u) / (d * d);
    (kappa * e, kappa * de, kappa * d2e)
}

/// IPC C1-smooth tangent friction potential with Stribeck static-to-kinetic transition.
/// Returns (energy, gradient wrt tangential disp u_t, 3x3 SPD Hessian wrt u_t).
#[inline]
pub fn ipc_friction(
    u_t: Vec3,
    normal: Vec3,
    lambda_n: f64,
    dt: f64,
    params: FrictionParams,
) -> (f64, Vec3, Mat3) {
    if lambda_n <= 0.0 {
        return (0.0, Vec3::ZERO, Mat3::ZERO);
    }
    let r = u_t.norm();
    let v_t = r / dt.max(1e-9);
    let mu = params.mu_at_speed(v_t);
    let coeff = mu * lambda_n;
    let eps_u = (params.eps_v * dt).max(1e-12);

    // Tangent projection matrix P_t = I - n n^T
    let pt = Mat3::IDENTITY - Mat3::outer(normal, normal);

    if r <= eps_u {
        let f0 = -r * r * r / (3.0 * eps_u * eps_u) + r * r / eps_u + eps_u / 3.0;
        let f1 = -r / (eps_u * eps_u) + 2.0 / eps_u;
        let g = u_t * (coeff * f1);
        let mut h = pt * (coeff * f1);
        if r > 1e-15 {
            let dir = u_t * (1.0 / r);
            // Exact derivative of f1(r) is -1/eps_u^2; project to PSD so tangential stiffness >= coeff * (2/eps_u - 2r/eps_u^2) >= 0
            let radial_stiff = (coeff * (-r / (eps_u * eps_u))).max(-coeff * f1 + 1e-9);
            h.add_scaled(Mat3::outer(dir, dir), radial_stiff);
        }
        (coeff * f0, g, h)
    } else {
        let dir = u_t * (1.0 / r);
        let f1 = 1.0 / r;
        let g = dir * coeff;
        // Slip tangent Hessian is SPD in the orthogonal tangential direction (P_t - dir dir^T) * (coeff / r)
        let h = (pt - Mat3::outer(dir, dir)) * (coeff * f1);
        (coeff * r, g, h)
    }
}

/// Same friction energy and gradient as `ipc_friction`, with the Hessian of its quadratic majorizer:
/// (coeff * f1(r)) * P_t, where the gradient is (coeff * f1(r)) * u_t. The exact Hessian has zero radial
/// stiffness from r = eps_u outwards, which is exactly where a persistent stick anchor sits after a slip, so a
/// Newton step from there overshoots by many orders of magnitude; the majorizer keeps every step a descent
/// step of bounded length (iteratively reweighted least squares).
#[inline]
pub fn ipc_friction_majorized(u_t: Vec3, normal: Vec3, lambda_n: f64, dt: f64, params: FrictionParams) -> (f64, Vec3, Mat3) {
    let (e, g, _) = ipc_friction(u_t, normal, lambda_n, dt, params);
    if lambda_n <= 0.0 {
        return (e, g, Mat3::ZERO);
    }
    let r = u_t.norm();
    let coeff = params.mu_at_speed(r / dt.max(1e-9)) * lambda_n;
    let eps_u = (params.eps_v * dt).max(1e-12);
    let f1 = if r <= eps_u { -r / (eps_u * eps_u) + 2.0 / eps_u } else { 1.0 / r };
    (e, g, (Mat3::IDENTITY - Mat3::outer(normal, normal)) * (coeff * f1))
}

/// Exact signed distance to the (s, z) profile of a pocket with a straight wall and a chamfered mouth, and its
/// gradient (d/ds, d/dz). `s` is the radial coordinate (distance from the axis for a round bore, largest face
/// projection for a hex). Profile polyline: floor (0, z_floor) -> (wall, z_floor), wall up to (wall, z_chamfer),
/// chamfer to (top, top_z), then the top face (s >= top, z = top_z). Free space (positive) is above the top face
/// or inside the pocket. Distance to the nearest segment, so it is continuous everywhere, including at the
/// chamfer-to-wall junction and the rim.
fn pocket_profile_distance(s: f64, z: f64, wall: f64, top: f64, z_floor: f64, z_chamfer: f64, top_z: f64) -> (f64, [f64; 2]) {
    let segs = [
        ([0.0, z_floor], [wall, z_floor]),
        ([wall, z_floor], [wall, z_chamfer]),
        ([wall, z_chamfer], [top, top_z]),
    ];
    // Top face: ray from (top, top_z) toward +s.
    let mut best = ((s - s.max(top)).hypot(z - top_z), [s.max(top), top_z], [0.0, 1.0]);
    for (p0, p1) in segs {
        let (ex, ez) = (p1[0] - p0[0], p1[1] - p0[1]);
        let t = (((s - p0[0]) * ex + (z - p0[1]) * ez) / (ex * ex + ez * ez)).clamp(0.0, 1.0);
        let c = [p0[0] + t * ex, p0[1] + t * ez];
        let d = (s - c[0]).hypot(z - c[1]);
        if d < best.0 {
            // Segment normal toward the pocket interior (free side): (-ez, ex) rotated for this winding.
            let len = ex.hypot(ez);
            best = (d, c, [-ez / len, ex / len]);
        }
    }
    let r_mouth = if z <= z_chamfer { wall } else { wall + (z - z_chamfer) * (top - wall) / (top_z - z_chamfer) };
    let free = z > top_z || (z > z_floor && s < r_mouth);
    let sign = if free { 1.0 } else { -1.0 };
    let (d, c, seg_n) = best;
    let grad = if d > 0.0 { [sign * (s - c[0]) / d, sign * (z - c[1]) / d] } else { seg_n };
    (sign * d, grad)
}

#[derive(Clone, Debug)]
pub enum ContactGeometry {
    Plane {
        point: Vec3,
        normal: Vec3,
    },
    /// Exact axisymmetric concave hole with 45-deg smooth entrance chamfer (no polygonal faceting).
    ChamferedHole {
        center_xy: [f64; 2],
        top_z: f64,
        depth: f64,
        hole_radius: f64,
        chamfer_depth: f64,
        chamfer_radius: f64,
    },
    /// Exact 6-flat hexagonal pocket cavity rotated by `yaw` (no convex decomposition).
    HexPocket {
        center_xy: [f64; 2],
        top_z: f64,
        depth: f64,
        inradius: f64,
        yaw: f64,
    },
    /// Exact exterior of an infinite vertical cylinder (e.g., planar pushing rod).
    VerticalCylinder {
        center_xy: [f64; 2],
        radius: f64,
    },
    /// Static closed triangle mesh in world coordinates (e.g. the fixture STL): exact signed distance inside
    /// the field's exact band, sparse grid beyond (see `mesh::MeshSdf`).
    Mesh(Arc<MeshSdf>),
    /// Static vertical threaded rod (a bolt held in a fixture): ISO thread field about the vertical axis
    /// through `center_xy`, capped by the planes z = z_range[0] and z = z_range[1] (max of the fields).
    ThreadedRod {
        center_xy: [f64; 2],
        z_range: [f64; 2],
        thread: IsoThread,
    },
}

/// Distance from a point in free space to the wall and chamfer segments alone of the pocket profile of
/// `pocket_profile_distance` (the wall continued below the point), and its gradient (d/ds, d/dz).
fn wall_chamfer_distance(s: f64, z: f64, wall: f64, top: f64, z_chamfer: f64, top_z: f64) -> (f64, [f64; 2]) {
    let segs = [([wall, z.min(z_chamfer) - 1.0], [wall, z_chamfer]), ([wall, z_chamfer], [top, top_z])];
    let mut best = (f64::INFINITY, [0.0, 0.0]);
    for (p0, p1) in segs {
        let (ex, ez) = (p1[0] - p0[0], p1[1] - p0[1]);
        let t = (((s - p0[0]) * ex + (z - p0[1]) * ez) / (ex * ex + ez * ez)).clamp(0.0, 1.0);
        let c = [p0[0] + t * ex, p0[1] + t * ez];
        let d = (s - c[0]).hypot(z - c[1]);
        if d < best.0 {
            best = (d, c);
        }
    }
    let (d, c) = best;
    (d, [(s - c[0]) / d, (z - c[1]) / d])
}

/// The hex face (of 6, the first at `yaw`) a point projects farthest onto: (projection, face direction).
fn hex_worst_face(dx: f64, dy: f64, yaw: f64) -> (f64, (f64, f64)) {
    // Evaluate all 6 exact hex planes
    let mut worst_proj = f64::NEG_INFINITY;
    let mut worst_dir = (1.0_f64, 0.0_f64);
    for k in 0..6 {
        let ang = yaw + (k as f64) * std::f64::consts::FRAC_PI_3;
        let (sa, ca) = ang.sin_cos();
        let proj = dx * ca + dy * sa;
        if proj > worst_proj {
            worst_proj = proj;
            worst_dir = (ca, sa);
        }
    }
    (worst_proj, worst_dir)
}

impl ContactGeometry {
    /// The field as pieces whose minimum it is, with no concave corner inside a piece: the floor plane, and
    /// the wall with its chamfer and top face (the wall continued below the floor); for the hex pocket one
    /// wall-and-chamfer profile per face, the top face only with the face the point projects farthest onto.
    /// `signed_distance_and_normal` alone switches from one piece to the other on the bisector of a concave
    /// corner (floor-wall, wall-wall), a kink that a barrier on it inherits; a barrier per piece has none.
    /// Only for points in free space. Other shapes are one piece.
    pub fn smooth_pieces(&self, p: Vec3, f: &mut dyn FnMut(f64, Vec3)) {
        let z = p.0[2];
        let up = Vec3::new(0.0, 0.0, 1.0);
        match *self {
            ContactGeometry::ChamferedHole { center_xy, top_z, depth, hole_radius, chamfer_depth, chamfer_radius } => {
                let (dx, dy) = (p.0[0] - center_xy[0], p.0[1] - center_xy[1]);
                let r = (dx * dx + dy * dy).sqrt();
                let (ux, uy) = if r > 1e-12 { (dx / r, dy / r) } else { (1.0, 0.0) };
                let z_floor = top_z - depth;
                f(z - z_floor, up);
                let (d, g) = pocket_profile_distance(r, z, hole_radius, chamfer_radius, z.min(z_floor) - 1.0, top_z - chamfer_depth, top_z);
                f(d, Vec3::new(g[0] * ux, g[0] * uy, g[1]));
            }
            ContactGeometry::HexPocket { center_xy, top_z, depth, inradius, yaw } => {
                let (dx, dy) = (p.0[0] - center_xy[0], p.0[1] - center_xy[1]);
                let (z_floor, z_chamfer, rim) = (top_z - depth, top_z - 0.004, inradius + 0.004);
                f(z - z_floor, up);
                let (_, worst_dir) = hex_worst_face(dx, dy, yaw);
                for k in 0..6 {
                    let ang = yaw + (k as f64) * std::f64::consts::FRAC_PI_3;
                    let (sa, ca) = ang.sin_cos();
                    let proj = dx * ca + dy * sa;
                    let (d, g) = if (ca, sa) == worst_dir {
                        pocket_profile_distance(proj, z, inradius, rim, z.min(z_floor) - 1.0, z_chamfer, top_z)
                    } else {
                        wall_chamfer_distance(proj, z, inradius, rim, z_chamfer, top_z)
                    };
                    f(d, Vec3::new(g[0] * ca, g[0] * sa, g[1]));
                }
            }
            _ => {
                let (d, n) = self.signed_distance_and_normal(p);
                f(d, n)
            }
        }
    }

    /// Exact signed distance `d` (positive in free space, negative inside solid) and unit outward normal.
    pub fn signed_distance_and_normal(&self, p: Vec3) -> (f64, Vec3) {
        match *self {
            ContactGeometry::Plane { point, normal } => {
                let n = normal.normalized();
                ((p - point).dot(n), n)
            }
            ContactGeometry::ChamferedHole {
                center_xy,
                top_z,
                depth,
                hole_radius,
                chamfer_depth,
                chamfer_radius,
            } => {
                let dx = p.0[0] - center_xy[0];
                let dy = p.0[1] - center_xy[1];
                let r = (dx * dx + dy * dy).sqrt();
                let (ux, uy) = if r > 1e-12 { (dx / r, dy / r) } else { (1.0, 0.0) };
                let (d, g) = pocket_profile_distance(r, p.0[2], hole_radius, chamfer_radius, top_z - depth, top_z - chamfer_depth, top_z);
                (d, Vec3::new(g[0] * ux, g[0] * uy, g[1]))
            }
            ContactGeometry::HexPocket {
                center_xy,
                top_z,
                depth,
                inradius,
                yaw,
            } => {
                let dx = p.0[0] - center_xy[0];
                let dy = p.0[1] - center_xy[1];
                let z = p.0[2];
                let z_floor = top_z - depth;
                let chamfer_depth = 0.004;
                let chamfer_extra = 0.004;
                let z_chamfer = top_z - chamfer_depth;

                let (worst_proj, worst_dir) = hex_worst_face(dx, dy, yaw);

                // Exact in the (largest face projection, z) profile: Euclidean inside the hexagon, the max-of-planes
                // metric outside its corners.
                let (d, g) = pocket_profile_distance(worst_proj, z, inradius, inradius + chamfer_extra, z_floor, z_chamfer, top_z);
                (d, Vec3::new(g[0] * worst_dir.0, g[0] * worst_dir.1, g[1]))
            }
            ContactGeometry::Mesh(ref sdf) => sdf.signed_distance_and_normal(p),
            ContactGeometry::ThreadedRod { center_xy, z_range, thread } => {
                let local = Vec3::new(p.0[0] - center_xy[0], p.0[1] - center_xy[1], p.0[2]);
                let (d, n) = thread.signed_distance_and_normal(local);
                let (d_bot, d_top) = (z_range[0] - p.0[2], p.0[2] - z_range[1]);
                if d >= d_bot && d >= d_top {
                    (d, n)
                } else if d_top >= d_bot {
                    (d_top, Vec3::new(0.0, 0.0, 1.0))
                } else {
                    (d_bot, Vec3::new(0.0, 0.0, -1.0))
                }
            }
            ContactGeometry::VerticalCylinder { center_xy, radius } => {
                let dx = p.0[0] - center_xy[0];
                let dy = p.0[1] - center_xy[1];
                let r = (dx * dx + dy * dy).sqrt();
                if r > 1e-12 {
                    (r - radius, Vec3::new(dx / r, dy / r, 0.0))
                } else {
                    (-radius, Vec3::new(1.0, 0.0, 0.0))
                }
            }
        }
    }
}
