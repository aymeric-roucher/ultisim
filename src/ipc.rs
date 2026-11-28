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

/// Free space around a pocket is the union of the half space above the top face and the pocket, so below the
/// top face the signed distance is the larger of the two: a point just under the top face, outside the mouth,
/// is shallow (normal +z) rather than measured against the mouth's walls.
#[inline]
fn clip_to_top_face(pocket: (f64, Vec3), z: f64, top_z: f64) -> (f64, Vec3) {
    let d_top = z - top_z;
    if d_top < 0.0 && d_top > pocket.0 {
        (d_top, Vec3::new(0.0, 0.0, 1.0))
    } else {
        pocket
    }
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

impl ContactGeometry {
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
                let z = p.0[2];
                let z_floor = top_z - depth;
                let z_chamfer = top_z - chamfer_depth;
                let (ux, uy) = if r > 1e-12 {
                    (dx / r, dy / r)
                } else {
                    (1.0, 0.0)
                };

                // Chamfer cone line from (r = chamfer_radius, z = top_z) to (r = hole_radius, z = z_chamfer)
                let dr = chamfer_radius - hole_radius;
                let dz = chamfer_depth;
                let slope_len = (dr * dr + dz * dz).sqrt();
                // Inward-and-upward unit normal to chamfer cone
                let n_chamfer_r = -dz / slope_len;
                let n_chamfer_z = dr / slope_len;

                if z >= top_z && r >= chamfer_radius {
                    return (z - top_z, Vec3::new(0.0, 0.0, 1.0));
                }

                // Inside or above the mouth: compute distances to cone wall, bore wall, top rim, and floor
                let d_floor = z - z_floor;
                let d_bore = hole_radius - r;
                // Signed distance to the chamfer cone plane in (r, z)
                let d_cone = (r - hole_radius) * n_chamfer_r + (z - z_chamfer) * n_chamfer_z;

                let pocket = if z >= z_chamfer {
                    // Above or in chamfer zone: closest of chamfer cone, top face, or bore lip
                    if z > top_z {
                        // Above opening: distance to rim circle (chamfer_radius, top_z) or cone
                        let d_rim = ((r - chamfer_radius).powi(2) + (z - top_z).powi(2)).sqrt();
                        if d_cone < d_rim && d_cone > 0.0 {
                            (
                                d_cone,
                                Vec3::new(n_chamfer_r * ux, n_chamfer_r * uy, n_chamfer_z),
                            )
                        } else if r < chamfer_radius {
                            // Project onto cone or floor
                            if d_cone <= d_floor {
                                (
                                    d_cone,
                                    Vec3::new(n_chamfer_r * ux, n_chamfer_r * uy, n_chamfer_z),
                                )
                            } else {
                                (d_floor, Vec3::new(0.0, 0.0, 1.0))
                            }
                        } else {
                            (z - top_z, Vec3::new(0.0, 0.0, 1.0))
                        }
                    } else if d_cone <= d_floor {
                        (
                            d_cone,
                            Vec3::new(n_chamfer_r * ux, n_chamfer_r * uy, n_chamfer_z),
                        )
                    } else {
                        (d_floor, Vec3::new(0.0, 0.0, 1.0))
                    }
                } else {
                    // Cylindrical bore zone (z < z_chamfer)
                    if d_bore <= d_floor {
                        (d_bore, Vec3::new(-ux, -uy, 0.0))
                    } else {
                        (d_floor, Vec3::new(0.0, 0.0, 1.0))
                    }
                };
                clip_to_top_face(pocket, z, top_z)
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

                let top_inradius = inradius + chamfer_extra;
                if z >= top_z && worst_proj >= top_inradius {
                    return (z - top_z, Vec3::new(0.0, 0.0, 1.0));
                }

                let d_floor = z - z_floor;
                let pocket = if z >= z_chamfer {
                    let s2 = std::f64::consts::FRAC_1_SQRT_2;
                    let d_cone = -(worst_proj - inradius) * s2 + (z - z_chamfer) * s2;
                    if d_cone <= d_floor {
                        (d_cone, Vec3::new(-worst_dir.0 * s2, -worst_dir.1 * s2, s2))
                    } else {
                        (d_floor, Vec3::new(0.0, 0.0, 1.0))
                    }
                } else {
                    let d_wall = inradius - worst_proj;
                    if d_wall <= d_floor {
                        (d_wall, Vec3::new(-worst_dir.0, -worst_dir.1, 0.0))
                    } else {
                        (d_floor, Vec3::new(0.0, 0.0, 1.0))
                    }
                };
                clip_to_top_face(pocket, z, top_z)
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
