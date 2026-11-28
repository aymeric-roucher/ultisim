//! Parametric ISO metric threads (ISO 68-1 basic profile, ISO 261 coarse pitch): signed distance field of a
//! right-hand helical thread and surface samples, for nut-on-bolt contact that the decimated visual meshes
//! cannot represent (see mesh tests: they interpenetrate by 0.175 mm at every coaxial placement).

use crate::math::Vec3;

/// ISO 261 coarse pitch (metres) for a nominal major diameter (metres). Panics for sizes not tabulated.
pub fn iso_coarse_pitch(major_d: f64) -> f64 {
    let table: [(u32, f64); 16] = [
        (3, 0.5), (4, 0.7), (5, 0.8), (6, 1.0), (8, 1.25), (10, 1.5), (12, 1.75), (14, 2.0),
        (16, 2.0), (20, 2.5), (24, 3.0), (30, 3.5), (36, 4.0), (42, 4.5), (48, 5.0), (56, 5.5),
    ];
    let mm = major_d * 1e3;
    let size = mm.round() as u32;
    assert!((mm - size as f64).abs() < 1e-6, "iso_coarse_pitch: {mm} mm is not a whole-millimetre size");
    let pitch_mm = table.iter().find(|e| e.0 == size).unwrap_or_else(|| panic!("iso_coarse_pitch: M{size} not in the ISO 261 coarse table")).1;
    pitch_mm * 1e-3
}

/// Right-hand ISO metric thread about the local z axis, infinite along z. `external`: a bolt (solid inside
/// the profile) or a nut (solid outside). `offset`: the surface moved this far into the solid along the
/// normal (clearance from the tolerance class, 0 for the basic profile). For 6g / 6H: es on the pitch
/// diameter moves the external flanks by |es| / 2 * sin(30 deg) along the normal (M16x2 6g: 9.5 um).
#[derive(Clone, Copy, Debug)]
pub struct IsoThread {
    pub major_d: f64,
    pub pitch: f64,
    pub external: bool,
    pub offset: f64,
}

impl IsoThread {
    /// Basic profile vertices over one period in (u, r), crest centred at u = 0.
    fn profile(&self) -> [(f64, f64); 6] {
        let p = self.pitch;
        let r_maj = 0.5 * self.major_d;
        let r_min = r_maj - 5.0 / 8.0 * (3f64.sqrt() / 2.0 * p);
        [(-0.5 * p, r_min), (-0.375 * p, r_min), (-0.0625 * p, r_maj), (0.0625 * p, r_maj), (0.375 * p, r_min), (0.5 * p, r_min)]
    }

    /// Signed distance to the basic external profile in the meridian half-plane (positive outside the
    /// bolt solid) and its partial derivatives (d/du, d/dr). `u` must be wrapped to [-P/2, P/2].
    fn basic_external_2d(&self, u: f64, r: f64) -> (f64, f64, f64) {
        let prof = self.profile();
        let mut best = (f64::INFINITY, 0.0, 0.0, 0.0, 0.0);
        for shift in [-self.pitch, 0.0, self.pitch] {
            for k in 0..5 {
                let (u0, r0) = (prof[k].0 + shift, prof[k].1);
                let (u1, r1) = (prof[k + 1].0 + shift, prof[k + 1].1);
                let (eu, er) = (u1 - u0, r1 - r0);
                let t = (((u - u0) * eu + (r - r0) * er) / (eu * eu + er * er)).clamp(0.0, 1.0);
                let (cu, cr) = (u0 + t * eu, r0 + t * er);
                let d2 = (u - cu).powi(2) + (r - cr).powi(2);
                if d2 < best.0 {
                    // Outward (toward free space) normal of this segment: rotate the direction by -90 deg.
                    let len = (eu * eu + er * er).sqrt();
                    best = (d2, cu, cr, er / len, -eu / len);
                }
            }
        }
        // The profile is the graph r = f(u): the solid is r < f(u).
        let k = prof.windows(2).position(|w| u <= w[1].0).unwrap_or(4);
        let (a, b) = (prof[k], prof[k + 1]);
        let f = a.1 + (b.1 - a.1) * (u - a.0) / (b.0 - a.0);
        let sign = if r >= f { 1.0 } else { -1.0 };
        let d = best.0.sqrt();
        if d > 1e-14 {
            (sign * d, sign * (u - best.1) / d, sign * (r - best.2) / d)
        } else {
            (0.0, -best.3, -best.4)
        }
    }

    /// Signed distance (positive in free space) and its exact gradient. The distance is measured in the
    /// meridian half-plane through the point, which ignores the helix lead angle (M16x2: 2.5 deg, so the
    /// gradient norm is up to 1 / cos(2.5 deg) = 1.001). On the axis the gradient is returned as zero.
    pub fn signed_distance_and_normal(&self, p: Vec3) -> (f64, Vec3) {
        let (x, y, z) = (p.0[0], p.0[1], p.0[2]);
        let r = (x * x + y * y).sqrt();
        let theta = if r > 0.0 { y.atan2(x) } else { 0.0 };
        let lead = self.pitch / std::f64::consts::TAU;
        let mut u = z - lead * theta;
        u -= self.pitch * (u / self.pitch).round();
        let (d, du, dr) = self.basic_external_2d(u, r);
        let s = if self.external { 1.0 } else { -1.0 };
        let (d, du, dr) = (s * d + self.offset, s * du, s * dr);
        if r == 0.0 {
            return (d, Vec3::ZERO);
        }
        // grad r = (x, y, 0) / r, grad u = (0, 0, 1) - lead * grad theta, grad theta = (-y, x, 0) / r^2.
        let g = Vec3::new(dr * x / r + du * lead * y / (r * r), dr * y / r - du * lead * x / (r * r), du);
        (d, g)
    }

    /// Points on the thread surface (offset included) for z in `z_range`: `per_turn` helix stations per
    /// revolution, `per_flank` points per flank plus the crest and root corners and flat midpoints.
    pub fn surface_samples(&self, z_range: [f64; 2], per_turn: usize, per_flank: usize) -> Vec<Vec3> {
        assert!(per_turn > 0 && per_flank > 0 && z_range[1] > z_range[0], "surface_samples: bad arguments");
        let prof = self.profile();
        let mut ur: Vec<(f64, f64)> = Vec::new();
        for k in 0..5 {
            let n = if k == 1 || k == 3 { per_flank } else { 1 };
            let (a, b) = (prof[k], prof[k + 1]);
            for i in 0..n {
                let t = i as f64 / n as f64;
                ur.push((a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1)));
            }
            if k == 2 || k == 0 || k == 4 {
                ur.push((0.5 * (a.0 + b.0), 0.5 * (a.1 + b.1)));
            }
        }
        let lead = self.pitch / std::f64::consts::TAU;
        let turns_lo = (z_range[0] / self.pitch).floor() as i64 - 1;
        let turns_hi = (z_range[1] / self.pitch).ceil() as i64 + 1;
        let mut out = Vec::new();
        for k in 0..per_turn {
            let theta = std::f64::consts::TAU * k as f64 / per_turn as f64;
            let (st, ct) = theta.sin_cos();
            for m in turns_lo..=turns_hi {
                for &(u, r) in &ur {
                    let z = u + lead * theta + self.pitch * m as f64;
                    if z < z_range[0] || z > z_range[1] {
                        continue;
                    }
                    let mut q = Vec3::new(r * ct, r * st, z);
                    for _ in 0..3 {
                        let (d, g) = self.signed_distance_and_normal(q);
                        q = q - g * (d / g.norm_sq());
                    }
                    out.push(q);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Mat3;

    fn m16(external: bool, offset: f64) -> IsoThread {
        IsoThread { major_d: 0.016, pitch: iso_coarse_pitch(0.016), external, offset }
    }

    /// Profile landmarks, screw invariance, gradient vs finite differences, and nut-on-bolt mating: nut
    /// samples sit exactly offset_ext + offset_int from the bolt field when in phase, and an axial shift by
    /// delta closes the gap on one flank by delta cos(30 deg) (flank normal axial component).
    #[test]
    fn iso_thread_field_profile_screw_invariance_and_mating() {
        assert_eq!(iso_coarse_pitch(0.016), 0.002);
        assert_eq!(iso_coarse_pitch(0.024), 0.003);
        let bolt = m16(true, 0.0);
        let (p, r_maj) = (0.002, 0.008);
        let h = 3f64.sqrt() / 2.0 * p;
        let r_min = r_maj - 5.0 * h / 8.0;
        for &(pt, want) in &[
            (Vec3::new(r_maj, 0.0, 0.0), 0.0),
            (Vec3::new(r_maj + 1e-4, 0.0, 0.0), 1e-4),
            (Vec3::new(r_min, 0.0, 0.5 * p), 0.0),
            (Vec3::new(r_min - 1e-4, 0.0, 0.5 * p), -1e-4),
        ] {
            let (d, _) = bolt.signed_distance_and_normal(pt);
            assert!((d - want).abs() < 1e-12, "landmark {pt:?}: {d} vs {want}");
        }
        for k in 0..50 {
            let a = 0.37 * k as f64;
            let q = Vec3::new(0.0075 + 1e-5 * k as f64, 0.001, 0.0003 * k as f64);
            let q2 = Mat3::rot_z(a).mul_vec(q) + Vec3::new(0.0, 0.0, p * a / std::f64::consts::TAU);
            let (d1, n1) = bolt.signed_distance_and_normal(q);
            let (d2, _) = bolt.signed_distance_and_normal(q2);
            assert!((d1 - d2).abs() < 1e-12, "screw invariance {d1} vs {d2}");
            let eps = 1e-9;
            for ax in 0..3 {
                let (mut qp, mut qm) = (q, q);
                qp.0[ax] += eps;
                qm.0[ax] -= eps;
                let fd = (bolt.signed_distance_and_normal(qp).0 - bolt.signed_distance_and_normal(qm).0) / (2.0 * eps);
                assert!((fd - n1.0[ax]).abs() < 1e-5, "grad[{ax}] {} vs fd {fd}", n1.0[ax]);
            }
        }
        let (c_ext, c_int) = (9.5e-6, 2e-6);
        let bolt = m16(true, c_ext);
        let nut = m16(false, c_int);
        let samples = nut.surface_samples([-0.0074, 0.0074], 36, 4);
        for s in &samples {
            assert!(nut.signed_distance_and_normal(*s).0.abs() < 1e-10, "nut sample off its surface");
        }
        for &delta in &[0.0, 4e-6, -4e-6, 8e-6] {
            let min_d = samples
                .iter()
                .map(|s| bolt.signed_distance_and_normal(*s + Vec3::new(0.0, 0.0, delta)).0)
                .fold(f64::INFINITY, f64::min);
            let want = c_ext + c_int - delta.abs() * (std::f64::consts::PI / 6.0).cos();
            println!("THREAD mating delta {:.1} um: min gap {:.3} um (expected {:.3} um)", delta * 1e6, min_d * 1e6, want * 1e6);
            assert!((min_d - want).abs() < 0.05e-6, "delta {delta}: min gap {min_d} vs {want}");
        }
    }
}
