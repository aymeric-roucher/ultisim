//! Robotiq 2F-140: the real four-bar linkage as a hard closed-loop constraint, and the drive.
//!
//! Geometry is rc_engine/assets/robotiq_2f140/2f140.xml (all poses in the gripper `base` body frame).
//! Per side: driver (actuated) -> coupler; spring link (passive) -> follower; the follower origin is
//! pinned to a point on the coupler (MuJoCo's soft `connect`, here solved exactly by Newton), and the
//! follower angle is tied to the spring link (q_f = -0.0046 - q_s, the rc_engine parallel-pad change).
//! That leaves one degree of freedom per side: the driver angle (0 open, -0.8 closed).
//!
//! The drive is the real gripper's behaviour: a position register (0 closed .. 1 open, linear in the
//! pad stroke, Robotiq 2F-140 datasheet stroke 140 mm), a transport delay, trapezoidal motion at a
//! set speed and acceleration, and a stall when the pad contact force reaches the force limit.

use crate::arm::{axis_angle, Pose};
use crate::math::Vec3;

const X: Vec3 = Vec3([1.0, 0.0, 0.0]);
/// rc_engine parallel-pad equality: q_follower = PARALLEL_OFFSET - q_spring.
const PARALLEL_OFFSET: f64 = -0.0046;
/// Pad moved out along its normal from the URDF / MJCF pose. The ROS-Industrial URDF (and the MJCF from
/// it) opens its pad faces only 128.67 mm at the open stop (finger joint 0), while Robotiq's manual
/// (Fig. 5-3, opened, position request 0) dimensions them 140 mm apart. The same drawing's fingertip
/// height (209.7 mm) and closed pose (pads touching) match the URDF linkage at its stops, and the
/// whole distal phalanx sits about 5.5 mm further out per side in the drawing: the URDF misplaces the
/// finger across the closing axis, not the joint range. Pads now touch at driver about -0.66, not -0.73.
pub const PAD_OUTSET: f64 = 0.0056668;
/// Pad collision box in the follower frame: centre (URDF inner_finger_pad origin + outset; local z is
/// the outward pad normal) and half thickness along local z.
const PAD_POS: [f64; 3] = [0.0, 0.0457554, -0.0272203 + PAD_OUTSET];
pub const PAD_HALF_THICKNESS: f64 = 0.00375;
pub const PAD_HALF_LENGTH: f64 = 0.0325;
pub const DRIVER_RANGE: (f64, f64) = (-0.8, 0.0);

struct Side {
    driver: Pose,
    coupler: Pose,
    spring: Pose,
    follower: Pose,
    follower_pivot: Vec3,
    /// The connect point in the coupler frame (MuJoCo: follower origin at qpos0, in body2).
    anchor: Vec3,
}

fn hinge(q: f64, pivot: Vec3) -> Pose {
    let rot = axis_angle(X, q);
    Pose { rot, pos: pivot - rot.mul_vec(pivot) }
}

impl Side {
    fn new(driver: ([f64; 3], [f64; 4]), spring: ([f64; 3], [f64; 4])) -> Side {
        let mut s = Side {
            driver: Pose::from_pos_quat(driver.0, driver.1),
            coupler: Pose::from_pos_quat([0.0, 0.01822, 0.026001], [1.0, 0.0, 0.0, 0.0]),
            spring: Pose::from_pos_quat(spring.0, spring.1),
            follower: Pose::from_pos_quat([0.0, 0.107454, 0.01451853], [0.935013, -0.354613, 0.0, 0.0]),
            follower_pivot: Vec3([0.0, 0.005, -0.0175]),
            anchor: Vec3::ZERO,
        };
        let (c0, f0) = (s.coupler_pose(0.0, 0.0), s.follower_pose(0.0, 0.0));
        s.anchor = c0.inverse().apply(f0.pos);
        s
    }

    fn coupler_pose(&self, qd: f64, qc: f64) -> Pose {
        self.driver.mul(&hinge(qd, Vec3::ZERO)).mul(&self.coupler).mul(&hinge(qc, Vec3::ZERO))
    }

    fn follower_pose(&self, qs: f64, qf: f64) -> Pose {
        self.spring.mul(&hinge(qs, Vec3::ZERO)).mul(&self.follower).mul(&hinge(qf, self.follower_pivot))
    }

    /// Loop-closure residual (y, z of follower origin minus coupler anchor; x is identically zero).
    fn residual(&self, qd: f64, qc: f64, qs: f64) -> [f64; 2] {
        let f = self.follower_pose(qs, PARALLEL_OFFSET - qs).pos;
        let c = self.coupler_pose(qd, qc).apply(self.anchor);
        [f.0[1] - c.0[1], f.0[2] - c.0[2]]
    }

    /// Newton on (q_coupler, q_spring) from a warm start; panics if it does not close the loop.
    fn solve(&self, qd: f64, mut x: [f64; 2]) -> ([f64; 2], f64) {
        let h = 1e-7;
        for _ in 0..50 {
            let r = self.residual(qd, x[0], x[1]);
            let norm = (r[0] * r[0] + r[1] * r[1]).sqrt();
            if norm < 1e-13 {
                return (x, norm);
            }
            let mut j = [[0.0; 2]; 2];
            for k in 0..2 {
                let (mut xp, mut xm) = (x, x);
                xp[k] += h;
                xm[k] -= h;
                let (rp, rm) = (self.residual(qd, xp[0], xp[1]), self.residual(qd, xm[0], xm[1]));
                j[0][k] = (rp[0] - rm[0]) / (2.0 * h);
                j[1][k] = (rp[1] - rm[1]) / (2.0 * h);
            }
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            assert!(det.abs() > 1e-12, "2F-140 linkage singular at driver {qd}");
            x[0] -= (j[1][1] * r[0] - j[0][1] * r[1]) / det;
            x[1] -= (-j[1][0] * r[0] + j[0][0] * r[1]) / det;
        }
        let r = self.residual(qd, x[0], x[1]);
        let norm = (r[0] * r[0] + r[1] * r[1]).sqrt();
        assert!(norm < 1e-10, "2F-140 loop closure failed at driver {qd}: residual {norm}");
        (x, norm)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LinkageState {
    pub driver: f64,
    /// [right, left]
    pub coupler: [f64; 2],
    pub spring: [f64; 2],
    pub follower: [f64; 2],
    /// Pad collision box centre and frame (z = pad normal) in the gripper base frame, [right, left].
    pub pads: [Pose; 2],
    /// Largest loop-closure residual, metres.
    pub residual: f64,
}

impl LinkageState {
    /// Signed distance between the two pad faces along the right pad normal (which points away from
    /// the left pad); negative once the linkage would push the pads through each other.
    pub fn gap(&self) -> f64 {
        let n = self.pads[0].rot.col(2);
        (self.pads[0].pos - self.pads[1].pos).dot(n) - 2.0 * PAD_HALF_THICKNESS
    }

    pub fn pad_midpoint(&self) -> Vec3 {
        (self.pads[0].pos + self.pads[1].pos) * 0.5
    }
}

pub struct Robotiq2F140 {
    sides: [Side; 2],
}

impl Default for Robotiq2F140 {
    fn default() -> Self {
        Self::new()
    }
}

impl Robotiq2F140 {
    pub fn new() -> Self {
        let right = Side::new(
            ([0.0, 0.030601, 0.054905], [0.0, 0.0, 0.911903, 0.410405]),
            ([0.0, 0.0127, 0.06142], [0.0, 0.0, -0.9135455, -0.406736]),
        );
        let left = Side::new(
            ([0.0, -0.0306011, 0.054904], [0.410405, 0.911903, 0.0, 0.0]),
            ([0.0, -0.0127, 0.06142], [0.410405, 0.911903, 0.0, 0.0]),
        );
        Robotiq2F140 { sides: [right, left] }
    }

    /// Exact closed-loop configuration for a driver angle (both drivers equal, as the MJCF couples them).
    /// Continuation from the open pose keeps Newton on the assembly branch MuJoCo starts from.
    pub fn solve(&self, driver: f64) -> LinkageState {
        assert!(
            (DRIVER_RANGE.0 - 1e-9..=DRIVER_RANGE.1 + 1e-9).contains(&driver),
            "driver angle {driver} outside {DRIVER_RANGE:?}"
        );
        let mut st = LinkageState {
            driver,
            coupler: [0.0; 2],
            spring: [0.0; 2],
            follower: [0.0; 2],
            pads: [Pose::IDENTITY; 2],
            residual: 0.0,
        };
        let pad = Pose::from_pos_quat(PAD_POS, [1.0, 0.0, 0.0, 0.0]);
        for (i, side) in self.sides.iter().enumerate() {
            let mut x = [0.0, 0.0];
            let n = 8;
            let mut res = 0.0;
            for k in 1..=n {
                (x, res) = side.solve(driver * k as f64 / n as f64, x);
            }
            st.coupler[i] = x[0];
            st.spring[i] = x[1];
            st.follower[i] = PARALLEL_OFFSET - x[1];
            st.pads[i] = side.follower_pose(x[1], st.follower[i]).mul(&pad);
            st.residual = st.residual.max(res);
        }
        st
    }

    /// Driver angle that puts the pad faces `gap` apart (bisection; gap decreases as the driver closes).
    /// Gaps wider than the linkage opens (140 mm, the datasheet stroke) clamp to fully open.
    pub fn driver_for_gap(&self, gap: f64) -> f64 {
        let (mut lo, mut hi) = (DRIVER_RANGE.0, DRIVER_RANGE.1);
        if gap >= self.solve(hi).gap() {
            return hi;
        }
        assert!(gap >= self.solve(lo).gap(), "gap {gap} below the fully closed linkage");
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if self.solve(mid).gap() > gap {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Identified drive behaviour. Lengths are pad-face gap in metres; register = gap / stroke.
#[derive(Clone, Copy, Debug)]
pub struct DriveParams {
    /// Command to motion transport delay.
    pub delay_s: f64,
    pub v_close: f64,
    pub v_open: f64,
    pub accel: f64,
    /// Register 1.0 = this gap (datasheet 0.140 m).
    pub stroke_m: f64,
    /// Total pad squeeze (both pads plus part) when the drive stalls at its force limit.
    pub squeeze_m: f64,
    /// Per-pad normal force at stall.
    pub force_n: f64,
}

/// Drive state: the gap the motor holds and its rate. A part between the pads stalls it.
#[derive(Clone, Copy, Debug)]
pub struct GripperDrive {
    pub p: DriveParams,
    pub gap: f64,
    pub vel: f64,
}

impl GripperDrive {
    pub fn new(p: DriveParams, gap: f64) -> Self {
        GripperDrive { p, gap, vel: 0.0 }
    }

    /// Advance by dt toward `target_gap`. With a part of width `part` between the pads, the motor
    /// stalls where the pad contact force reaches the limit (gap = part - squeeze).
    pub fn step(&mut self, target_gap: f64, part: Option<f64>, dt: f64) -> f64 {
        let p = self.p;
        let e = target_gap - self.gap;
        let vmax = if e < 0.0 { p.v_close } else { p.v_open };
        let v_des = e.signum() * vmax.min((2.0 * p.accel * e.abs()).sqrt());
        let dv = (v_des - self.vel).clamp(-p.accel * dt, p.accel * dt);
        self.vel += dv;
        let mut next = self.gap + self.vel * dt;
        if (target_gap - next) * e <= 0.0 {
            next = target_gap;
            self.vel = 0.0;
        }
        if let Some(w) = part {
            let floor = w - p.squeeze_m;
            if self.gap >= floor && next < floor {
                next = floor;
                self.vel = 0.0;
            }
        }
        self.gap = next;
        next
    }

    /// Per-pad normal force on a part of width w (linear pad spring, limit at the stall squeeze).
    pub fn contact_force(&self, part: f64) -> f64 {
        let pen = (part - self.gap).max(0.0);
        self.p.force_n * (pen / self.p.squeeze_m).min(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pad poses against MuJoCo's settled, unloaded rc_engine model at 11 driver angles (0.01 mm), with
    /// the exact loop closed to 1e-10 m here; the MuJoCo pads are moved out by PAD_OUTSET along their
    /// normal, the one change from that model. Loaded by the stock spring preload, MuJoCo's soft loop
    /// drifts about 1.8 mm from this geometry (see benchmarks/real_reality_check.py). Fully open (driver
    /// 0, the URDF and MJCF open stop) the pad faces are 140 mm apart, Robotiq's manual Fig. 5-3.
    #[test]
    fn linkage_matches_mujoco_and_closes_exactly() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/robotiq_2f140_linkage_mujoco.txt");
        let text = std::fs::read_to_string(path).unwrap();
        let g = Robotiq2F140::new();
        let (mut pos_err, mut rot_err, mut residual): (f64, f64, f64) = (0.0, 0.0, 0.0);
        let mut n = 0;
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let r: Vec<f64> = line.split_whitespace().map(|v| v.parse().unwrap()).collect();
            let st = g.solve(r[0]);
            residual = residual.max(st.residual);
            for (i, base) in [1usize, 13].iter().enumerate() {
                let normal = Vec3([r[base + 5], r[base + 8], r[base + 11]]);
                let mj_pos = Vec3([r[*base], r[base + 1], r[base + 2]]) + normal * PAD_OUTSET;
                pos_err = pos_err.max((st.pads[i].pos - mj_pos).norm());
                for k in 0..9 {
                    rot_err = rot_err.max((st.pads[i].rot.0[k / 3][k % 3] - r[base + 3 + k]).abs());
                }
            }
            n += 1;
        }
        println!("2F-140 vs MuJoCo ({n} angles): pad pos {:.4} mm, rot {rot_err:.2e}, loop {residual:.1e} m", pos_err * 1e3);
        assert_eq!(n, 11);
        assert!(residual < 1e-10);
        assert!(pos_err < 1e-5, "pad pos err {pos_err}");
        assert!(rot_err < 1e-5, "pad rot err {rot_err}");
        let gap_open = g.solve(0.0).gap();
        assert!((g.solve(g.driver_for_gap(0.05)).gap() - 0.05).abs() < 1e-9);
        assert!((gap_open - 0.140).abs() < 1e-4, "open gap {gap_open}");
        let gaps: Vec<f64> = (0..=80).map(|i| g.solve(-0.01 * i as f64).gap()).collect();
        assert!(gaps.windows(2).all(|w| w[1] < w[0]), "gap must fall monotonically as the driver closes");
        assert!(gaps[80] < 0.0, "fully closed linkage must reach pad contact");
    }

    /// Drive: no motion inside the delay window is the caller's job; here speed limit, accel ramp,
    /// stall at part - squeeze, and reopening, for close and open speeds.
    #[test]
    fn drive_speed_stall_and_reopen() {
        for &(v_close, v_open, part) in &[(0.11, 0.10, Some(0.03)), (0.15, 0.06, Some(0.046)), (0.11, 0.10, None)] {
            let p = DriveParams { delay_s: 0.0, v_close, v_open, accel: 2.0, stroke_m: 0.14, squeeze_m: 0.002, force_n: 40.0 };
            let mut d = GripperDrive::new(p, 0.112);
            let dt = 0.001;
            let mut peak: f64 = 0.0;
            for _ in 0..2000 {
                let g0 = d.gap;
                d.step(0.0, part, dt);
                peak = peak.max((g0 - d.gap) / dt);
            }
            let stop = part.map_or(0.0, |w| w - 0.002);
            assert!((d.gap - stop).abs() < 1e-12, "stalled at {} not {stop}", d.gap);
            assert!(peak <= v_close + 1e-9 && peak > 0.95 * v_close, "close speed {peak}");
            if let Some(w) = part {
                assert!((d.contact_force(w) - 40.0).abs() < 1e-9);
            }
            let mut t = 0.0;
            while d.gap < 0.1 {
                d.step(0.112, part, dt);
                t += dt;
            }
            let ideal = (0.1 - stop) / v_open;
            assert!(t > ideal && t < ideal + v_open / 2.0 + 0.01, "open time {t} vs {ideal}");
        }
    }
}
