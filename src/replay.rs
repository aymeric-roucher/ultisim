//! Real-episode replay of the Reality Check cell: measured UR12e joints drive the arm as a prescribed
//! body, the real gripper command drives the 2F-140 drive model, and an optional part sits between
//! the pads. The part is held quasi-statically by Coulomb friction with stick anchors (zero creep):
//! it slips only when the inertial plus gravity load in the pad plane exceeds 2 mu N.

use crate::arm::{gripper_base_pose, Pose};
use crate::gripper::{DriveParams, GripperDrive, LinkageState, Robotiq2F140, PAD_HALF_LENGTH};
use crate::math::Vec3;

/// One recorded frame. `part_width` > 0 means a part of that width is between the pads (the harness
/// estimates where); `supported` means something other than the pads carries it (table, fixture).
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub q: [f64; 6],
    pub cmd: f64,
    pub part_width: f64,
    /// Estimated part reference point (UR base frame) for this frame's grasp window.
    pub part_pos: Vec3,
    pub supported: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct PartPhysics {
    pub mass: f64,
    pub mu: f64,
    /// Half extent of the part along the gripper approach axis (it is captured if it overlaps the pads).
    pub half_height: f64,
}

#[derive(Clone, Debug, Default)]
pub struct ReplayOut {
    /// Register (gap / stroke) at each frame time, as the real gripper reports it.
    pub opening: Vec<f64>,
    /// Part present and not dropped at each frame (false where there is no part).
    pub held: Vec<bool>,
    pub slip_m: Vec<f64>,
    /// Pad midpoint (fingertip centre) in the UR base frame, only when requested.
    pub fingertip: Vec<Vec3>,
}

/// Gap -> driver angle table over the full stroke, so a replay solves the linkage once per frame.
pub struct GapTable {
    pub gripper: Robotiq2F140,
    driver: Vec<f64>,
    gap: Vec<f64>,
}

impl Default for GapTable {
    fn default() -> Self {
        Self::new()
    }
}

impl GapTable {
    pub fn new() -> Self {
        let gripper = Robotiq2F140::new();
        let n = 801;
        let driver: Vec<f64> = (0..n).map(|i| -0.8 * i as f64 / (n - 1) as f64).collect();
        let gap = driver.iter().map(|&d| gripper.solve(d).gap()).collect();
        GapTable { gripper, driver, gap }
    }

    /// Linkage state at a pad gap (linear interpolation of the driver angle; clamps at the ends).
    pub fn state(&self, gap: f64) -> LinkageState {
        let g = &self.gap;
        let d = if gap >= g[0] {
            self.driver[0]
        } else if gap <= g[g.len() - 1] {
            self.driver[g.len() - 1]
        } else {
            let i = g.iter().position(|&v| v < gap).unwrap();
            let t = (g[i - 1] - gap) / (g[i - 1] - g[i]);
            self.driver[i - 1] + t * (self.driver[i] - self.driver[i - 1])
        };
        self.gripper.solve(d)
    }
}

/// Where the part is in its window: on its support waiting for the pads, pinched, released by an open
/// command, or lost (pads closed past it elsewhere, or it slipped / fell out).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Grip {
    Waiting,
    Missed,
    Engaged,
    Released,
    Dropped,
}

#[allow(clippy::too_many_arguments)]
pub fn replay_episode(
    frames: &[Frame],
    fps: f64,
    p: DriveParams,
    part: PartPhysics,
    opening0: f64,
    substeps: usize,
    table: &GapTable,
    want_fingertip: bool,
) -> ReplayOut {
    let n = frames.len();
    assert!(n >= 3, "episode too short");
    let dt_frame = 1.0 / fps;
    let dt = dt_frame / substeps as f64;
    let gravity = Vec3([0.0, 0.0, -9.81]);
    let poses: Vec<Pose> = frames.iter().map(|f| gripper_base_pose(&f.q)).collect();
    let mut drive = GripperDrive::new(p, opening0 * p.stroke_m);
    let mut out = ReplayOut::default();
    let (mut slip, mut v_slip, mut grip) = (0.0_f64, 0.0_f64, Grip::Waiting);
    let mut last_pos = Vec3([f64::NAN; 3]);
    // Pad midpoint and closing normal in the gripper base frame for the inertial load. They move only
    // with the gap, which is constant while a part is held; a mid-stroke pose stands in.
    let mid_stroke = table.gripper.solve(-0.4);
    let mid_local = mid_stroke.pad_midpoint();
    let n_local = mid_stroke.pads[0].rot.col(2);
    for k in 0..n {
        let f = frames[k];
        let w = f.part_width;
        if w <= 0.0 || (f.part_pos - last_pos).norm() > 1e-9 || last_pos.0[0].is_nan() {
            grip = Grip::Waiting;
            slip = 0.0;
            v_slip = 0.0;
        }
        last_pos = f.part_pos;
        // Fingertip acceleration at frame k (central difference of the prescribed arm motion).
        let x = |i: usize| poses[i].apply(mid_local);
        let acc = if k > 0 && k + 1 < n {
            (x(k + 1) - x(k) * 2.0 + x(k - 1)) * (1.0 / (dt_frame * dt_frame))
        } else {
            Vec3::ZERO
        };
        let normal = poses[k].rot.mul_vec(n_local);
        for s in 0..substeps {
            let t = (k as f64 + s as f64 / substeps as f64) * dt_frame - p.delay_s;
            let ki = if t <= 0.0 { 0 } else { ((t / dt_frame).floor() as usize).min(n - 1) };
            let target = frames[ki].cmd * p.stroke_m;
            if w <= 0.0 {
                drive.step(target, None, dt);
                continue;
            }
            match grip {
                Grip::Waiting => {
                    let mut trial = drive;
                    trial.step(target, Some(w), dt);
                    if trial.gap <= w {
                        // Pads reach the part's width: is the part between them (pad face span and length)?
                        let rel = poses[k].inverse().apply(f.part_pos) - table.state(w).pad_midpoint();
                        let captured =
                            rel.0[2].abs() < PAD_HALF_LENGTH + part.half_height && rel.0[1].abs() < 0.5 * w;
                        if captured {
                            grip = Grip::Engaged;
                            drive = trial;
                        } else {
                            grip = Grip::Missed;
                            drive.step(target, None, dt);
                        }
                    } else {
                        drive = trial;
                    }
                }
                Grip::Missed => {
                    drive.step(target, None, dt);
                    if drive.gap > w + 0.005 {
                        grip = Grip::Waiting;
                    }
                }
                Grip::Engaged => {
                    drive.step(target, Some(w), dt);
                    if drive.gap > w {
                        grip = if f.supported {
                            Grip::Waiting
                        } else if target >= w {
                            Grip::Released
                        } else {
                            Grip::Dropped
                        };
                    } else if !f.supported {
                        let load = (acc - gravity) * part.mass;
                        let tangential = (load - normal * load.dot(normal)).norm();
                        let capacity = 2.0 * part.mu * drive.contact_force(w);
                        if tangential > capacity {
                            v_slip += (tangential - capacity) / part.mass * dt;
                        } else {
                            v_slip = 0.0; // stick anchor: no creep below the Coulomb limit
                        }
                        slip += v_slip * dt;
                        if slip > PAD_HALF_LENGTH {
                            grip = Grip::Dropped;
                        }
                    }
                }
                Grip::Released | Grip::Dropped => {
                    drive.step(target, None, dt);
                }
            }
        }
        out.opening.push(drive.gap / p.stroke_m);
        out.held.push(w > 0.0 && matches!(grip, Grip::Engaged | Grip::Released));
        out.slip_m.push(slip);
        if want_fingertip {
            out.fingertip.push(poses[k].apply(table.state(drive.gap).pad_midpoint()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> DriveParams {
        DriveParams { delay_s: 0.1, v_close: 0.11, v_open: 0.11, accel: 2.0, stroke_m: 0.14, squeeze_m: 0.002, force_n: 30.0 }
    }

    /// Close on a part, lift it off its support, hold, open: held for a light part, dropped for one
    /// too heavy for 2 mu N, missed when the part is 6 cm below the pads (pads close on nothing);
    /// the delay shows as no motion in the first 0.1 s.
    #[test]
    fn replay_holds_light_part_drops_heavy_one_misses_far_one() {
        let q = [-2.93, -1.28, -2.08, -1.37, 1.57, 0.62];
        let table = GapTable::new();
        let at_pads = gripper_base_pose(&q).apply(table.state(0.03).pad_midpoint());
        for &(mass, offset, expect_held) in &[(0.065, 0.0, true), (8.0, 0.0, false), (0.065, 0.06, false)] {
            let part_pos = at_pads + Vec3([0.0, 0.0, offset]);
            let mut frames = Vec::new();
            for k in 0..120 {
                let cmd = if (10..90).contains(&k) { 0.0 } else { 0.8 };
                let mut qk = q;
                qk[1] += if k > 50 { 0.004 * (k - 50) as f64 } else { 0.0 }; // lift the arm
                frames.push(Frame { q: qk, cmd, part_width: if k < 95 { 0.03 } else { 0.0 }, part_pos, supported: k < 50 });
            }
            let out = replay_episode(&frames, 20.0, params(), PartPhysics { mass, mu: 0.5, half_height: 0.015 }, 0.8, 50, &table, true);
            assert!((out.opening[11] - 0.8).abs() < 1e-12, "moved inside the delay: {}", out.opening[11]);
            let stop = if offset == 0.0 { (0.03 - 0.002) / 0.14 } else { 0.0 };
            assert!((out.opening[45] - stop).abs() < 1e-9, "stop {} vs {stop}", out.opening[45]);
            assert_eq!(out.held[85], expect_held, "mass {mass} offset {offset}: slip {}", out.slip_m[85]);
            assert!(out.fingertip[0].norm() > 0.3);
        }
    }
}
