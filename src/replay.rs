//! Real-episode replay of the Reality Check cell: measured UR12e joints drive the arm as a prescribed
//! body, the real gripper command drives the 2F-140 drive model, and an optional part sits between
//! the pads. The part is held quasi-statically by Coulomb friction with stick anchors (zero creep):
//! it slips only when the inertial plus gravity load in the pad plane exceeds 2 mu N.

use std::sync::Arc;
use std::time::Instant;

use crate::arm::{gripper_base_pose, Pose};
use crate::fem::{FemMesh, Material};
use crate::gripper::{DriveParams, GripperDrive, LinkageState, Robotiq2F140, PAD_HALF_LENGTH, PAD_HALF_THICKNESS};
use crate::ipc::{ContactGeometry, FrictionParams};
use crate::math::{Mat3, Vec3};
use crate::mesh::TriMesh;
use crate::scene::{mesh_part, PLA_FRICTION};
use crate::world::{Pose as WPose, PointSrc, ShapeSrc, SolverOptions, World};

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

/// Opening-only replay of the identified drive (same delay and substeps as `replay_episode`) with a part of
/// width `widths[k]` always between the pads (0 = none): the information vanilla's gripper models get, for
/// the ablation's v0.3 recordings, which have no part poses. Returns the register per frame.
pub fn drive_only_replay(cmds: &[f64], widths: &[f64], fps: f64, p: DriveParams, opening0: f64, substeps: usize) -> Vec<f64> {
    assert_eq!(cmds.len(), widths.len(), "one part width per command");
    let n = cmds.len();
    let dt_frame = 1.0 / fps;
    let dt = dt_frame / substeps as f64;
    let mut drive = GripperDrive::new(p, opening0 * p.stroke_m);
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let w = widths[k];
        for s in 0..substeps {
            let t = (k as f64 + s as f64 / substeps as f64) * dt_frame - p.delay_s;
            let ki = if t <= 0.0 { 0 } else { ((t / dt_frame).floor() as usize).min(n - 1) };
            drive.step(cmds[ki] * p.stroke_m, if w > 0.0 { Some(w) } else { None }, dt);
        }
        out.push(drive.gap / p.stroke_m);
    }
    out
}

// ----- Coupled World replay -----

/// One grasp window of a part: frames [start, end) and the part's mesh-frame pose on the table (UR base).
#[derive(Clone, Copy, Debug)]
pub struct PartWindow {
    pub start: usize,
    pub end: usize,
    pub pos: Vec3,
    pub rot: Mat3,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldReplayParams {
    /// Pad elastomer Young's modulus (Pa).
    pub pad_e: f64,
    /// Pad-on-part friction coefficient.
    pub mu: f64,
    /// Table top height in the UR base frame.
    pub table_z: f64,
    pub part_density: f64,
    /// Part surface sample spacing (feature edges at half of it).
    pub part_spacing: f64,
    pub opts: SolverOptions,
}

#[derive(Clone, Debug, Default)]
pub struct WorldReplayOut {
    pub opening: Vec<f64>,
    /// Both pads press the part at the end of the frame.
    pub held: Vec<bool>,
    /// Frames simulated in the coupled World, World steps, and the World's share of the wall time.
    pub world_frames: usize,
    pub world_steps: usize,
    pub world_s: f64,
}

/// Pad elastomer block in its pad frame (z = pad normal): the 27 x 65 x 7.5 mm rc_engine pad box, back face
/// (the side away from the other pad, `inner` = +1 or -1 is the inner face's z sign) pinned to the finger.
fn pad_block(e: f64, inner: f64) -> FemMesh {
    let half = [0.0135, PAD_HALF_LENGTH, PAD_HALF_THICKNESS];
    let mat = Material { youngs_modulus: e, poisson_ratio: 0.45, density: 1150.0 };
    let mut m = FemMesh::box_tet_mesh(Vec3([-half[0], -half[1], -half[2]]), Vec3([2.0 * half[0], 2.0 * half[1], 2.0 * half[2]]), [2, 8, 1], mat);
    for (i, r) in m.rest_pos.iter().enumerate() {
        m.pinned[i] = (r.0[2] + inner * half[2]).abs() < 1e-9;
    }
    m
}

fn world_pose(p: &Pose) -> WPose {
    WPose::new(p.rot, p.pos)
}

/// The same episode as `replay_episode`, but each grasp window runs in the coupled World: the 2F-140 pads
/// are kinematic fingers posed by the measured arm (UR12e forward kinematics, joints linear between
/// frames) and the drive's linkage state, each carrying an elastomer finite-element pad pinned at its back;
/// the part is a rigid body with its real mesh field on the table plane. The drive stalls when both pads
/// press the part with the force limit (barrier contact forces from the World), so the stop width, the
/// hold and slip come from the contact physics instead of the width, squeeze and 2 mu N rule. Outside the
/// windows the drive runs free, as in `replay_episode`.
#[allow(clippy::too_many_arguments)]
pub fn replay_episode_world(
    frames: &[Frame],
    fps: f64,
    p: DriveParams,
    part_mesh: &TriMesh,
    windows: &[PartWindow],
    wp: WorldReplayParams,
    opening0: f64,
    substeps: usize,
    table: &GapTable,
) -> WorldReplayOut {
    let n = frames.len();
    assert!(n >= 3, "episode too short");
    let dt_frame = 1.0 / fps;
    let dt = dt_frame / substeps as f64;
    let friction = FrictionParams { mu_static: wp.mu, mu_kinetic: wp.mu, v_stribeck: 0.01, eps_v: 1.0e-5 };
    let part = mesh_part(part_mesh, wp.part_density, wp.part_spacing, 0.5 * wp.part_spacing, 1e-3, friction);
    let base_at = |t: f64| -> Pose {
        let x = (t / dt_frame).clamp(0.0, (n - 1) as f64);
        let k = (x.floor() as usize).min(n - 2);
        let s = x - k as f64;
        let mut q = [0.0; 6];
        for j in 0..6 {
            q[j] = frames[k].q[j] + s * (frames[k + 1].q[j] - frames[k].q[j]);
        }
        gripper_base_pose(&q)
    };
    let pad_poses = |t: f64, gap: f64| -> [WPose; 2] {
        let base = base_at(t);
        let st = table.state(gap);
        [world_pose(&base.mul(&st.pads[0])), world_pose(&base.mul(&st.pads[1]))]
    };
    let mut drive = GripperDrive::new(p, opening0 * p.stroke_m);
    let mut out = WorldReplayOut::default();
    let mut done = vec![false; windows.len()];
    // Active World: (world, window index).
    let mut active: Option<(World, usize)> = None;
    let pad_forces = |w: &World| -> [f64; 2] {
        let mut f = [0.0; 2];
        for c in w.contacts() {
            if let (PointSrc::Fem { f: pad, .. }, ShapeSrc::Body(0)) = (c.point, c.shape) {
                f[pad] += c.force;
            }
        }
        f
    };
    for k in 0..n {
        let width = frames[k].part_width;
        if active.is_none() {
            if let Some(wi) = (0..windows.len()).find(|&i| !done[i] && windows[i].start <= k && k < windows[i].end) {
                if width > 0.0 && drive.gap < width + 0.015 {
                    let t = k as f64 * dt_frame;
                    let mut w = World::new(Vec3([0.0, 0.0, -9.81]), wp.opts);
                    w.add_static(Arc::new(ContactGeometry::Plane { point: Vec3([0.0, 0.0, wp.table_z]), normal: Vec3([0.0, 0.0, 1.0]) }), PLA_FRICTION);
                    let win = windows[wi];
                    // The estimated pose puts the part exactly on the table; start 0.5 mm above it to settle.
                    let lift = Vec3([0.0, 0.0, 5e-4]);
                    w.add_body(part.body.clone(), WPose::new(win.rot, win.pos + win.rot.mul_vec(part.com) + lift), Vec3::ZERO, Vec3::ZERO);
                    let pads = pad_poses(t, drive.gap);
                    for (i, pose) in pads.iter().enumerate() {
                        let other = pads[1 - i].t - pose.t;
                        let inner = other.dot(pose.r.col(2)).signum();
                        let kid = w.add_kinematic(Vec::new(), None, friction, 0.0, *pose);
                        let mut m = pad_block(wp.pad_e, inner);
                        let attach = m.rest_pos.iter().zip(&m.pinned).map(|(r, &pin)| if pin { Some((kid, *r)) } else { None }).collect();
                        for i in 0..m.pos.len() {
                            m.pos[i] = pose.apply(m.rest_pos[i]);
                        }
                        w.add_fem(m, attach);
                    }
                    w.time = t;
                    if w.min_gap() <= 0.0 {
                        let worst = w.contacts().into_iter().min_by(|a, b| a.gap.total_cmp(&b.gap)).expect("contacts");
                        panic!("World replay window {wi} at frame {k} starts overlapping: {worst:?}");
                    }
                    active = Some((w, wi));
                }
            }
        }
        for s in 0..substeps {
            let t = (k as f64 + s as f64 / substeps as f64) * dt_frame;
            let td = t - p.delay_s;
            let ki = if td <= 0.0 { 0 } else { ((td / dt_frame).floor() as usize).min(n - 1) };
            let target = frames[ki].cmd * p.stroke_m;
            match active.as_mut() {
                None => {
                    drive.step(target, None, dt);
                }
                Some((w, _)) => {
                    let f = pad_forces(w);
                    if target < drive.gap && f[0].min(f[1]) >= p.force_n {
                        drive.vel = 0.0; // stalled at the force limit
                    } else {
                        drive.step(target, None, dt);
                    }
                    let pads = pad_poses(t + dt, drive.gap);
                    for (i, pose) in pads.iter().enumerate() {
                        w.set_kinematic_target(i, *pose, w.time + dt);
                    }
                    let (t0, steps0) = (Instant::now(), w.stats.steps);
                    let t_end = w.time + dt;
                    w.advance_to(t_end);
                    out.world_s += t0.elapsed().as_secs_f64();
                    out.world_steps += w.stats.steps - steps0;
                }
            }
        }
        let mut held = false;
        let mut finished = false;
        if let Some((w, wi)) = active.as_ref() {
            out.world_frames += 1;
            let f = pad_forces(w);
            held = f[0] > 0.5 && f[1] > 0.5;
            let released = !held && drive.gap > width + 0.005;
            finished = k + 1 >= windows[*wi].end || (released && k > windows[*wi].start + 1 && frames[k].cmd * p.stroke_m > drive.gap);
        }
        if finished {
            let (_, wi) = active.take().expect("active window");
            done[wi] = true;
        }
        out.opening.push(drive.gap / p.stroke_m);
        out.held.push(held);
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
