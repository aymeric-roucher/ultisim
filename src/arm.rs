//! UR12e kinematics, read from rc_engine/assets/ur12e/ur12e.xml (same numbers as ur12e.urdf), plus
//! the Reality Check tool chain (tool0 -> team bracket -> Robotiq 2F-140 base) from rc_engine/embodiment.py.
//! The arm is a prescribed body: measured joints in, link and tool poses out (no arm dynamics).

use crate::math::{Mat3, Vec3};

/// Rigid transform x_parent = rot * x_child + pos.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub rot: Mat3,
    pub pos: Vec3,
}

impl Pose {
    pub const IDENTITY: Pose = Pose { rot: Mat3::IDENTITY, pos: Vec3::ZERO };

    /// MuJoCo-style (pos, quat w x y z); the quaternion is normalised as MuJoCo's compiler does.
    pub fn from_pos_quat(pos: [f64; 3], quat: [f64; 4]) -> Pose {
        Pose { rot: quat_to_mat(quat), pos: Vec3(pos) }
    }

    pub fn mul(&self, o: &Pose) -> Pose {
        Pose { rot: self.rot.mul_mat(o.rot), pos: self.rot.mul_vec(o.pos) + self.pos }
    }

    pub fn apply(&self, p: Vec3) -> Vec3 {
        self.rot.mul_vec(p) + self.pos
    }

    pub fn inverse(&self) -> Pose {
        let rt = self.rot.transpose();
        Pose { rot: rt, pos: -rt.mul_vec(self.pos) }
    }
}

pub fn quat_to_mat(q: [f64; 4]) -> Mat3 {
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    assert!(n > 0.0, "zero quaternion");
    let (w, x, y, z) = (q[0] / n, q[1] / n, q[2] / n, q[3] / n);
    Mat3([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ])
}

/// Rotation about a unit axis (Rodrigues).
pub fn axis_angle(axis: Vec3, angle: f64) -> Mat3 {
    let (s, c) = angle.sin_cos();
    let [x, y, z] = axis.0;
    let t = 1.0 - c;
    Mat3([
        [c + x * x * t, x * y * t - z * s, x * z * t + y * s],
        [y * x * t + z * s, c + y * y * t, y * z * t - x * s],
        [z * x * t - y * s, z * y * t + x * s, c + z * z * t],
    ])
}

/// base_link -> base_link_inertia, then the six joint bodies (pos, quat in the parent body);
/// every UR12e joint is a hinge about its body's local z at the body origin.
const BASE_INERTIA: ([f64; 3], [f64; 4]) = ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]);
const LINKS: [([f64; 3], [f64; 4]); 6] = [
    ([0.0, 0.0, 0.1807], [1.0, 0.0, 0.0, 0.0]),
    ([0.0, 0.0, 0.0], [0.707107, 0.707107, 0.0, 0.0]),
    ([-0.6127, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]),
    ([-0.57155, 0.0, 0.17415], [1.0, 0.0, 0.0, 0.0]),
    ([0.0, -0.11985, -2.45816e-11], [0.707107, 0.707107, 0.0, 0.0]),
    ([0.0, 0.11655, -2.39048e-11], [0.707107, -0.707107, 0.0, 0.0]),
];
/// wrist_3 -> flange -> tool0.
const FLANGE: [f64; 4] = [0.5, -0.5, -0.5, -0.5];
const TOOL0: [f64; 4] = [0.5, 0.5, 0.5, 0.5];

/// tool0 -> Robotiq 2F-140 `base_mount` body (embodiment.py: tool_mount Rz(7pi/8), 24.4 mm bracket
/// spacer, 2f140.xml base_mount z 7 mm).
pub fn tool0_to_gripper_mount() -> Pose {
    let yaw = 7.0 * std::f64::consts::PI / 8.0;
    let mount = Pose::from_pos_quat([0.0; 3], [(yaw / 2.0).cos(), 0.0, 0.0, (yaw / 2.0).sin()]);
    let spacer = Pose::from_pos_quat([0.0, 0.0, 0.0244], [1.0, 0.0, 0.0, 0.0]);
    let base_mount = Pose::from_pos_quat([0.0, 0.0, 0.007], [1.0, 0.0, 0.0, 0.0]);
    mount.mul(&spacer).mul(&base_mount)
}

/// 2f140.xml: `base` in `base_mount`, z 3.8 mm with quat (1, 0, 0, -1).
const GRIPPER_BASE_IN_MOUNT: ([f64; 3], [f64; 4]) = ([0.0, 0.0, 0.0038], [1.0, 0.0, 0.0, -1.0]);

/// tool0 -> Robotiq 2F-140 `base` body.
pub fn tool0_to_gripper_base() -> Pose {
    tool0_to_gripper_mount().mul(&Pose::from_pos_quat(GRIPPER_BASE_IN_MOUNT.0, GRIPPER_BASE_IN_MOUNT.1))
}

/// MuJoCo body names of `arm_body_poses`, in order.
pub const ARM_BODIES: [&str; 11] = [
    "base_link_inertia",
    "shoulder_link",
    "upper_arm_link",
    "forearm_link",
    "wrist_1_link",
    "wrist_2_link",
    "wrist_3_link",
    "flange",
    "tool0",
    "gripper/base_mount",
    "gripper/base",
];

/// Pose in the UR base_link frame of every rigid arm body, in `ARM_BODIES` order (what a renderer
/// needs to pose the arm meshes and the wrist camera).
pub fn arm_body_poses(q: &[f64; 6]) -> [Pose; 11] {
    let mut out = [Pose::IDENTITY; 11];
    let mut cur = Pose::from_pos_quat(BASE_INERTIA.0, BASE_INERTIA.1);
    out[0] = cur;
    for (i, (p, quat)) in LINKS.iter().enumerate() {
        cur = cur.mul(&Pose::from_pos_quat(*p, *quat));
        cur.rot = cur.rot.mul_mat(Mat3::rot_z(q[i]));
        out[1 + i] = cur;
    }
    out[7] = cur.mul(&Pose::from_pos_quat([0.0; 3], FLANGE));
    out[8] = out[7].mul(&Pose::from_pos_quat([0.0; 3], TOOL0));
    out[9] = out[8].mul(&tool0_to_gripper_mount());
    out[10] = out[9].mul(&Pose::from_pos_quat(GRIPPER_BASE_IN_MOUNT.0, GRIPPER_BASE_IN_MOUNT.1));
    out
}

/// World (UR base_link) poses of the six joint bodies after their rotation, then tool0.
pub fn ur12e_fk(q: &[f64; 6]) -> [Pose; 7] {
    let mut out = [Pose::IDENTITY; 7];
    let mut cur = Pose::from_pos_quat(BASE_INERTIA.0, BASE_INERTIA.1);
    for (i, (p, quat)) in LINKS.iter().enumerate() {
        cur = cur.mul(&Pose::from_pos_quat(*p, *quat));
        cur.rot = cur.rot.mul_mat(Mat3::rot_z(q[i]));
        out[i] = cur;
    }
    out[6] = cur
        .mul(&Pose::from_pos_quat([0.0; 3], FLANGE))
        .mul(&Pose::from_pos_quat([0.0; 3], TOOL0));
    out
}

pub fn tool0_pose(q: &[f64; 6]) -> Pose {
    ur12e_fk(q)[6]
}

pub fn gripper_base_pose(q: &[f64; 6]) -> Pose {
    tool0_pose(q).mul(&tool0_to_gripper_base())
}

/// Geometric Jacobian of a point rigidly attached to the last link, in world coordinates:
/// rows 0..3 linear velocity, rows 3..6 angular velocity; column j is joint j.
pub fn geometric_jacobian(q: &[f64; 6], point: Vec3) -> [[f64; 6]; 6] {
    let frames = ur12e_fk(q);
    let mut j = [[0.0; 6]; 6];
    for (c, f) in frames[..6].iter().enumerate() {
        let z = f.rot.col(2);
        let lin = z.cross(point - f.pos);
        for r in 0..3 {
            j[r][c] = lin.0[r];
            j[r + 3][c] = z.0[r];
        }
    }
    j
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(path: &str) -> Vec<Vec<f64>> {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        text.lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| l.split_whitespace().map(|v| v.parse::<f64>().unwrap()).collect())
            .collect()
    }

    fn max_rot_err(a: Mat3, b: &[f64]) -> f64 {
        (0..9).map(|k| (a.0[k / 3][k % 3] - b[k]).abs()).fold(0.0, f64::max)
    }

    /// MuJoCo 4.0.1 on the rc_engine robot model (benchmarks/real_reality_check.py --write-fixtures),
    /// 40 random joint vectors: tool0 and the gripper base within 1e-5 m (0.01 mm), body Jacobian too.
    #[test]
    fn fk_and_jacobian_match_mujoco() {
        let data = rows(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ur12e_fk_mujoco.txt"));
        assert_eq!(data.len(), 40);
        let (mut pos_err, mut rot_err, mut jac_err): (f64, f64, f64) = (0.0, 0.0, 0.0);
        for r in &data {
            let q: [f64; 6] = r[0..6].try_into().unwrap();
            let t = tool0_pose(&q);
            let g = gripper_base_pose(&q);
            pos_err = pos_err.max((t.pos - Vec3([r[6], r[7], r[8]])).norm());
            pos_err = pos_err.max((g.pos - Vec3([r[18], r[19], r[20]])).norm());
            rot_err = rot_err.max(max_rot_err(t.rot, &r[9..18])).max(max_rot_err(g.rot, &r[21..30]));
            let jac = geometric_jacobian(&q, t.pos);
            for k in 0..18 {
                let (row, col) = (k / 6, k % 6);
                jac_err = jac_err.max((jac[row][col] - r[30 + k]).abs());
                jac_err = jac_err.max((jac[row + 3][col] - r[48 + k]).abs());
            }
        }
        println!("UR12e vs MuJoCo: pos {pos_err:.3e} m, rot {rot_err:.3e}, jac {jac_err:.3e}");
        assert!(pos_err < 1e-5, "pos err {pos_err}");
        assert!(rot_err < 1e-5, "rot err {rot_err}");
        assert!(jac_err < 1e-5, "jac err {jac_err}");
    }

    /// Every rigid arm body (base_link_inertia .. gripper base) against MuJoCo 4.0.1 world poses
    /// (benchmarks/real_reality_check.py write_link_fixture, 20 random joint vectors): under 0.01 mm.
    #[test]
    fn every_arm_body_matches_mujoco() {
        let data = rows(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ur12e_links_mujoco.txt"));
        assert_eq!(data.len(), 20);
        let (mut pos_err, mut rot_err): (f64, f64) = (0.0, 0.0);
        for r in &data {
            let q: [f64; 6] = r[0..6].try_into().unwrap();
            for (b, pose) in arm_body_poses(&q).iter().enumerate() {
                let o = 6 + b * 12;
                pos_err = pos_err.max((pose.pos - Vec3([r[o], r[o + 1], r[o + 2]])).norm());
                rot_err = rot_err.max(max_rot_err(pose.rot, &r[o + 3..o + 12]));
            }
        }
        println!("UR12e bodies vs MuJoCo: pos {pos_err:.3e} m, rot {rot_err:.3e}");
        assert!(pos_err < 1e-5, "pos err {pos_err}");
        assert!(rot_err < 1e-5, "rot err {rot_err}");
    }
}
