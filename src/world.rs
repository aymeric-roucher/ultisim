//! Monolithic incremental-potential World: affine bodies, Stable Neo-Hookean FEM meshes,
//! kinematic (prescribed-pose) bodies and static shapes, coupled through IPC barrier contact and
//! lagged elastoplastic friction in ONE Newton solve per step, with a global conservative
//! advancement (continuous collision) line search, adaptive time stepping and multi-fidelity
//! switching for bodies far from any contact.
//!
//! Degrees of freedom are stored flat as 3-vectors ("blocks"): each affine body owns 4 blocks
//! (translation p, then the 3 columns of A), each FEM node owns 1 block. A world point of a body
//! with local coordinates l is p + l0 a0 + l1 a1 + l2 a2, so every contact Jacobian is a short list
//! of (block, scalar) pairs times a world 3-vector.

use std::collections::HashMap;
use std::sync::Arc;
use std::thread;

use crate::abd::{ortho_energy_grad_hess, AffineBody};
use crate::fem::FemMesh;
use crate::ipc::{ipc_barrier, ipc_friction, ContactGeometry, FrictionParams};
use crate::math::{project_sym_psd_rel, Mat3, Vec3};
use crate::solver::{pcg_block, solve_dense_lu, solve_dense_spd_strict, BlockCsr, GroupPrecond};

/// Pluggable contact shape: signed distance (positive outside the solid) and unit outward normal,
/// both in the shape's own local frame. Mesh distance fields from the geometry track implement this.
pub trait Sdf: Send + Sync + std::fmt::Debug {
    fn sdf(&self, p: Vec3) -> (f64, Vec3);

    /// Smooth pieces (distance, normal) whose minimum is `sdf`. The barrier is summed over the pieces, so
    /// a shape with a concave corner must give each side of the corner as its own piece: the minimum of
    /// two distances has a kink on the corner's bisector, where a barrier on it rises on both sides and
    /// Newton's line search cannot move. Default: the field is one piece.
    fn pieces(&self, p: Vec3, f: &mut dyn FnMut(f64, Vec3)) {
        let (d, n) = self.sdf(p);
        f(d, n)
    }
}

impl Sdf for ContactGeometry {
    fn sdf(&self, p: Vec3) -> (f64, Vec3) {
        self.signed_distance_and_normal(p)
    }

    fn pieces(&self, p: Vec3, f: &mut dyn FnMut(f64, Vec3)) {
        self.smooth_pieces(p, f)
    }
}

/// Solid finite cylinder along local z, centred at the origin.
#[derive(Clone, Copy, Debug)]
pub struct CylinderZ {
    pub radius: f64,
    pub half_len: f64,
}

impl Sdf for CylinderZ {
    fn sdf(&self, p: Vec3) -> (f64, Vec3) {
        let r = (p.0[0] * p.0[0] + p.0[1] * p.0[1]).sqrt();
        let radial = if r > 1e-15 {
            Vec3::new(p.0[0] / r, p.0[1] / r, 0.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let axial = Vec3::new(0.0, 0.0, if p.0[2] >= 0.0 { 1.0 } else { -1.0 });
        let qr = r - self.radius;
        let qz = p.0[2].abs() - self.half_len;
        if qr > 0.0 && qz > 0.0 {
            let d = (qr * qr + qz * qz).sqrt();
            (d, (radial * qr + axial * qz) * (1.0 / d))
        } else if qr > qz {
            (qr, radial)
        } else {
            (qz, axial)
        }
    }
}

/// Solid box with half extents, centred at the origin.
#[derive(Clone, Copy, Debug)]
pub struct BoxShape {
    pub half: Vec3,
}

impl Sdf for BoxShape {
    fn sdf(&self, p: Vec3) -> (f64, Vec3) {
        let mut q = [0.0; 3];
        let mut s = [0.0; 3];
        for k in 0..3 {
            q[k] = p.0[k].abs() - self.half.0[k];
            s[k] = if p.0[k] >= 0.0 { 1.0 } else { -1.0 };
        }
        let out = Vec3::new(q[0].max(0.0) * s[0], q[1].max(0.0) * s[1], q[2].max(0.0) * s[2]);
        let on = out.norm();
        if on > 0.0 {
            return (on, out * (1.0 / on));
        }
        let k = (0..3)
            .max_by(|&a, &b| q[a].partial_cmp(&q[b]).expect("finite"))
            .expect("3 axes");
        let mut n = Vec3::ZERO;
        n.0[k] = s[k];
        (q[k], n)
    }
}

/// Rigid pose x_world = r * x_local + t.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub r: Mat3,
    pub t: Vec3,
}

impl Pose {
    pub const IDENTITY: Self = Self {
        r: Mat3::IDENTITY,
        t: Vec3::ZERO,
    };

    pub fn new(r: Mat3, t: Vec3) -> Self {
        Self { r, t }
    }

    #[inline]
    pub fn apply(&self, l: Vec3) -> Vec3 {
        self.r.mul_vec(l) + self.t
    }

    #[inline]
    pub fn inv_apply(&self, x: Vec3) -> Vec3 {
        self.r.transpose().mul_vec(x - self.t)
    }

    /// Composition: apply `o`, then `self`.
    pub fn mul(&self, o: &Pose) -> Pose {
        Pose { r: self.r.mul_mat(o.r), t: self.r.mul_vec(o.t) + self.t }
    }

    pub fn inverse(&self) -> Pose {
        let rt = self.r.transpose();
        Pose { r: rt, t: -rt.mul_vec(self.t) }
    }

    /// Geodesic interpolation (screw-free: rotation by slerp, translation linear).
    pub fn lerp(a: &Pose, b: &Pose, s: f64) -> Pose {
        let w = a.r.transpose().mul_mat(b.r).log_so3();
        Pose {
            r: a.r.mul_mat(Mat3::exp_so3(w * s)),
            t: a.t + (b.t - a.t) * s,
        }
    }

    /// Upper bound on the displacement of any point within `radius` of the origin when moving a -> b.
    pub fn motion_bound(a: &Pose, b: &Pose, radius: f64) -> f64 {
        let ang = a.r.transpose().mul_mat(b.r).log_so3().norm();
        (b.t - a.t).norm() + ang * radius
    }
}

/// Affine body description. `second_moments` are S_k = integral of rho * X_k^2 over the body
/// (the ABD mass matrix diagonal), NOT the inertia tensor; use `Body::from_inertia` to convert.
#[derive(Clone, Debug)]
pub struct Body {
    pub mass: f64,
    pub second_moments: [f64; 3],
    pub volume: f64,
    pub kappa_ortho: f64,
    pub samples: Arc<Vec<Vec3>>,
    pub shape: Option<Arc<dyn Sdf>>,
    /// Friction applied when other points touch this body's shape.
    pub friction: FrictionParams,
    /// Radius bounding the samples and shape (used for motion bounds and error scaling).
    pub radius: f64,
}

impl Body {
    /// Build from principal inertia tensor diagonal (Ixx, Iyy, Izz) about the centre of mass.
    pub fn from_inertia(
        mass: f64,
        inertia: [f64; 3],
        volume: f64,
        kappa_ortho: f64,
        samples: Vec<Vec3>,
        shape: Option<Arc<dyn Sdf>>,
        friction: FrictionParams,
        radius: f64,
    ) -> Self {
        let [ix, iy, iz] = inertia;
        let s = [0.5 * (iy + iz - ix), 0.5 * (ix + iz - iy), 0.5 * (ix + iy - iz)];
        assert!(
            s.iter().all(|&v| v > 0.0),
            "Body::from_inertia: inertia {inertia:?} violates the triangle inequality"
        );
        let r_samples = samples.iter().map(|p| p.norm()).fold(0.0, f64::max);
        assert!(radius >= r_samples, "Body radius {radius} smaller than sample extent {r_samples}");
        Self {
            mass,
            second_moments: s,
            volume,
            kappa_ortho,
            samples: Arc::new(samples),
            shape,
            friction,
            radius,
        }
    }

    fn block_mass(&self, k: usize) -> f64 {
        if k == 0 {
            self.mass
        } else {
            self.second_moments[k - 1]
        }
    }
}

/// Body whose pose is prescribed over time (arm links, gripper fingers). It has no DOFs; it can
/// carry contact samples (touching dynamic shapes) and a shape (touched by dynamic points).
#[derive(Clone, Debug)]
pub struct Kinematic {
    pub samples: Arc<Vec<Vec3>>,
    pub shape: Option<Arc<dyn Sdf>>,
    pub friction: FrictionParams,
    pub radius: f64,
    pub pose: Pose,
    target: Pose,
    t_target: f64,
}

#[derive(Clone, Debug)]
pub struct FemBody {
    /// Rest data and material; positions live in World::x.
    pub mesh: Arc<FemMesh>,
    /// For pinned nodes: Some((kinematic index, local point)) makes the node follow that body.
    pub attach: Vec<Option<(usize, Vec3)>>,
    pub contact_nodes: Arc<Vec<usize>>,
    offset: usize,
}

#[derive(Clone, Debug)]
pub struct StaticShape {
    pub shape: Arc<dyn Sdf>,
    pub friction: FrictionParams,
}

/// Cartesian impedance: a spring with per-axis (world) stiffness from an affine body's origin to a
/// kinematic body's origin, plus a damper on the body's origin velocity (energy 0.5 c/h |p - p_n|^2).
#[derive(Clone, Copy, Debug)]
pub struct Spring {
    pub body: usize,
    pub kin: usize,
    pub stiffness: Vec3,
    pub damping: f64,
}

/// External load on an affine body (a force- or admittance-controlled tool): a wrench in the world frame
/// at the body origin, held over each step, and a viscous damper to the world on the origin velocity and
/// on the angular velocity. Step potential: -f . p - (0.5 [tau]x A_n) : A + 0.5 (c_lin / h) |p - p_n|^2
/// + 0.5 (c_ang / (2 h)) |A - A_n|_F^2. The torque's generalized force on A is lagged at the step start
/// A_n (its Frobenius pairing with dA = [dtheta]x A gives tau . dtheta), and |[w]x A|_F^2 = 2 |w|^2.
/// Set `force` and `torque` in `World::drives` between `advance_to` calls to follow a command.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drive {
    pub body: usize,
    pub force: Vec3,
    pub torque: Vec3,
    pub lin_damping: f64,
    pub ang_damping: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointSrc {
    Body { b: usize, local: Vec3 },
    Kin { k: usize, local: Vec3 },
    Fem { f: usize, node: usize },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShapeSrc {
    Static(usize),
    Kin(usize),
    Body(usize),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Precond {
    /// Inverse of each 3x3 diagonal block.
    Jacobi3,
    /// Exact inverse of each affine body's 12x12 diagonal block (3x3 for FEM nodes).
    BodyBlock,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LinearSolver {
    /// Dense Cholesky of the assembled Newton matrix (reference).
    Dense,
    /// Sparse preconditioned conjugate gradient (inexact Newton).
    Pcg {
        rel_tol: f64,
        max_iters: usize,
        precond: Precond,
    },
}

/// Where the Newton solve of each step starts. The converged step must not depend on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NewtonStart {
    /// The previous state x_n.
    Previous,
    /// The inertial predictor x_n + h v_n + h^2 g, cut back by continuous collision to stay feasible.
    Predictor,
    /// Half the predictor plus a fixed horizontal offset per block (test of start independence).
    Perturbed,
}

#[derive(Clone, Copy, Debug)]
pub struct SolverOptions {
    /// Barrier activation distance (m).
    pub d_hat: f64,
    pub dt_max: f64,
    pub dt_min: f64,
    /// Adaptive steps with backward Euler local error control; if false, fixed dt_max.
    pub adaptive_dt: bool,
    /// Local truncation error tolerance (m) for adaptive stepping.
    pub err_tol: f64,
    /// Newton stops when ||dq||_inf / dt < newton_tol_v (m/s; affine DOFs scaled by body radius).
    pub newton_tol_v: f64,
    pub max_newton: usize,
    pub linear: LinearSolver,
    /// Friction normal-force lagging passes per step (1 = normal force lagged from step start).
    pub friction_passes: usize,
    /// Multi-fidelity: Some(margin) switches bodies farther than `margin` from everything to the
    /// closed-form free-flight update (enter fine below margin, leave above 2 * margin).
    pub multi_fidelity: Option<f64>,
    pub newton_start: NewtonStart,
    /// Barrier stiffness adaptation (gradient balance at first contact, doubling at close gaps).
    /// Off for differentiable trajectories: kappa is then a parameter that stays as set.
    pub adaptive_kappa: bool,
    /// Rounds of the kinematic homotopy per step before the step fails as blocked.
    pub max_kin_rounds: usize,
}

impl SolverOptions {
    /// Fast production configuration.
    pub fn fast() -> Self {
        Self {
            d_hat: 2.0e-5,
            dt_max: 0.02,
            dt_min: 1.0e-6,
            adaptive_dt: true,
            err_tol: 2.0e-4,
            newton_tol_v: 1.0e-6,
            max_newton: 40,
            linear: LinearSolver::Pcg {
                rel_tol: 1e-4,
                max_iters: 200,
                precond: Precond::BodyBlock,
            },
            friction_passes: 1,
            multi_fidelity: Some(5.0e-3),
            newton_start: NewtonStart::Previous,
            adaptive_kappa: true,
            max_kin_rounds: 32,
        }
    }

    /// Full-fine reference: small fixed step, dense direct solve, tight Newton, iterated friction.
    pub fn reference() -> Self {
        Self {
            d_hat: 2.0e-5,
            dt_max: 1.0e-3,
            dt_min: 1.0e-6,
            adaptive_dt: false,
            err_tol: 2.0e-4,
            newton_tol_v: 5.0e-7,
            max_newton: 80,
            linear: LinearSolver::Dense,
            friction_passes: 3,
            multi_fidelity: None,
            newton_start: NewtonStart::Previous,
            adaptive_kappa: true,
            max_kin_rounds: 32,
        }
    }
}

impl SolverOptions {
    /// Parse `key=value` overrides on top of a base ("base=fast" or "base=reference", default fast).
    /// Keys: d_hat, dt_max, dt_min, adaptive_dt (0/1), err_tol, newton_tol_v, max_newton,
    /// linear (dense|pcg), pcg_tol, pcg_max_iters, precond (jacobi3|body_block),
    /// friction_passes, multi_fidelity (margin in m, 0 = off), newton_start
    /// (previous|predictor|perturbed), adaptive_kappa (0/1), max_kin_rounds. Unknown keys panic.
    pub fn from_kv<S: AsRef<str>>(args: &[S]) -> Self {
        let mut o = Self::fast();
        let kv: Vec<(String, String)> = args
            .iter()
            .map(|a| {
                let a = a.as_ref();
                let (k, v) = a.split_once('=').unwrap_or_else(|| panic!("option {a:?} is not key=value"));
                (k.to_string(), v.to_string())
            })
            .collect();
        for (k, v) in &kv {
            if k == "base" {
                o = match v.as_str() {
                    "fast" => Self::fast(),
                    "reference" => Self::reference(),
                    other => panic!("unknown base {other:?}"),
                };
            }
        }
        let f = |v: &str| -> f64 { v.parse::<f64>().unwrap_or_else(|_| panic!("bad number {v:?}")) };
        for (k, v) in &kv {
            let (pcg_tol, pcg_max, pre) = match o.linear {
                LinearSolver::Pcg { rel_tol, max_iters, precond } => (rel_tol, max_iters, precond),
                LinearSolver::Dense => (1e-4, 200, Precond::BodyBlock),
            };
            match k.as_str() {
                "base" => {}
                "d_hat" => o.d_hat = f(v),
                "dt_max" => o.dt_max = f(v),
                "dt_min" => o.dt_min = f(v),
                "adaptive_dt" => o.adaptive_dt = f(v) != 0.0,
                "err_tol" => o.err_tol = f(v),
                "newton_tol_v" => o.newton_tol_v = f(v),
                "max_newton" => o.max_newton = f(v) as usize,
                "friction_passes" => o.friction_passes = f(v) as usize,
                "multi_fidelity" => o.multi_fidelity = if f(v) > 0.0 { Some(f(v)) } else { None },
                "adaptive_kappa" => o.adaptive_kappa = f(v) != 0.0,
                "max_kin_rounds" => o.max_kin_rounds = f(v) as usize,
                "newton_start" => {
                    o.newton_start = match v.as_str() {
                        "previous" => NewtonStart::Previous,
                        "predictor" => NewtonStart::Predictor,
                        "perturbed" => NewtonStart::Perturbed,
                        other => panic!("unknown newton_start {other:?}"),
                    }
                }
                "linear" => {
                    o.linear = match v.as_str() {
                        "dense" => LinearSolver::Dense,
                        "pcg" => LinearSolver::Pcg { rel_tol: pcg_tol, max_iters: pcg_max, precond: pre },
                        other => panic!("unknown linear solver {other:?}"),
                    }
                }
                "pcg_tol" | "pcg_max_iters" | "precond" => {
                    let LinearSolver::Pcg { rel_tol, max_iters, precond } = &mut o.linear else {
                        panic!("{k} requires linear=pcg (pass linear=pcg first)");
                    };
                    match k.as_str() {
                        "pcg_tol" => *rel_tol = f(v),
                        "pcg_max_iters" => *max_iters = f(v) as usize,
                        _ => {
                            *precond = match v.as_str() {
                                "jacobi3" => Precond::Jacobi3,
                                "body_block" => Precond::BodyBlock,
                                other => panic!("unknown preconditioner {other:?}"),
                            }
                        }
                    }
                }
                other => panic!("unknown solver option {other:?}"),
            }
        }
        o
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub steps: usize,
    pub rejected: usize,
    pub newton_iters: usize,
    pub linear_iters: usize,
    pub coarse_body_steps: usize,
    pub fine_body_steps: usize,
    pub min_gap: f64,
}

#[derive(Debug)]
pub enum StepError {
    NewtonNotConverged { iters: usize, residual_v: f64 },
    LineSearchFailed,
    NonDescent { dir_deriv: f64 },
    KinematicBlocked { reached: f64 },
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ContactInfo {
    pub point: PointSrc,
    pub shape: ShapeSrc,
    pub gap: f64,
    /// Barrier normal force magnitude kappa * |b'(d)| * |grad d|.
    pub force: f64,
    pub normal: Vec3,
}

#[derive(Clone, Copy)]
struct Jac {
    blocks: [usize; 8],
    coeffs: [f64; 8],
    n: usize,
}

impl Jac {
    fn new() -> Self {
        Self {
            blocks: [0; 8],
            coeffs: [0.0; 8],
            n: 0,
        }
    }
    fn push(&mut self, b: usize, c: f64) {
        self.blocks[self.n] = b;
        self.coeffs[self.n] = c;
        self.n += 1;
    }
}

#[derive(Clone, Copy)]
struct FricTerm {
    pair: usize,
    lambda: f64,
    n: Vec3,
    anchor: Vec3,
    /// Lagged slip speed that selected mu on the Stribeck curve.
    slip_speed: f64,
    params: FrictionParams,
}

/// How lagged friction quantities depend on the step-start state in a differentiated trajectory.
/// In both modes the friction anchors are part of the differentiated state (fresh anchors depend
/// on the step-start state, carried ones on the return mapping), and the set of friction contacts
/// of each step is fixed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LagMode {
    /// Normal force, normal and Stribeck slip speed are constants of each step (mu keeps its
    /// dependence on the friction parameter).
    Frozen,
    /// Normal force, normal and Stribeck slip speed are functions of the step-start state and
    /// of the parameters (kappa scales the normal force).
    Differentiated,
}

/// Parameters a trajectory can be differentiated with respect to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Param {
    /// Friction of a shape: mu_static and mu_kinetic scaled together; the value is mu_static.
    Friction(ShapeSrc),
    /// Barrier stiffness kappa (requires adaptive_kappa = false).
    Kappa,
    /// Mass of a body at fixed shape of its mass distribution (second moments scale with it).
    Mass(usize),
}

#[derive(Clone)]
struct TapeStep {
    h: f64,
    all_free: bool,
    /// Per friction term: its anchor was carried from the previous step (else fresh at x_prev).
    carried: Vec<bool>,
    x_prev: Vec<Vec3>,
    v_prev: Vec<Vec3>,
    kp0: Vec<Pose>,
    kp1: Vec<Pose>,
    fric: Vec<FricTerm>,
    /// The drives as they were during this step (their wrench is set between steps).
    drives: Vec<Drive>,
    x_new: Vec<Vec3>,
}

/// Friction terms recorded along a trajectory, replayable into another run (for checking the
/// adjoint against finite differences of the same lagged model).
#[derive(Clone)]
pub struct LagTape(Arc<Vec<Vec<FricTerm>>>);

struct StepCtx {
    h: f64,
    x_tilde: Vec<Vec3>,
    /// Step-start positions x_n: the dampers and the lagged torque of springs and drives refer to them.
    x_prev: Vec<Vec3>,
    drives: Vec<Drive>,
    free: Vec<bool>,
    kin_pose: Vec<Pose>,
    fric: Vec<FricTerm>,
    /// Step-start distance and shape-local point of every pair (see `World::pair_refs`).
    far: Vec<(f64, Vec3)>,
}

/// Everything `advance_to` changes: with the World's static data (bodies, shapes, options) it
/// determines the future exactly. `World::restore(snapshot)` then stepping replays bit for bit.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldState {
    pub x: Vec<Vec3>,
    pub v: Vec<Vec3>,
    pub time: f64,
    pub dt: f64,
    pub kappa: f64,
    kappa_balanced: bool,
    fine: Vec<bool>,
    anchors: HashMap<usize, Vec3>,
    /// Per kinematic body: (pose, target, t_target).
    kin: Vec<(Pose, Pose, f64)>,
    pub stats: Stats,
}

impl WorldState {
    /// Heap + inline bytes of this state (hash map counted at its bucket capacity).
    pub fn bytes(&self) -> usize {
        use std::mem::size_of;
        size_of::<Self>()
            + (self.x.capacity() + self.v.capacity()) * size_of::<Vec3>()
            + self.fine.capacity()
            + self.anchors.capacity() * (size_of::<(usize, Vec3)>() + 1)
            + self.kin.capacity() * size_of::<(Pose, Pose, f64)>()
    }
}

#[derive(Clone)]
pub struct World {
    pub bodies: Vec<Body>,
    pub kinematics: Vec<Kinematic>,
    pub fems: Vec<FemBody>,
    pub statics: Vec<StaticShape>,
    pub springs: Vec<Spring>,
    pub drives: Vec<Drive>,
    /// Flat DOF blocks: 4 per body, then FEM nodes.
    pub x: Vec<Vec3>,
    pub v: Vec<Vec3>,
    pub time: f64,
    pub gravity: Vec3,
    pub opts: SolverOptions,
    pub kappa: f64,
    kappa_min: f64,
    kappa_balanced: bool,
    /// Current adaptive step size.
    pub dt: f64,
    fine: Vec<bool>,
    anchors: HashMap<usize, Vec3>,
    points: Arc<Vec<PointSrc>>,
    pairs: Arc<Vec<(usize, ShapeSrc)>>,
    pub stats: Stats,
    tape: Option<Vec<TapeStep>>,
    replay: Option<(LagTape, LagMode, usize)>,
}

impl World {
    pub fn new(gravity: Vec3, opts: SolverOptions) -> Self {
        Self {
            bodies: Vec::new(),
            kinematics: Vec::new(),
            fems: Vec::new(),
            statics: Vec::new(),
            springs: Vec::new(),
            drives: Vec::new(),
            x: Vec::new(),
            v: Vec::new(),
            time: 0.0,
            gravity,
            opts,
            kappa: 0.0,
            kappa_min: 0.0,
            kappa_balanced: false,
            dt: opts.dt_max,
            fine: Vec::new(),
            anchors: HashMap::new(),
            points: Arc::new(Vec::new()),
            pairs: Arc::new(Vec::new()),
            stats: Stats {
                min_gap: f64::INFINITY,
                ..Default::default()
            },
            tape: None,
            replay: None,
        }
    }

    pub fn add_static(&mut self, shape: Arc<dyn Sdf>, friction: FrictionParams) -> usize {
        self.statics.push(StaticShape { shape, friction });
        self.rebuild();
        self.statics.len() - 1
    }

    pub fn add_body(&mut self, body: Body, pose: Pose, lin_vel: Vec3, ang_vel: Vec3) -> usize {
        assert!(self.fems.is_empty(), "add all bodies before FEM meshes");
        let b = self.bodies.len();
        self.x.push(pose.t);
        self.v.push(lin_vel);
        for c in 0..3 {
            let a = pose.r.col(c);
            self.x.push(a);
            self.v.push(ang_vel.cross(a));
        }
        self.bodies.push(body);
        self.fine.push(true);
        self.rebuild();
        b
    }

    pub fn add_kinematic(
        &mut self,
        samples: Vec<Vec3>,
        shape: Option<Arc<dyn Sdf>>,
        friction: FrictionParams,
        radius: f64,
        pose: Pose,
    ) -> usize {
        self.kinematics.push(Kinematic {
            samples: Arc::new(samples),
            shape,
            friction,
            radius,
            pose,
            target: pose,
            t_target: self.time,
        });
        self.rebuild();
        self.kinematics.len() - 1
    }

    /// Add an FEM mesh (initial positions/velocities from mesh.pos / mesh.vel). Pinned nodes with
    /// an attachment follow that kinematic body; other pinned nodes stay fixed.
    pub fn add_fem(&mut self, mesh: FemMesh, attach: Vec<Option<(usize, Vec3)>>) -> usize {
        assert_eq!(attach.len(), mesh.pos.len(), "attach must have one entry per node");
        for (i, a) in attach.iter().enumerate() {
            assert!(a.is_none() || mesh.pinned[i], "only pinned nodes can be attached");
        }
        let offset = self.x.len();
        self.x.extend_from_slice(&mesh.pos);
        self.v.extend_from_slice(&mesh.vel);
        let surface = surface_nodes(&mesh);
        let contact_nodes: Vec<usize> = surface.into_iter().filter(|&i| !mesh.pinned[i]).collect();
        self.fems.push(FemBody {
            mesh: Arc::new(mesh),
            attach,
            contact_nodes: Arc::new(contact_nodes),
            offset,
        });
        self.rebuild();
        self.fems.len() - 1
    }

    /// Springs act only in the fine solve: multi-fidelity free flight would ignore them.
    pub fn add_spring(&mut self, spring: Spring) -> usize {
        assert!(self.opts.multi_fidelity.is_none(), "springs need multi_fidelity = None");
        assert!(spring.body < self.bodies.len() && spring.kin < self.kinematics.len(), "spring endpoints must exist");
        self.springs.push(spring);
        self.springs.len() - 1
    }

    /// Drives act only in the fine solve: multi-fidelity free flight would ignore them.
    pub fn add_drive(&mut self, drive: Drive) -> usize {
        assert!(self.opts.multi_fidelity.is_none(), "drives need multi_fidelity = None");
        assert!(drive.body < self.bodies.len(), "drive body must exist");
        self.drives.push(drive);
        self.drives.len() - 1
    }

    pub fn set_kinematic_target(&mut self, k: usize, target: Pose, t_target: f64) {
        assert!(t_target > self.time, "kinematic target time must be in the future");
        let kin = &mut self.kinematics[k];
        kin.pose = kin_pose_at(kin, self.time, self.time);
        kin.target = target;
        kin.t_target = t_target;
    }

    pub fn body_pose_q(&self, b: usize) -> [f64; 12] {
        let mut q = [0.0; 12];
        for k in 0..4 {
            q[k * 3..k * 3 + 3].copy_from_slice(&self.x[4 * b + k].0);
        }
        q
    }

    pub fn body_pos(&self, b: usize) -> Vec3 {
        self.x[4 * b]
    }

    pub fn body_mat(&self, b: usize) -> Mat3 {
        AffineBody::mat_a(&self.body_pose_q(b))
    }

    pub fn fem_positions(&self, f: usize) -> &[Vec3] {
        let fb = &self.fems[f];
        &self.x[fb.offset..fb.offset + fb.mesh.pos.len()]
    }

    /// Flat copy of the dynamic state (positions then velocities, 3 numbers per block).
    pub fn state(&self) -> Vec<f64> {
        self.x.iter().chain(&self.v).flat_map(|b| b.0).collect()
    }

    fn rebuild(&mut self) {
        let mut points = Vec::new();
        for (b, body) in self.bodies.iter().enumerate() {
            for &local in body.samples.iter() {
                points.push(PointSrc::Body { b, local });
            }
        }
        for (k, kin) in self.kinematics.iter().enumerate() {
            for &local in kin.samples.iter() {
                points.push(PointSrc::Kin { k, local });
            }
        }
        for (f, fb) in self.fems.iter().enumerate() {
            for &node in fb.contact_nodes.iter() {
                points.push(PointSrc::Fem { f, node });
            }
        }
        let mut shapes = Vec::new();
        for s in 0..self.statics.len() {
            shapes.push(ShapeSrc::Static(s));
        }
        for (k, kin) in self.kinematics.iter().enumerate() {
            if kin.shape.is_some() {
                shapes.push(ShapeSrc::Kin(k));
            }
        }
        for (b, body) in self.bodies.iter().enumerate() {
            if body.shape.is_some() {
                shapes.push(ShapeSrc::Body(b));
            }
        }
        let mut pairs = Vec::new();
        for (pi, p) in points.iter().enumerate() {
            for &s in &shapes {
                let allowed = match (*p, s) {
                    (PointSrc::Body { b, .. }, ShapeSrc::Body(b2)) => b != b2,
                    (PointSrc::Kin { .. }, ShapeSrc::Body(_)) => true,
                    (PointSrc::Kin { .. }, _) => false,
                    (PointSrc::Fem { f, .. }, ShapeSrc::Kin(k)) => {
                        !self.fems[f].attach.iter().any(|a| matches!(a, Some((k2, _)) if *k2 == k))
                    }
                    _ => true,
                };
                if allowed {
                    pairs.push((pi, s));
                }
            }
        }
        self.points = Arc::new(points);
        self.pairs = Arc::new(pairs);
        let mut m_sum = 0.0;
        let mut m_n = 0.0;
        for b in &self.bodies {
            m_sum += b.mass;
            m_n += 1.0;
        }
        for f in &self.fems {
            m_sum += f.mesh.mass.iter().sum::<f64>();
            m_n += 1.0;
        }
        if m_n > 0.0 {
            // Barrier stiffness floor: the average body weight is carried at about 1% of d_hat
            // per contact (resting gap d ~ kappa d_hat^2 / F for d << d_hat).
            self.kappa_min = 0.01 * (m_sum / m_n) * 9.81 / self.opts.d_hat;
            if !self.kappa_balanced {
                self.kappa = self.kappa_min;
            }
        }
        self.fine = vec![true; self.bodies.len()];
    }

    /// Gap below which kappa is doubled: keeps resting gaps in [0.01 d_hat, d_hat] so the
    /// conservative line search keeps room for tangential motion along curved surfaces.
    fn d_close(&self) -> f64 {
        1e-2 * self.opts.d_hat
    }

    fn kappa_max(&self) -> f64 {
        1.0e6 * self.kappa_min
    }

    fn n_blocks(&self) -> usize {
        self.x.len()
    }

    // ----- geometry queries -----

    fn point_world(&self, p: PointSrc, x: &[Vec3], kp: &[Pose]) -> Vec3 {
        match p {
            PointSrc::Body { b, local } => {
                x[4 * b] + x[4 * b + 1] * local.0[0] + x[4 * b + 2] * local.0[1] + x[4 * b + 3] * local.0[2]
            }
            PointSrc::Kin { k, local } => kp[k].apply(local),
            PointSrc::Fem { f, node } => x[self.fems[f].offset + node],
        }
    }

    fn point_jac(&self, p: PointSrc, j: &mut Jac) {
        match p {
            PointSrc::Body { b, local } => {
                j.push(4 * b, 1.0);
                for k in 0..3 {
                    j.push(4 * b + 1 + k, local.0[k]);
                }
            }
            PointSrc::Kin { .. } => {}
            PointSrc::Fem { f, node } => j.push(self.fems[f].offset + node, 1.0),
        }
    }

    fn shape_sdf(&self, s: ShapeSrc) -> &dyn Sdf {
        match s {
            ShapeSrc::Static(i) => self.statics[i].shape.as_ref(),
            ShapeSrc::Kin(k) => self.kinematics[k].shape.as_ref().expect("kinematic shape").as_ref(),
            ShapeSrc::Body(b) => self.bodies[b].shape.as_ref().expect("body shape").as_ref(),
        }
    }

    fn shape_friction(&self, s: ShapeSrc) -> FrictionParams {
        match s {
            ShapeSrc::Static(i) => self.statics[i].friction,
            ShapeSrc::Kin(k) => self.kinematics[k].friction,
            ShapeSrc::Body(b) => self.bodies[b].friction,
        }
    }

    /// Map a world point into the shape's local frame.
    fn to_shape_local(&self, s: ShapeSrc, xw: Vec3, x: &[Vec3], kp: &[Pose]) -> Vec3 {
        match s {
            ShapeSrc::Static(_) => xw,
            ShapeSrc::Kin(k) => kp[k].inv_apply(xw),
            ShapeSrc::Body(b) => {
                let a = Mat3::from_cols(x[4 * b + 1], x[4 * b + 2], x[4 * b + 3]);
                a.inv().mul_vec(xw - x[4 * b])
            }
        }
    }

    fn shape_point_world(&self, s: ShapeSrc, local: Vec3, x: &[Vec3], kp: &[Pose]) -> Vec3 {
        match s {
            ShapeSrc::Static(_) => local,
            ShapeSrc::Kin(k) => kp[k].apply(local),
            ShapeSrc::Body(b) => {
                x[4 * b] + x[4 * b + 1] * local.0[0] + x[4 * b + 2] * local.0[1] + x[4 * b + 3] * local.0[2]
            }
        }
    }

    /// Jacobian of -x_S(local) for the shape side.
    fn shape_jac(&self, s: ShapeSrc, local: Vec3, j: &mut Jac) {
        if let ShapeSrc::Body(b) = s {
            j.push(4 * b, -1.0);
            for k in 0..3 {
                j.push(4 * b + 1 + k, -local.0[k]);
            }
        }
    }

    /// World-space gradient of a shape's distance with respect to the point position, from the local normal.
    fn shape_grad(&self, s: ShapeSrc, nl: Vec3, x: &[Vec3], kp: &[Pose]) -> Vec3 {
        match s {
            ShapeSrc::Static(_) => nl,
            ShapeSrc::Kin(k) => kp[k].r.mul_vec(nl),
            ShapeSrc::Body(b) => {
                let a = Mat3::from_cols(x[4 * b + 1], x[4 * b + 2], x[4 * b + 3]);
                a.inv().transpose().mul_vec(nl)
            }
        }
    }

    /// Signed distance of a pair and its world-space gradient with respect to the point position.
    fn pair_eval(&self, pi: usize, s: ShapeSrc, x: &[Vec3], kp: &[Pose]) -> (f64, Vec3, Vec3) {
        let xw = self.point_world(self.points[pi], x, kp);
        let local = self.to_shape_local(s, xw, x, kp);
        let (d, nl) = self.shape_sdf(s).sdf(local);
        (d, self.shape_grad(s, nl, x, kp), local)
    }

    /// The smooth pieces of a pair's shape closer than d_hat to the point at shape-local `local`:
    /// (distance, world-space gradient). Each carries its own barrier.
    fn active_pieces(&self, s: ShapeSrc, local: Vec3, x: &[Vec3], kp: &[Pose], f: &mut dyn FnMut(f64, Vec3)) {
        let d_hat = self.opts.d_hat;
        self.shape_sdf(s).pieces(local, &mut |d, nl| {
            if d < d_hat {
                f(d, self.shape_grad(s, nl, x, kp));
            }
        });
    }

    fn pair_distance(&self, pi: usize, s: ShapeSrc, x: &[Vec3], kp: &[Pose]) -> f64 {
        self.pair_eval(pi, s, x, kp).0
    }

    /// Distance and shape-local point of every pair at (x, kp). A distance field is 1-Lipschitz in its local
    /// coordinates, so later in the step d0 - |local - local0| bounds a pair's distance from below, and
    /// |d0| + |local - local0| its magnitude from above, without querying the shape.
    fn pair_refs(&self, x: &[Vec3], kp: &[Pose]) -> Vec<(f64, Vec3)> {
        self.pairs.iter().map(|&(pi, s)| { let (d, _, local) = self.pair_eval(pi, s, x, kp); (d, local) }).collect()
    }

    /// Shape-local point of a pair now and its distance bounds (lower, upper magnitude) from the step-start refs.
    fn pair_bounds(&self, idx: usize, far: &[(f64, Vec3)], x: &[Vec3], kp: &[Pose]) -> (f64, f64) {
        let (pi, s) = self.pairs[idx];
        let local = self.to_shape_local(s, self.point_world(self.points[pi], x, kp), x, kp);
        let (d0, l0) = far[idx];
        let moved = (local - l0).norm();
        (d0 - moved, d0.abs() + moved)
    }

    fn owner_body_of_point(&self, p: PointSrc) -> Option<usize> {
        match p {
            PointSrc::Body { b, .. } => Some(b),
            _ => None,
        }
    }

    /// Kinematic pose at time t.
    pub fn kin_pose(&self, k: usize, t: f64) -> Pose {
        kin_pose_at(&self.kinematics[k], self.time, t)
    }

    /// Current contacts with gap below d_hat and their barrier forces.
    pub fn contacts(&self) -> Vec<ContactInfo> {
        let kp: Vec<Pose> = (0..self.kinematics.len()).map(|k| self.kin_pose(k, self.time)).collect();
        let mut out = Vec::new();
        for &(pi, s) in self.pairs.iter() {
            let (d, _, local) = self.pair_eval(pi, s, &self.x, &kp);
            if d < self.opts.d_hat {
                self.active_pieces(s, local, &self.x, &kp, &mut |d, g| {
                    let (_, db, _) = ipc_barrier(d, self.opts.d_hat, self.kappa);
                    out.push(ContactInfo {
                        point: self.points[pi],
                        shape: s,
                        gap: d,
                        force: -db * g.norm(),
                        normal: g.normalized(),
                    });
                });
            }
        }
        out
    }

    /// Minimum signed distance over all contact pairs at the current state.
    pub fn min_gap(&self) -> f64 {
        let kp: Vec<Pose> = (0..self.kinematics.len()).map(|k| self.kin_pose(k, self.time)).collect();
        self.pairs
            .iter()
            .map(|&(pi, s)| self.pair_distance(pi, s, &self.x, &kp))
            .fold(f64::INFINITY, f64::min)
    }

    // ----- incremental potential -----

    fn assemble(&self, ctx: &StepCtx, x: &[Vec3], need_hess: bool) -> (f64, Vec<Vec3>, Vec<(usize, usize, Mat3)>) {
        let nb = self.n_blocks();
        let mut e = 0.0;
        let mut g = vec![Vec3::ZERO; nb];
        let mut trip: Vec<(usize, usize, Mat3)> = Vec::new();
        let inv_h2 = 1.0 / (ctx.h * ctx.h);
        let free = &ctx.free;

        // Inertia + orthogonality for free bodies
        for (b, body) in self.bodies.iter().enumerate() {
            if !free[4 * b] {
                continue;
            }
            for k in 0..4 {
                let i = 4 * b + k;
                let w = body.block_mass(k) * inv_h2;
                let diff = x[i] - ctx.x_tilde[i];
                e += 0.5 * w * diff.norm_sq();
                g[i] += diff * w;
                if need_hess {
                    trip.push((i, i, Mat3::IDENTITY * w));
                }
            }
            let mut q = [0.0; 12];
            for k in 0..4 {
                q[k * 3..k * 3 + 3].copy_from_slice(&x[4 * b + k].0);
            }
            let (eo, go, ho) = ortho_energy_grad_hess(&q, body.kappa_ortho * body.volume, project_sym_psd_rel::<9>);
            e += eo;
            for k in 1..4 {
                g[4 * b + k] += Vec3([go[k * 3], go[k * 3 + 1], go[k * 3 + 2]]);
            }
            if need_hess {
                for bi in 1..4 {
                    for bj in 1..4 {
                        let mut m = Mat3::ZERO;
                        for r in 0..3 {
                            for c in 0..3 {
                                m.0[r][c] = ho[bi * 3 + r][bj * 3 + c];
                            }
                        }
                        trip.push((4 * b + bi, 4 * b + bj, m));
                    }
                }
            }
        }

        // Impedance springs to kinematic targets, with a velocity damper
        for sp in &self.springs {
            let i = 4 * sp.body;
            if !free[i] {
                continue;
            }
            let d = x[i] - ctx.kin_pose[sp.kin].t;
            let c = sp.damping / ctx.h;
            let dv = x[i] - ctx.x_prev[i];
            let mut gs = dv * c;
            let mut hs = Mat3::IDENTITY * c;
            for a in 0..3 {
                e += 0.5 * sp.stiffness.0[a] * d.0[a] * d.0[a];
                gs.0[a] += sp.stiffness.0[a] * d.0[a];
                hs.0[a][a] += sp.stiffness.0[a];
            }
            e += 0.5 * c * dv.norm_sq();
            g[i] += gs;
            if need_hess {
                trip.push((i, i, hs));
            }
        }

        // External wrenches and viscous dampers to the world
        for dr in &ctx.drives {
            let i = 4 * dr.body;
            if !free[i] {
                continue;
            }
            let c = [dr.lin_damping / ctx.h, 0.5 * dr.ang_damping / ctx.h];
            for k in 0..4 {
                // Generalized force: f on p, column k - 1 of 0.5 [tau]x A_n on a_k.
                let q = if k == 0 { dr.force } else { dr.torque.cross(ctx.x_prev[i + k]) * 0.5 };
                let ck = c[k.min(1)];
                let dx = x[i + k] - ctx.x_prev[i + k];
                e += 0.5 * ck * dx.norm_sq() - q.dot(x[i + k]);
                g[i + k] += dx * ck - q;
                if need_hess {
                    trip.push((i + k, i + k, Mat3::IDENTITY * ck));
                }
            }
        }

        // FEM: inertia + Stable Neo-Hookean elasticity
        for fb in &self.fems {
            let n = fb.mesh.pos.len();
            let o = fb.offset;
            let xs = &x[o..o + n];
            let mut gl = vec![Vec3::ZERO; n];
            e += fb.mesh.energy_and_grad(xs, &mut gl);
            for i in 0..n {
                if !free[o + i] {
                    continue;
                }
                let w = fb.mesh.mass[i] * inv_h2;
                let diff = x[o + i] - ctx.x_tilde[o + i];
                e += 0.5 * w * diff.norm_sq();
                g[o + i] += gl[i] + diff * w;
                if need_hess {
                    trip.push((o + i, o + i, Mat3::IDENTITY * w));
                }
            }
            if need_hess {
                for (ti, t) in fb.mesh.tets.iter().enumerate() {
                    let h12 = fb.mesh.tet_hessian_fspace_psd(xs, ti);
                    for a in 0..4 {
                        if !free[o + t[a]] {
                            continue;
                        }
                        for bb in 0..4 {
                            if !free[o + t[bb]] {
                                continue;
                            }
                            let mut m = Mat3::ZERO;
                            for r in 0..3 {
                                for c in 0..3 {
                                    m.0[r][c] = h12[a * 3 + r][bb * 3 + c];
                                }
                            }
                            trip.push((o + t[a], o + t[bb], m));
                        }
                    }
                }
            }
        }

        // Barrier contact
        let d_hat = self.opts.d_hat;
        for (idx, &(pi, s)) in self.pairs.iter().enumerate() {
            if self.pair_bounds(idx, &ctx.far, x, &ctx.kin_pose).0 >= d_hat {
                continue;
            }
            let (d, _, local) = self.pair_eval(pi, s, x, &ctx.kin_pose);
            if d >= d_hat {
                continue;
            }
            if d <= 0.0 {
                return (f64::INFINITY, g, trip);
            }
            let mut j = Jac::new();
            self.point_jac(self.points[pi], &mut j);
            self.shape_jac(s, local, &mut j);
            self.active_pieces(s, local, x, &ctx.kin_pose, &mut |d, gw| {
                let (eb, db, d2b) = ipc_barrier(d, d_hat, self.kappa);
                e += eb;
                add_scalar_term(&mut g, &mut trip, &j, free, gw, db, d2b.max(0.0), need_hess);
            });
        }

        // Lagged friction
        for ft in &ctx.fric {
            let (pi, s) = self.pairs[ft.pair];
            let xp = self.point_world(self.points[pi], x, &ctx.kin_pose);
            let xs = self.shape_point_world(s, ft.anchor, x, &ctx.kin_pose);
            let u = xp - xs;
            let u_t = u - ft.n * u.dot(ft.n);
            let (ef, gf, hf) = ipc_friction(u_t, ft.n, ft.lambda, ctx.h, ft.params);
            e += ef;
            let mut j = Jac::new();
            self.point_jac(self.points[pi], &mut j);
            self.shape_jac(s, ft.anchor, &mut j);
            for a in 0..j.n {
                let ba = j.blocks[a];
                if !free[ba] {
                    continue;
                }
                g[ba] += gf * j.coeffs[a];
                if need_hess {
                    for c in 0..j.n {
                        let bc = j.blocks[c];
                        if free[bc] {
                            trip.push((ba, bc, hf * (j.coeffs[a] * j.coeffs[c])));
                        }
                    }
                }
            }
        }
        for i in 0..nb {
            if !free[i] {
                g[i] = Vec3::ZERO;
                if need_hess {
                    trip.push((i, i, Mat3::IDENTITY));
                }
            }
        }
        (e, g, trip)
    }

    fn barrier_balance_kappa(&mut self, ctx: &StepCtx, x: &[Vec3]) {
        // Gradient balance (Li et al. 2020, Sec. 4.3): kappa = -g_B . g_E / |g_B|^2 with g_B at kappa = 1.
        let saved = self.kappa;
        self.kappa = 0.0;
        let (_, g_e, _) = self.assemble(ctx, x, false);
        self.kappa = 1.0;
        let (_, g_all, _) = self.assemble(ctx, x, false);
        self.kappa = saved;
        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..g_e.len() {
            let gb = g_all[i] - g_e[i];
            num -= gb.dot(g_e[i]);
            den += gb.norm_sq();
        }
        if den > 0.0 {
            self.kappa = (num / den).clamp(self.kappa_min, self.kappa_max());
            self.kappa_balanced = true;
        }
    }

    fn solve_linear(&mut self, trip: Vec<(usize, usize, Mat3)>, g: &[Vec3]) -> Vec<Vec3> {
        let nb = self.n_blocks();
        let a = BlockCsr::from_triplets(nb, trip);
        let rhs: Vec<Vec3> = g.iter().map(|v| -*v).collect();
        match self.opts.linear {
            LinearSolver::Dense => {
                let flat: Vec<f64> = rhs.iter().flat_map(|v| v.0).collect();
                let sol = solve_dense_spd_strict(&a.to_dense(), &flat, nb * 3);
                self.stats.linear_iters += 1;
                (0..nb).map(|i| Vec3([sol[3 * i], sol[3 * i + 1], sol[3 * i + 2]])).collect()
            }
            LinearSolver::Pcg {
                rel_tol,
                max_iters,
                precond,
            } => {
                let mut groups: Vec<Vec<usize>> = Vec::new();
                let nbody = 4 * self.bodies.len();
                match precond {
                    Precond::Jacobi3 => groups.extend((0..nb).map(|i| vec![i])),
                    Precond::BodyBlock => {
                        for b in 0..self.bodies.len() {
                            groups.push((4 * b..4 * b + 4).collect());
                        }
                        groups.extend((nbody..nb).map(|i| vec![i]));
                    }
                }
                let pre = GroupPrecond::new(&a, groups);
                let (sol, iters, _converged) = pcg_block(&a, &pre, &rhs, rel_tol, max_iters);
                // An unconverged PCG solve is an inexact Newton direction; descent is checked by the caller.
                self.stats.linear_iters += iters;
                sol
            }
        }
    }

    fn scaled_inf_norm(&self, p: &[Vec3], free: &[bool]) -> f64 {
        let mut m = 0.0_f64;
        for (i, v) in p.iter().enumerate() {
            if !free[i] {
                continue;
            }
            let scale = if i < 4 * self.bodies.len() && i % 4 != 0 {
                self.bodies[i / 4].radius
            } else {
                1.0
            };
            for k in 0..3 {
                m = m.max(v.0[k].abs() * scale);
            }
        }
        m
    }

    /// Conservative advancement along x + t p for t in [0, 1]: largest t keeping every pair at
    /// distance >= 0.1 * its starting distance, using a Lipschitz bound on the relative motion.
    /// Also returns whether the limiting pair was outside the barrier zone (a newly approaching contact).
    fn ccd_alpha(&self, x: &[Vec3], p: &[Vec3], kp: &[Pose], far: &[(f64, Vec3)]) -> (f64, bool) {
        let mut alpha = 1.0_f64;
        let mut limiter_inactive = false;
        let mut xt = x.to_vec();
        for (idx, &(pi, s)) in self.pairs.iter().enumerate() {
            let pt = self.points[pi];
            // Step motion bound of the pair, given the shape-local point and the distance magnitude.
            let motion = |local: Vec3, d_abs: f64| {
                let mut m = match pt {
                    PointSrc::Body { b, local } => {
                        (p[4 * b] + p[4 * b + 1] * local.0[0] + p[4 * b + 2] * local.0[1] + p[4 * b + 3] * local.0[2]).norm()
                    }
                    PointSrc::Kin { .. } => 0.0,
                    PointSrc::Fem { f, node } => p[self.fems[f].offset + node].norm(),
                };
                if let ShapeSrc::Body(b) = s {
                    let da = (p[4 * b + 1].norm_sq() + p[4 * b + 2].norm_sq() + p[4 * b + 3].norm_sq()).sqrt();
                    m += p[4 * b].norm() + da * (local.norm() + d_abs);
                }
                m
            };
            // A pair provably far enough needs no distance query: 0.9 d >= m holds if 0.9 lower >= m(upper).
            let (lower, upper) = self.pair_bounds(idx, far, x, kp);
            let local_now = self.to_shape_local(s, self.point_world(pt, x, kp), x, kp);
            if 0.9 * lower >= motion(local_now, upper) {
                continue;
            }
            let (d0, _, local) = self.pair_eval(pi, s, x, kp);
            let m = motion(local, d0.abs());
            let target = 0.1 * d0;
            if d0 - m >= target || m == 0.0 {
                continue;
            }
            // Conservative advancement iterations on this pair
            let mut t = 0.0_f64;
            let mut d = d0;
            for _ in 0..50 {
                let adv = (d - target) / m;
                if adv <= 1e-6 * (1.0 - t) {
                    break;
                }
                t = (t + adv).min(1.0);
                if t >= alpha {
                    break;
                }
                for i in 0..x.len() {
                    xt[i] = x[i] + p[i] * t;
                }
                d = self.pair_distance(pi, s, &xt, kp);
                assert!(d > 0.0, "conservative advancement crossed a surface: d = {d:e}");
                if t >= 1.0 {
                    break;
                }
            }
            if t < alpha {
                alpha = t;
                limiter_inactive = d0 >= self.opts.d_hat;
            }
        }
        (alpha, limiter_inactive)
    }

    /// Newton solve of the incremental potential at fixed kinematic poses and friction terms.
    fn newton(&mut self, ctx: &StepCtx, x: &mut Vec<Vec3>, ccd_limited: &mut bool) -> Result<(), StepError> {
        let d_close = self.d_close();
        let mut prev_min_d = f64::INFINITY;
        for it in 0..self.opts.max_newton {
            if self.opts.adaptive_kappa && !self.kappa_balanced {
                let any_active = self
                    .pairs
                    .iter()
                    .any(|&(pi, s)| self.pair_distance(pi, s, x, &ctx.kin_pose) < self.opts.d_hat);
                if any_active {
                    self.barrier_balance_kappa(ctx, x);
                }
            }
            let (e0, g, trip) = self.assemble(ctx, x, true);
            assert!(e0.is_finite(), "Newton iterate infeasible (energy {e0})");
            let p = self.solve_linear(trip, &g);
            self.stats.newton_iters += 1;
            let dir_deriv: f64 = g.iter().zip(&p).map(|(a, b)| a.dot(*b)).sum();
            let res_v = self.scaled_inf_norm(&p, &ctx.free) / ctx.h;
            // Converged when the Newton step is below tolerance; the final step is still applied
            // so the result does not keep the start-of-step bias (no motion).
            let converged = res_v < self.opts.newton_tol_v;
            if dir_deriv >= 0.0 {
                if converged {
                    return Ok(());
                }
                return Err(StepError::NonDescent { dir_deriv });
            }
            let (a_ccd, new_contact) = self.ccd_alpha(x, &p, &ctx.kin_pose, &ctx.far);
            // A contact not yet in the barrier zone cut the first Newton step below half: the
            // approach (impact) is too fast for h, so the next step is shortened.
            if it == 0 && a_ccd < 0.5 && new_contact {
                *ccd_limited = true;
            }
            let mut alpha = a_ccd;
            let mut accepted = false;
            let mut x_try = x.clone();
            for _ in 0..40 {
                for i in 0..x.len() {
                    x_try[i] = x[i] + p[i] * alpha;
                }
                let (e1, _, _) = self.assemble(ctx, &x_try, false);
                if e1 <= e0 + 1e-4 * alpha * dir_deriv {
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                if converged {
                    // Remaining step is below tolerance and energy decrease is at round-off level.
                    return Ok(());
                }
                return Err(StepError::LineSearchFailed);
            }
            std::mem::swap(x, &mut x_try);
            if converged {
                return Ok(());
            }
            // Barrier stiffness update (Li et al. 2020): double kappa while gaps keep shrinking
            // below a numerically dangerous distance.
            let min_d = self
                .pairs
                .iter()
                .map(|&(pi, s)| self.pair_distance(pi, s, x, &ctx.kin_pose))
                .fold(f64::INFINITY, f64::min);
            if self.opts.adaptive_kappa && prev_min_d < d_close && min_d < d_close && min_d < prev_min_d {
                self.kappa = (2.0 * self.kappa).min(self.kappa_max());
            }
            prev_min_d = min_d;
        }
        let (_, g, trip) = self.assemble(ctx, x, true);
        let p = self.solve_linear(trip, &g);
        let residual_v = self.scaled_inf_norm(&p, &ctx.free) / ctx.h;
        if residual_v < self.opts.newton_tol_v {
            return Ok(());
        }
        Err(StepError::NewtonNotConverged {
            iters: self.opts.max_newton,
            residual_v,
        })
    }

    /// Lagged friction terms: normal force, normal and Stribeck coefficient are evaluated at
    /// (x_normal, kp_normal); the slip speed for the Stribeck curve is the relative tangential
    /// displacement between (x_vel_ref, kp_vel_ref) and (x_normal, kp_normal) over h. Lagging mu
    /// keeps the friction gradient consistent with its energy inside the Newton solve.
    #[allow(clippy::too_many_arguments)]
    fn friction_terms(
        &self,
        x_normal: &[Vec3],
        kp_normal: &[Pose],
        x_start: &[Vec3],
        kp_start: &[Pose],
        x_vel_ref: &[Vec3],
        kp_vel_ref: &[Pose],
        h: f64,
    ) -> Vec<FricTerm> {
        let mut out = Vec::new();
        for (idx, &(pi, s)) in self.pairs.iter().enumerate() {
            let params = self.shape_friction(s);
            if params.mu_static == 0.0 && params.mu_kinetic == 0.0 {
                continue;
            }
            let (d, _, _) = self.pair_eval(pi, s, x_normal, kp_normal);
            if d <= 0.0 || d >= self.opts.d_hat {
                continue;
            }
            let anchor = match self.anchors.get(&idx) {
                Some(&a) => a,
                None => {
                    let xp = self.point_world(self.points[pi], x_start, kp_start);
                    self.to_shape_local(s, xp, x_start, kp_start)
                }
            };
            let ft = self.fric_term(idx, anchor, x_normal, kp_normal, x_vel_ref, kp_vel_ref, h);
            if ft.lambda > 0.0 {
                out.push(ft);
            }
        }
        out
    }

    /// One lagged friction term of pair `idx` with a given anchor (lambda may be 0 out of range).
    #[allow(clippy::too_many_arguments)]
    fn fric_term(
        &self,
        idx: usize,
        anchor: Vec3,
        x_normal: &[Vec3],
        kp_normal: &[Pose],
        x_vel_ref: &[Vec3],
        kp_vel_ref: &[Pose],
        h: f64,
    ) -> FricTerm {
        let (pi, s) = self.pairs[idx];
        let (d, gw, local) = self.pair_eval(pi, s, x_normal, kp_normal);
        assert!(d > 0.0, "friction term at a penetrating configuration (d = {d:e})");
        let n = gw.normalized();
        let rel_now = self.point_world(self.points[pi], x_normal, kp_normal) - self.shape_point_world(s, local, x_normal, kp_normal);
        let rel_ref = self.point_world(self.points[pi], x_vel_ref, kp_vel_ref) - self.shape_point_world(s, local, x_vel_ref, kp_vel_ref);
        let du = rel_now - rel_ref;
        let slip_speed = (du - n * du.dot(n)).norm() / h;
        let (_, db, _) = ipc_barrier(d, self.opts.d_hat, self.kappa);
        FricTerm {
            pair: idx,
            lambda: (-db * gw.norm()).max(0.0),
            n,
            anchor,
            slip_speed,
            params: self.lagged_mu(s, slip_speed),
        }
    }

    fn lagged_mu(&self, s: ShapeSrc, slip_speed: f64) -> FrictionParams {
        let params = self.shape_friction(s);
        let mu = params.mu_at_speed(slip_speed);
        FrictionParams {
            mu_static: mu,
            mu_kinetic: mu,
            ..params
        }
    }

    /// Elastoplastic return mapping: the anchor is dragged so the tangential offset at the end
    /// of the step is at most eps_v * h.
    fn return_map(&self, ft: &FricTerm, x: &[Vec3], kp: &[Pose], h: f64) -> Vec3 {
        let (pi, s) = self.pairs[ft.pair];
        let xp = self.point_world(self.points[pi], x, kp);
        let xs = self.shape_point_world(s, ft.anchor, x, kp);
        let u = xp - xs;
        let u_t = u - ft.n * u.dot(ft.n);
        let r = u_t.norm();
        let eps_u = (ft.params.eps_v * h).max(1e-12);
        if r > eps_u {
            self.to_shape_local(s, xs + u_t * (1.0 - eps_u / r), x, kp)
        } else {
            ft.anchor
        }
    }

    /// Anchor of a contact that has none yet: the touching point at the step start, in the
    /// shape's frame.
    fn fresh_anchor(&self, pair: usize, x: &[Vec3], kp: &[Pose]) -> Vec3 {
        let (pi, s) = self.pairs[pair];
        let xp = self.point_world(self.points[pi], x, kp);
        self.to_shape_local(s, xp, x, kp)
    }

    /// A recorded friction term re-evaluated with `anchor` at (x_n, x_back = x_n - h v_n) under
    /// `mode` with the current parameters.
    #[allow(clippy::too_many_arguments)]
    fn lag_term(&self, rec: &FricTerm, anchor: Vec3, x_n: &[Vec3], x_back: &[Vec3], kp0: &[Pose], h: f64, mode: LagMode) -> FricTerm {
        match mode {
            LagMode::Frozen => FricTerm {
                anchor,
                params: self.lagged_mu(self.pairs[rec.pair].1, rec.slip_speed),
                ..*rec
            },
            LagMode::Differentiated => self.fric_term(rec.pair, anchor, x_n, kp0, x_back, kp0, h),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lag_terms(&self, rec: &[FricTerm], anchors: &[Vec3], x_n: &[Vec3], v_n: &[Vec3], kp0: &[Pose], h: f64, mode: LagMode) -> Vec<FricTerm> {
        let x_back: Vec<Vec3> = (0..x_n.len()).map(|i| x_n[i] - v_n[i] * h).collect();
        rec.iter().zip(anchors).map(|(ft, &a)| self.lag_term(ft, a, x_n, &x_back, kp0, h, mode)).collect()
    }

    /// Move the free DOFs of `x` (the previous state) to the configured Newton start, cut back by
    /// continuous collision so the start stays feasible.
    fn newton_start_point(&self, ctx: &StepCtx, x: &mut [Vec3]) {
        let dir: Vec<Vec3> = match self.opts.newton_start {
            NewtonStart::Previous => return,
            NewtonStart::Predictor => (0..x.len()).map(|i| ctx.x_tilde[i] - x[i]).collect(),
            NewtonStart::Perturbed => (0..x.len())
                .map(|i| {
                    let k = i as f64;
                    let off = Vec3::new((1.3 * k + 0.4).sin(), (0.7 * k + 1.1).cos(), 0.0) * (2.0e-5 * ctx.h / 0.02);
                    (ctx.x_tilde[i] - x[i]) * 0.5 + off
                })
                .collect(),
        };
        let dir: Vec<Vec3> = (0..x.len()).map(|i| if ctx.free[i] { dir[i] } else { Vec3::ZERO }).collect();
        let (alpha, _) = self.ccd_alpha(x, &dir, &ctx.kin_pose, &ctx.far);
        for i in 0..x.len() {
            x[i] += dir[i] * alpha;
        }
    }

    /// Per-body clearance over the coming step (distance minus motion bounds), for multi-fidelity.
    fn body_clearances(&self, h: f64, kp0: &[Pose], kp1: &[Pose]) -> Vec<f64> {
        let gmag = self.gravity.norm();
        let body_motion: Vec<f64> = (0..self.bodies.len())
            .map(|b| {
                let v = &self.v[4 * b..4 * b + 4];
                let da = (v[1].norm_sq() + v[2].norm_sq() + v[3].norm_sq()).sqrt();
                (v[0].norm() + da * self.bodies[b].radius) * h + gmag * h * h
            })
            .collect();
        let fem_motion: Vec<f64> = self
            .fems
            .iter()
            .map(|fb| {
                let n = fb.mesh.pos.len();
                let vmax = self.v[fb.offset..fb.offset + n].iter().map(|v| v.norm()).fold(0.0, f64::max);
                vmax * h + gmag * h * h
            })
            .collect();
        let kin_motion: Vec<f64> = (0..self.kinematics.len())
            .map(|k| Pose::motion_bound(&kp0[k], &kp1[k], self.kinematics[k].radius))
            .collect();
        let mut clr = vec![f64::INFINITY; self.bodies.len()];
        for &(pi, s) in self.pairs.iter() {
            let pt = self.points[pi];
            let pb = self.owner_body_of_point(pt);
            let sb = if let ShapeSrc::Body(b) = s { Some(b) } else { None };
            if pb.is_none() && sb.is_none() {
                continue;
            }
            let d = self.pair_distance(pi, s, &self.x, kp0);
            let m_point = match pt {
                PointSrc::Body { b, .. } => body_motion[b],
                PointSrc::Kin { k, .. } => kin_motion[k],
                PointSrc::Fem { f, .. } => fem_motion[f],
            };
            let m_shape = match s {
                ShapeSrc::Static(_) => 0.0,
                ShapeSrc::Kin(k) => kin_motion[k],
                ShapeSrc::Body(b) => body_motion[b],
            };
            let c = d - m_point - m_shape;
            if let Some(b) = pb {
                clr[b] = clr[b].min(c);
            }
            if let Some(b) = sb {
                clr[b] = clr[b].min(c);
            }
        }
        clr
    }

    /// Closed-form free-flight update of a body: translation is the exact backward Euler result
    /// under gravity; A is the kappa_ortho -> infinity limit of the backward Euler step, i.e. the
    /// mass-weighted Procrustes projection A = polar(A_tilde * diag(S)).
    fn coarse_update(&self, b: usize, h: f64, x: &mut [Vec3], v: &mut [Vec3]) {
        let i0 = 4 * b;
        let p_new = self.x[i0] + self.v[i0] * h + self.gravity * (h * h);
        let a_tilde = Mat3::from_cols(
            self.x[i0 + 1] + self.v[i0 + 1] * h,
            self.x[i0 + 2] + self.v[i0 + 2] * h,
            self.x[i0 + 3] + self.v[i0 + 3] * h,
        );
        let s = self.bodies[b].second_moments;
        let d = Mat3([[s[0], 0.0, 0.0], [0.0, s[1], 0.0], [0.0, 0.0, s[2]]]);
        let a_new = a_tilde.mul_mat(d).polar_rotation();
        x[i0] = p_new;
        for c in 0..3 {
            x[i0 + 1 + c] = a_new.col(c);
        }
        for k in 0..4 {
            v[i0 + k] = (x[i0 + k] - self.x[i0 + k]) * (1.0 / h);
        }
    }

    /// Attempt one step of size h. On success the world is advanced and the local error
    /// estimate (m) and whether continuous collision limited the step are returned.
    /// Returns (local error estimate in m, continuous collision limited the step).
    fn try_step(&mut self, h: f64) -> Result<(f64, bool), StepError> {
        let nk = self.kinematics.len();
        let kp0: Vec<Pose> = (0..nk).map(|k| self.kin_pose(k, self.time)).collect();
        let kp1: Vec<Pose> = (0..nk).map(|k| self.kin_pose(k, self.time + h)).collect();
        let nb = self.n_blocks();

        // Multi-fidelity mode selection with hysteresis
        let mut fine = vec![true; self.bodies.len()];
        if let Some(margin) = self.opts.multi_fidelity {
            assert!(margin > self.opts.d_hat, "multi-fidelity margin must exceed d_hat");
            let clr = self.body_clearances(h, &kp0, &kp1);
            for b in 0..self.bodies.len() {
                fine[b] = if self.fine[b] { clr[b] <= 2.0 * margin } else { clr[b] < margin };
            }
        }

        let mut x = self.x.clone();
        let mut v_new = self.v.clone();
        let mut free = vec![true; nb];
        for b in 0..self.bodies.len() {
            if !fine[b] {
                self.coarse_update(b, h, &mut x, &mut v_new);
                for k in 0..4 {
                    free[4 * b + k] = false;
                }
            }
        }
        for fb in &self.fems {
            for (i, &pin) in fb.mesh.pinned.iter().enumerate() {
                if pin {
                    free[fb.offset + i] = false;
                }
            }
        }

        let mut x_tilde = vec![Vec3::ZERO; nb];
        for i in 0..nb {
            x_tilde[i] = self.x[i] + self.v[i] * h;
        }
        for b in 0..self.bodies.len() {
            x_tilde[4 * b] += self.gravity * (h * h);
        }
        for fb in &self.fems {
            for i in 0..fb.mesh.pos.len() {
                x_tilde[fb.offset + i] += self.gravity * (h * h);
            }
        }

        let any_free = free.iter().any(|&f| f);
        let mut ccd_limited = false;
        let mut fric_used: Vec<FricTerm> = Vec::new();
        if any_free {
            let fric = match &self.replay {
                Some((tape, mode, k)) => {
                    let rec = tape.0.get(*k).unwrap_or_else(|| panic!("lag replay has no step {k}"));
                    let anchors: Vec<Vec3> = rec
                        .iter()
                        .map(|ft| self.anchors.get(&ft.pair).copied().unwrap_or_else(|| self.fresh_anchor(ft.pair, &self.x, &kp0)))
                        .collect();
                    self.lag_terms(rec, &anchors, &self.x, &self.v, &kp0, h, *mode)
                }
                None => {
                    let x_back: Vec<Vec3> = (0..nb).map(|i| self.x[i] - self.v[i] * h).collect();
                    self.friction_terms(&self.x, &kp0, &self.x, &kp0, &x_back, &kp0, h)
                }
            };
            let mut ctx = StepCtx {
                h,
                x_tilde,
                x_prev: self.x.clone(),
                drives: self.drives.clone(),
                free: free.clone(),
                kin_pose: kp0.clone(),
                fric,
                far: self.pair_refs(&self.x, &kp0),
            };
            self.newton_start_point(&ctx, &mut x);
            // Kinematic homotopy: advance prescribed poses as far as is collision-free for the
            // current dynamic configuration, relax the dynamics, repeat until the target is reached.
            let mut s = 0.0_f64;
            for _round in 0..self.opts.max_kin_rounds {
                let s_next = if nk == 0 { 1.0 } else { self.kin_advance(&x, &kp0, &kp1, s) };
                let kp: Vec<Pose> = (0..nk).map(|k| Pose::lerp(&kp0[k], &kp1[k], s_next)).collect();
                self.place_attached(&mut x, &kp);
                ctx.kin_pose = kp;
                self.newton(&ctx, &mut x, &mut ccd_limited)?;
                s = s_next;
                if s >= 1.0 {
                    break;
                }
            }
            if s < 1.0 {
                return Err(StepError::KinematicBlocked { reached: s });
            }
            for _pass in 1..self.opts.friction_passes {
                ctx.fric = self.friction_terms(&x, &kp1, &self.x, &kp0, &self.x, &kp0, h);
                self.newton(&ctx, &mut x, &mut ccd_limited)?;
            }
            fric_used = ctx.fric;
        } else {
            self.place_attached(&mut x, &kp1);
        }

        // Coarse bodies must still be clear of everything at the end of the step.
        if fine.iter().any(|f| !f) {
            for &(pi, sh) in self.pairs.iter() {
                let pb = self.owner_body_of_point(self.points[pi]);
                let sb = if let ShapeSrc::Body(b) = sh { Some(b) } else { None };
                let coarse = pb.map_or(false, |b| !fine[b]) || sb.map_or(false, |b| !fine[b]);
                if coarse {
                    let d = self.pair_distance(pi, sh, &x, &kp1);
                    assert!(
                        d >= self.opts.d_hat,
                        "coarse body came within d_hat (d = {d:e}): motion bound violated"
                    );
                }
            }
        }

        // Elastoplastic return mapping of friction anchors
        let mut new_anchors = HashMap::new();
        for ft in &fric_used {
            new_anchors.insert(ft.pair, self.return_map(ft, &x, &kp1, h));
        }

        // Velocities and backward Euler local error estimate 0.5 h |v_{n+1} - v_n|
        let mut err = 0.0_f64;
        for i in 0..nb {
            let is_coarse_body = i < 4 * self.bodies.len() && !fine[i / 4];
            if !is_coarse_body {
                v_new[i] = (x[i] - self.x[i]) * (1.0 / h);
            }
            let scale = if i < 4 * self.bodies.len() && i % 4 != 0 {
                self.bodies[i / 4].radius
            } else {
                1.0
            };
            let pinned_fem = !free[i] && !is_coarse_body;
            if !pinned_fem {
                err = err.max(0.5 * h * (v_new[i] - self.v[i]).norm() * scale);
            }
        }

        if let Some(tape) = &mut self.tape {
            tape.push(TapeStep {
                h,
                all_free: free.iter().all(|&f| f),
                carried: fric_used.iter().map(|ft| self.anchors.contains_key(&ft.pair)).collect(),
                x_prev: self.x.clone(),
                v_prev: self.v.clone(),
                kp0: kp0.clone(),
                kp1: kp1.clone(),
                fric: fric_used.clone(),
                drives: self.drives.clone(),
                x_new: x.clone(),
            });
        }
        if let Some((_, _, k)) = &mut self.replay {
            *k += 1;
        }
        self.x = x;
        self.v = v_new;
        self.anchors = new_anchors;
        self.time += h;
        for k in 0..nk {
            let kin = &mut self.kinematics[k];
            kin.pose = kp1[k];
        }
        for b in 0..self.bodies.len() {
            if fine[b] {
                self.stats.fine_body_steps += 1;
            } else {
                self.stats.coarse_body_steps += 1;
            }
        }
        self.fine = fine;
        self.stats.steps += 1;
        let min_d = self
            .pairs
            .iter()
            .map(|&(pi, s)| self.pair_distance(pi, s, &self.x, &kp1))
            .fold(f64::INFINITY, f64::min);
        if self.opts.adaptive_kappa && min_d < self.d_close() {
            self.kappa = (2.0 * self.kappa).min(self.kappa_max());
        }
        Ok((err, ccd_limited))
    }

    fn place_attached(&self, x: &mut [Vec3], kp: &[Pose]) {
        for fb in &self.fems {
            for (i, a) in fb.attach.iter().enumerate() {
                if let Some((k, local)) = a {
                    x[fb.offset + i] = kp[*k].apply(*local);
                }
            }
        }
    }

    /// Conservative advancement of the kinematic homotopy parameter from s toward 1.
    fn kin_advance(&self, x: &[Vec3], kp0: &[Pose], kp1: &[Pose], s: f64) -> f64 {
        let at = |t: f64| -> Vec<Pose> { (0..kp0.len()).map(|k| Pose::lerp(&kp0[k], &kp1[k], t)).collect() };
        let kps = at(s);
        let mut best = 1.0_f64;
        for &(pi, sh) in self.pairs.iter() {
            let pt = self.points[pi];
            let k_point = if let PointSrc::Kin { k, local } = pt { Some((k, local.norm())) } else { None };
            let k_shape = if let ShapeSrc::Kin(k) = sh { Some(k) } else { None };
            if k_point.is_none() && k_shape.is_none() {
                continue;
            }
            let (d0, _, local) = self.pair_eval(pi, sh, x, &kps);
            let mut m = 0.0;
            if let Some((k, r)) = k_point {
                m += Pose::motion_bound(&kps[k], &kp1[k], r);
            }
            if let Some(k) = k_shape {
                m += Pose::motion_bound(&kps[k], &kp1[k], local.norm() + d0.abs());
            }
            let target = 0.1 * d0;
            if d0 - m >= target || m == 0.0 {
                continue;
            }
            // m bounds motion over the remaining interval [s, 1]
            let rate = m / (1.0 - s);
            let mut t = s;
            let mut d = d0;
            for _ in 0..50 {
                let adv = (d - target) / rate;
                if adv <= 1e-6 * (1.0 - s) {
                    break;
                }
                t = (t + adv).min(1.0);
                if t >= best {
                    break;
                }
                d = self.pair_distance(pi, sh, x, &at(t));
                assert!(d > 0.0, "kinematic advancement crossed a surface: d = {d:e}");
                if t >= 1.0 {
                    break;
                }
            }
            best = best.min(t);
        }
        best
    }

    /// Advance the world to time t_end with adaptive (or fixed) steps.
    pub fn advance_to(&mut self, t_end: f64) {
        while self.time < t_end - 1e-12 {
            let h = if self.opts.adaptive_dt { self.dt.min(t_end - self.time) } else { self.opts.dt_max.min(t_end - self.time) };
            let backup = (self.x.clone(), self.v.clone(), self.anchors.clone(), self.kappa, self.kappa_balanced, self.kinematics.clone(), self.fine.clone());
            let res = self.try_step(h);
            let restore = |w: &mut World, b: &(Vec<Vec3>, Vec<Vec3>, HashMap<usize, Vec3>, f64, bool, Vec<Kinematic>, Vec<bool>)| {
                w.x = b.0.clone();
                w.v = b.1.clone();
                w.anchors = b.2.clone();
                w.kappa = b.3;
                w.kappa_balanced = b.4;
                w.kinematics = b.5.clone();
                w.fine = b.6.clone();
            };
            match res {
                Ok((err, ccd_limited)) => {
                    if self.opts.adaptive_dt {
                        let tol = self.opts.err_tol;
                        if err > tol && h > self.opts.dt_min * 1.0001 {
                            self.time -= h;
                            self.stats.steps -= 1;
                            restore(self, &backup);
                            self.stats.rejected += 1;
                            self.dt = (h * (0.9 * (tol / err).sqrt()).max(0.2)).max(self.opts.dt_min);
                            continue;
                        }
                        // Backward Euler local error is O(h^2): optimal factor (tol / err)^(1/2).
                        let mut factor =
                            if err > 0.0 { (0.9 * (tol / err).sqrt()).clamp(0.2, 2.0) } else { 2.0 };
                        if ccd_limited {
                            factor = factor.min(0.5);
                        }
                        // A step shortened only to land on t_end does not shrink dt.
                        if h >= self.dt * 0.999 || factor < 1.0 {
                            self.dt = (h * factor).clamp(self.opts.dt_min, self.opts.dt_max);
                        }
                    }
                }
                Err(e) => {
                    restore(self, &backup);
                    if self.opts.adaptive_dt && h > self.opts.dt_min * 1.0001 {
                        self.stats.rejected += 1;
                        self.dt = (h * 0.5).max(self.opts.dt_min);
                        continue;
                    }
                    panic!("World step failed at t = {:.6} with h = {h:e}: {e}", self.time);
                }
            }
            let g = self.min_gap();
            if g < self.stats.min_gap {
                self.stats.min_gap = g;
            }
        }
    }

    // ----- differentiable trajectories -----

    /// Start recording the trajectory for `adjoint`. Requires a fixed step, fixed kappa, no
    /// multi-fidelity and one friction pass, so every step is one converged minimisation.
    pub fn record_tape(&mut self) {
        assert!(!self.opts.adaptive_dt, "record_tape: adaptive_dt must be off (fixed steps)");
        assert!(!self.opts.adaptive_kappa, "record_tape: adaptive_kappa must be off (kappa is a parameter)");
        assert!(self.opts.multi_fidelity.is_none(), "record_tape: multi_fidelity must be off");
        assert_eq!(self.opts.friction_passes, 1, "record_tape: friction_passes must be 1");
        self.tape = Some(Vec::new());
    }

    /// The friction terms recorded so far, for `replay_lag` in another run.
    pub fn lag_tape(&self) -> LagTape {
        let tape = self.tape.as_ref().expect("lag_tape: no tape recorded");
        LagTape(Arc::new(tape.iter().map(|s| s.fric.clone()).collect()))
    }

    /// Replace the lagged friction terms of every following step by the recorded ones,
    /// re-evaluated under `mode` (finite-difference check of the adjoint's lagged model).
    pub fn replay_lag(&mut self, tape: LagTape, mode: LagMode) {
        self.replay = Some((tape, mode, 0));
    }

    pub fn param_value(&self, p: Param) -> f64 {
        match p {
            Param::Friction(s) => self.shape_friction(s).mu_static,
            Param::Kappa => self.kappa,
            Param::Mass(b) => self.bodies[b].mass,
        }
    }

    pub fn set_param(&mut self, p: Param, v: f64) {
        assert!(v > 0.0 && v.is_finite(), "set_param {p:?}: value {v} must be positive");
        let scale = v / self.param_value(p);
        match p {
            Param::Friction(s) => {
                let f = match s {
                    ShapeSrc::Static(i) => &mut self.statics[i].friction,
                    ShapeSrc::Kin(k) => &mut self.kinematics[k].friction,
                    ShapeSrc::Body(b) => &mut self.bodies[b].friction,
                };
                f.mu_static *= scale;
                f.mu_kinetic *= scale;
            }
            Param::Kappa => {
                assert!(!self.opts.adaptive_kappa, "set_param Kappa: adaptive_kappa must be off");
                self.kappa = v;
            }
            Param::Mass(b) => {
                let body = &mut self.bodies[b];
                body.mass = v;
                for s in body.second_moments.iter_mut() {
                    *s *= scale;
                }
            }
        }
    }

    /// Gradient of the incremental potential of a recorded step at x_new, with the inertial
    /// predictor and the lagged friction terms (given anchors) rebuilt from (x_n, v_n) under `mode`.
    fn step_residual(&self, st: &TapeStep, x_new: &[Vec3], x_n: &[Vec3], v_n: &[Vec3], anchors: &[Vec3], mode: LagMode) -> Vec<f64> {
        let nb = self.n_blocks();
        let h = st.h;
        let mut x_tilde: Vec<Vec3> = (0..nb).map(|i| x_n[i] + v_n[i] * h).collect();
        for b in 0..self.bodies.len() {
            x_tilde[4 * b] += self.gravity * (h * h);
        }
        for fb in &self.fems {
            for i in 0..fb.mesh.pos.len() {
                x_tilde[fb.offset + i] += self.gravity * (h * h);
            }
        }
        let ctx = StepCtx {
            h,
            x_tilde,
            x_prev: x_n.to_vec(),
            drives: st.drives.clone(),
            free: vec![true; nb],
            kin_pose: st.kp1.clone(),
            fric: self.lag_terms(&st.fric, anchors, x_n, v_n, &st.kp0, h, mode),
            far: self.pair_refs(x_new, &st.kp1),
        };
        let (e, g, _) = self.assemble(&ctx, x_new, false);
        assert!(e.is_finite(), "step_residual: infeasible configuration");
        g.iter().flat_map(|v| v.0).collect()
    }

    /// Return-mapped anchor of friction term j of a recorded step.
    #[allow(clippy::too_many_arguments)]
    fn step_anchor_update(&self, st: &TapeStep, j: usize, x_new: &[Vec3], anchor: Vec3, x_n: &[Vec3], v_n: &[Vec3], mode: LagMode) -> Vec3 {
        let x_back: Vec<Vec3> = (0..x_n.len()).map(|i| x_n[i] - v_n[i] * st.h).collect();
        let ft = self.lag_term(&st.fric[j], anchor, x_n, &x_back, &st.kp0, st.h, mode);
        self.return_map(&ft, x_new, &st.kp1, st.h)
    }

    /// Discrete adjoint of the recorded trajectory: given dL/dx_N and dL/dv_N at the final state,
    /// returns dL/dp for each parameter. Each step x_{n+1} solves R = grad E(x_{n+1}; x_n, v_n,
    /// a_n, p) = 0, so by the implicit function theorem
    /// dx_{n+1} = -H^-1 (R_xn dx_n + R_vn dv_n + R_a da_n + R_p dp), with H the exact
    /// (unprojected) Hessian. The friction anchors a_n are part of the state: a fresh anchor is a
    /// function of x_n, a carried one is the previous step's return mapping of (x_n, a_{n-1}).
    /// H, the mixed partials and the anchor Jacobians are central differences of the analytic
    /// gradient and of the return mapping. Lagged normal force, normal and slip speed follow `mode`.
    pub fn adjoint(&self, dl_dx: &[Vec3], dl_dv: &[Vec3], params: &[Param], mode: LagMode) -> Vec<f64> {
        let tape = self.tape.as_ref().expect("adjoint: no tape recorded (call record_tape first)");
        let nb = self.n_blocks();
        let n = 3 * nb;
        assert!(dl_dx.len() == nb && dl_dv.len() == nb, "adjoint: dl_dx and dl_dv need one 3-vector per block");
        let mut ax: Vec<f64> = dl_dx.iter().flat_map(|v| v.0).collect();
        let mut av: Vec<f64> = dl_dv.iter().flat_map(|v| v.0).collect();
        // Adjoint of the anchors carried into the next step, by pair (none after the last step).
        let mut ac: HashMap<usize, [f64; 3]> = HashMap::new();
        let mut grad = vec![0.0; params.len()];
        let eps_of = |i: usize| -> f64 {
            let b = i / 3;
            if b < 4 * self.bodies.len() && b % 4 != 0 {
                1e-10 / self.bodies[b / 4].radius
            } else {
                1e-10
            }
        };
        let eps_a = 1e-10;
        let pert = |v: &[Vec3], i: usize, d: f64| -> Vec<Vec3> {
            let mut out = v.to_vec();
            out[i / 3].0[i % 3] += d;
            out
        };
        let pert_a = |a: &[Vec3], j: usize, c: usize, d: f64| -> Vec<Vec3> {
            let mut out = a.to_vec();
            out[j].0[c] += d;
            out
        };
        // Worlds with each parameter moved by +-d (residuals are linear in every parameter).
        let perturbed_worlds: Vec<(World, World, f64)> = params
            .iter()
            .map(|&p| {
                let v0 = self.param_value(p);
                let d = 1e-5 * v0;
                let mut wp = self.clone();
                wp.tape = None;
                let mut wm = wp.clone();
                wp.set_param(p, v0 + d);
                wm.set_param(p, v0 - d);
                (wp, wm, d)
            })
            .collect();
        for st in tape.iter().rev() {
            assert!(st.all_free, "adjoint: steps with pinned or coarse DOFs are not supported");
            let h = st.h;
            let (xn, vn, x1) = (&st.x_prev, &st.v_prev, &st.x_new);
            let anchors: Vec<Vec3> = st.fric.iter().map(|ft| ft.anchor).collect();
            let nt = anchors.len();
            // Anchor adjoints of this step's terms: carried-out anchors are return maps
            // U_j(x_new, a_j, x_n, v_n); push their adjoint onto x_new, a_j, x_n, v_n.
            let mut aa = vec![[0.0f64; 3]; nt];
            let mut ax_n = vec![0.0; n];
            let mut av_n = vec![0.0; n];
            for (j, ft) in st.fric.iter().enumerate() {
                let Some(g) = ac.get(&ft.pair) else { continue };
                let u = |xw: &[Vec3], a: Vec3, xp: &[Vec3], vp: &[Vec3]| self.step_anchor_update(st, j, xw, a, xp, vp, mode);
                for i in 0..n {
                    let e = eps_of(i);
                    let dxw = (u(&pert(x1, i, e), anchors[j], xn, vn) - u(&pert(x1, i, -e), anchors[j], xn, vn)) * (0.5 / e);
                    ax[i] += dxw.dot(Vec3(*g));
                    if mode == LagMode::Differentiated {
                        let dxn = (u(x1, anchors[j], &pert(xn, i, e), vn) - u(x1, anchors[j], &pert(xn, i, -e), vn)) * (0.5 / e);
                        let dvn = (u(x1, anchors[j], xn, &pert(vn, i, e / h)) - u(x1, anchors[j], xn, &pert(vn, i, -e / h))) * (0.5 * h / e);
                        ax_n[i] += dxn.dot(Vec3(*g));
                        av_n[i] += dvn.dot(Vec3(*g));
                    }
                }
                for c in 0..3 {
                    let mut ap = anchors[j];
                    let mut am = anchors[j];
                    ap.0[c] += eps_a;
                    am.0[c] -= eps_a;
                    let da = (u(x1, ap, xn, vn) - u(x1, am, xn, vn)) * (0.5 / eps_a);
                    aa[j][c] += da.dot(Vec3(*g));
                }
            }
            // Columns of H = dR/dx_new, Jx = dR/dx_n, Jv = dR/dv_n.
            let r = |xw: &[Vec3], xp: &[Vec3], vp: &[Vec3], a: &[Vec3]| self.step_residual(st, xw, xp, vp, a, mode);
            let mut hmat = vec![0.0; n * n];
            let mut jx = vec![0.0; n * n];
            let mut jv = vec![0.0; n * n];
            for i in 0..n {
                let e = eps_of(i);
                let cols = [
                    (r(&pert(x1, i, e), xn, vn, &anchors), r(&pert(x1, i, -e), xn, vn, &anchors), e),
                    (r(x1, &pert(xn, i, e), vn, &anchors), r(x1, &pert(xn, i, -e), vn, &anchors), e),
                    (r(x1, xn, &pert(vn, i, e / h), &anchors), r(x1, xn, &pert(vn, i, -e / h), &anchors), e / h),
                ];
                for (m, (rp, rm, d)) in [&mut hmat, &mut jx, &mut jv].into_iter().zip(cols) {
                    for row in 0..n {
                        m[row * n + i] = (rp[row] - rm[row]) / (2.0 * d);
                    }
                }
            }
            // w = H^-T (dL/dx_{n+1} + dL/dv_{n+1} / h)
            let c: Vec<f64> = (0..n).map(|i| ax[i] + av[i] / h).collect();
            let mut ht = vec![0.0; n * n];
            for row in 0..n {
                for k in 0..n {
                    ht[k * n + row] = hmat[row * n + k];
                }
            }
            let w = solve_dense_lu(&ht, &c, n);
            let wdot = |rp: &[f64], rm: &[f64], d: f64| -> f64 { (0..n).map(|row| w[row] * (rp[row] - rm[row]) / (2.0 * d)).sum() };
            for (pi, (wp, wm, d)) in perturbed_worlds.iter().enumerate() {
                let rp = wp.step_residual(st, x1, xn, vn, &anchors, mode);
                let rm = wm.step_residual(st, x1, xn, vn, &anchors, mode);
                grad[pi] -= wdot(&rp, &rm, *d);
            }
            for j in 0..nt {
                for cc in 0..3 {
                    let rp = r(x1, xn, vn, &pert_a(&anchors, j, cc, eps_a));
                    let rm = r(x1, xn, vn, &pert_a(&anchors, j, cc, -eps_a));
                    aa[j][cc] -= wdot(&rp, &rm, eps_a);
                }
            }
            for i in 0..n {
                let mut sx = 0.0;
                let mut sv = 0.0;
                for row in 0..n {
                    sx += jx[row * n + i] * w[row];
                    sv += jv[row * n + i] * w[row];
                }
                ax_n[i] += -sx - av[i] / h;
                av_n[i] += -sv;
            }
            // Term anchors: carried ones pass their adjoint to the previous step's return map,
            // fresh ones are functions of x_n.
            ac = HashMap::new();
            for (j, ft) in st.fric.iter().enumerate() {
                if st.carried[j] {
                    ac.insert(ft.pair, aa[j]);
                } else {
                    for i in 0..n {
                        let e = eps_of(i);
                        let da = (self.fresh_anchor(ft.pair, &pert(xn, i, e), &st.kp0) - self.fresh_anchor(ft.pair, &pert(xn, i, -e), &st.kp0)) * (0.5 / e);
                        ax_n[i] += da.dot(Vec3(aa[j]));
                    }
                }
            }
            ax = ax_n;
            av = av_n;
        }
        grad
    }

    /// Not for a World recording a tape or replaying lagged friction (that state is not captured).
    pub fn snapshot(&self) -> WorldState {
        assert!(self.tape.is_none() && self.replay.is_none(), "snapshot: tape recording and lag replay are not captured");
        WorldState {
            x: self.x.clone(),
            v: self.v.clone(),
            time: self.time,
            dt: self.dt,
            kappa: self.kappa,
            kappa_balanced: self.kappa_balanced,
            fine: self.fine.clone(),
            anchors: self.anchors.clone(),
            kin: self.kinematics.iter().map(|k| (k.pose, k.target, k.t_target)).collect(),
            stats: self.stats.clone(),
        }
    }

    /// Load a state taken from a World with the same static data (same scene builder).
    pub fn restore(&mut self, s: &WorldState) {
        assert!(self.tape.is_none() && self.replay.is_none(), "restore: tape recording and lag replay are not captured");
        assert!(
            s.x.len() == self.x.len() && s.kin.len() == self.kinematics.len() && s.fine.len() == self.fine.len(),
            "snapshot from a different scene"
        );
        self.x.clone_from(&s.x);
        self.v.clone_from(&s.v);
        self.time = s.time;
        self.dt = s.dt;
        self.kappa = s.kappa;
        self.kappa_balanced = s.kappa_balanced;
        self.fine.clone_from(&s.fine);
        self.anchors.clone_from(&s.anchors);
        for (k, &(pose, target, t_target)) in self.kinematics.iter_mut().zip(&s.kin) {
            k.pose = pose;
            k.target = target;
            k.t_target = t_target;
        }
        self.stats.clone_from(&s.stats);
    }

    /// Run `f` on an independent copy of this world for every parameter set, in parallel threads.
    pub fn fork_run<P, R, F>(&self, params: &[P], f: F) -> Vec<R>
    where
        P: Sync,
        R: Send,
        F: Fn(&mut World, &P) -> R + Sync,
    {
        let n_threads = thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(params.len().max(1));
        let chunk = params.len().div_ceil(n_threads.max(1)).max(1);
        thread::scope(|sc| {
            let handles: Vec<_> = params
                .chunks(chunk)
                .map(|ps| {
                    let f = &f;
                    sc.spawn(move || {
                        ps.iter()
                            .map(|p| {
                                let mut w = self.clone();
                                f(&mut w, p)
                            })
                            .collect::<Vec<R>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().expect("fork thread panicked")).collect()
        })
    }
}

fn kin_pose_at(kin: &Kinematic, now: f64, t: f64) -> Pose {
    if kin.t_target <= now {
        return kin.target;
    }
    let s = ((t - now) / (kin.t_target - now)).clamp(0.0, 1.0);
    Pose::lerp(&kin.pose, &kin.target, s)
}

#[allow(clippy::too_many_arguments)]
fn add_scalar_term(
    g: &mut [Vec3],
    trip: &mut Vec<(usize, usize, Mat3)>,
    j: &Jac,
    free: &[bool],
    gw: Vec3,
    de: f64,
    d2e: f64,
    need_hess: bool,
) {
    // Gauss-Newton Hessian d2e * grad(d) grad(d)^T (PSD since d2e >= 0).
    let ggt = Mat3::outer(gw, gw) * d2e;
    for a in 0..j.n {
        let ba = j.blocks[a];
        if !free[ba] {
            continue;
        }
        g[ba] += gw * (de * j.coeffs[a]);
        if need_hess {
            for c in 0..j.n {
                let bc = j.blocks[c];
                if free[bc] {
                    trip.push((ba, bc, ggt * (j.coeffs[a] * j.coeffs[c])));
                }
            }
        }
    }
}

/// Nodes on the boundary of a tetrahedral mesh (faces used by exactly one tet).
fn surface_nodes(mesh: &FemMesh) -> Vec<usize> {
    let mut count: HashMap<[usize; 3], usize> = HashMap::new();
    for t in &mesh.tets {
        for f in [[t[0], t[1], t[2]], [t[0], t[1], t[3]], [t[0], t[2], t[3]], [t[1], t[2], t[3]]] {
            let mut k = f;
            k.sort_unstable();
            *count.entry(k).or_insert(0) += 1;
        }
    }
    let mut on = vec![false; mesh.pos.len()];
    for (f, c) in count {
        if c == 1 {
            for i in f {
                on[i] = true;
            }
        }
    }
    (0..on.len()).filter(|&i| on[i]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fr(mu: f64) -> FrictionParams {
        FrictionParams {
            mu_static: mu,
            mu_kinetic: mu,
            v_stribeck: 0.01,
            eps_v: 1e-5,
        }
    }

    fn cube_body(half: f64, mass: f64) -> Body {
        let mut samples = Vec::new();
        for &sx in &[-1.0, 1.0] {
            for &sy in &[-1.0, 1.0] {
                for &sz in &[-1.0, 1.0] {
                    samples.push(Vec3::new(sx * half, sy * half, sz * half));
                }
            }
        }
        let i = mass * (2.0 * half).powi(2) / 6.0;
        Body::from_inertia(
            mass,
            [i, i, i],
            (2.0 * half).powi(3),
            1e8,
            samples,
            Some(Arc::new(BoxShape { half: Vec3::new(half, half, half) })),
            fr(0.5),
            half * 1.7321,
        )
    }

    fn table() -> Arc<dyn Sdf> {
        Arc::new(ContactGeometry::Plane {
            point: Vec3::ZERO,
            normal: Vec3::new(0.0, 0.0, 1.0),
        })
    }

    #[test]
    fn free_flight_fine_and_coarse_match_backward_euler_closed_form() {
        let g = Vec3::new(0.0, 0.0, -9.81);
        let h = 0.01;
        for mf in [None, Some(5e-3)] {
            let mut opts = SolverOptions::reference();
            opts.dt_max = h;
            opts.multi_fidelity = mf;
            let mut w = World::new(g, opts);
            w.add_static(table(), fr(0.5));
            let v0 = Vec3::new(0.3, 0.0, 1.0);
            w.add_body(cube_body(0.01, 0.1), Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, 1.0)), v0, Vec3::new(0.0, 0.0, 2.0));
            w.advance_to(0.2);
            // backward Euler: v_n = v0 + n h g, x_n = x0 + h sum_{k=1..n} v_k
            let n = 20.0;
            let expect = Vec3::new(0.0, 0.0, 1.0) + v0 * (n * h) + g * (h * h * n * (n + 1.0) / 2.0);
            let err = (w.body_pos(0) - expect).norm();
            assert!(err < 1e-9, "mf={mf:?}: free-flight position error {err:e}");
            let a = w.body_mat(0);
            assert!((a.transpose().mul_mat(a) - Mat3::IDENTITY).frobenius_sq() < 1e-10);
            if mf.is_some() {
                assert!(w.stats.coarse_body_steps == 20, "expected all-coarse flight, got {:?}", w.stats);
            }
        }
    }

    #[test]
    fn resting_gap_below_d_hat_for_body_on_table_and_stacked_bodies() {
        for opts in [SolverOptions::fast(), SolverOptions::reference()] {
            let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
            w.add_static(table(), fr(0.5));
            w.add_body(cube_body(0.01, 0.1), Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, 0.0102)), Vec3::ZERO, Vec3::ZERO);
            w.add_body(cube_body(0.008, 0.05), Pose::new(Mat3::IDENTITY, Vec3::new(0.001, 0.0, 0.0285)), Vec3::ZERO, Vec3::ZERO);
            w.advance_to(0.5);
            let gaps: Vec<f64> = w.contacts().iter().map(|c| c.gap).collect();
            assert!(gaps.len() >= 8, "expected table and stack contacts, got {}", gaps.len());
            let max_gap = gaps.iter().cloned().fold(0.0, f64::max);
            assert!(w.stats.min_gap > 0.0 && max_gap < opts.d_hat, "gaps {gaps:?}");
            // total support force on the table balances the weight of both bodies
            let f_table: f64 = w.contacts().iter().filter(|c| c.shape == ShapeSrc::Static(0)).map(|c| c.force).sum();
            assert!((f_table - 0.15 * 9.81).abs() < 0.02 * 0.15 * 9.81, "table force {f_table}");
            assert!(w.body_pos(1).0[2] > 0.0279 && w.body_pos(1).0[2] < 0.0281, "stack z {}", w.body_pos(1).0[2]);
        }
    }

    /// A body hung on an impedance spring to a kinematic target settles at the target minus the weight
    /// over the stiffness (per axis), follows a moving target, and the damper removes the oscillation.
    #[test]
    fn spring_settles_at_weight_over_stiffness_and_follows_target() {
        for &(kz, kd) in &[(400.0, 30.0), (1600.0, 60.0)] {
            let mut opts = SolverOptions::fast();
            opts.multi_fidelity = None;
            let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), opts);
            let target = Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, 1.0));
            let b = w.add_body(cube_body(0.01, 0.5), target, Vec3::ZERO, Vec3::ZERO);
            let k = w.add_kinematic(Vec::new(), None, fr(0.5), 0.01, target);
            w.add_spring(Spring { body: b, kin: k, stiffness: Vec3::new(900.0, 900.0, kz), damping: kd });
            w.advance_to(3.0);
            let sag = 1.0 - w.body_pos(0).0[2];
            let expect = 0.5 * 9.81 / kz;
            assert!((sag - expect).abs() < 1e-3 * expect, "k={kz}: sag {sag} vs m g / k = {expect}");
            w.set_kinematic_target(k, Pose::new(Mat3::IDENTITY, Vec3::new(0.01, 0.0, 1.0)), 3.5);
            w.advance_to(6.0);
            assert!((w.body_pos(0).0[0] - 0.01).abs() < 1e-6, "k={kz}: x {} does not follow the target", w.body_pos(0).0[0]);
        }
    }

    #[test]
    fn forks_are_independent_and_deterministic() {
        let mut w = World::new(Vec3::new(0.0, 0.0, -9.81), SolverOptions::fast());
        w.add_static(table(), fr(0.5));
        w.add_body(cube_body(0.01, 0.1), Pose::new(Mat3::IDENTITY, Vec3::new(0.0, 0.0, 0.0102)), Vec3::new(0.2, 0.0, 0.0), Vec3::ZERO);
        let mus = [0.1, 0.3, 0.1];
        let res = w.fork_run(&mus, |fw, &mu| {
            fw.statics[0].friction = fr(mu);
            fw.advance_to(0.2);
            fw.body_pos(0).0[0]
        });
        assert_eq!(res[0], res[2]);
        assert!(res[0] > res[1], "lower friction must slide farther: {res:?}");
        let mut seq = w.clone();
        seq.statics[0].friction = fr(0.3);
        seq.advance_to(0.2);
        assert_eq!(seq.body_pos(0).0[0], res[1]);
        assert_eq!(w.time, 0.0);
    }
}
