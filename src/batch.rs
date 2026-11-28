//! Batched independent environments for data generation.
//!
//! `AbdBatch` holds N copies of one AffineBody + analytic-SDF contact scene. Per-environment state
//! (q, q_dot, friction anchors) lives either in structure-of-arrays storage (`Layout::Soa`: one
//! contiguous array per field, static data such as sample points shared once) or as one full
//! `AffineBody` per environment (`Layout::Aos`, the unoptimised reference). Steps are spread over
//! `threads` threads in contiguous chunks, either on a persistent `Pool` (`pool: true`, workers kept alive
//! between steps) or on scoped threads spawned per dispatch (`pool: false`). Every switch is a pure scheduling / memory-layout
//! choice, so results must be bitwise identical to stepping each environment alone (tested below);
//! `max_newton` is the one switch that trades accuracy for speed.
//!
//! The monolithic world of the solver track can plug in later by providing the same three
//! operations on its own state type: step one environment, snapshot, restore.

use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::abd::AffineBody;
use crate::ipc::{ContactGeometry, FrictionParams, IpcParams};
use crate::math::{Mat3, Vec3};
use crate::world::{World, WorldState};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Soa,
    Aos,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchConfig {
    pub threads: usize,
    pub layout: Layout,
    pub max_newton: usize,
    /// 0: one contiguous chunk per thread (static). c > 0: chunks of c environments pulled from a
    /// shared queue (dynamic, balances the M4's mixed performance / efficiency cores).
    pub chunk: usize,
    /// Keep the worker threads alive between dispatches (true) or spawn them per dispatch (false).
    pub pool: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum SceneKind {
    /// Bolt contact ring dropped into a 45-deg chamfered hole (as `SimWorld::run_hole_insertion_test`),
    /// with the start offset jittered by up to `jitter_m` per axis.
    ChamferHole { jitter_m: f64 },
    /// M24x70 bolt leaning on a fixture wall (as `SimWorld::run_leaning_bolt_test`), lean angle
    /// `lean_deg` past tip-over, jittered by up to `jitter_deg`.
    LeaningBolt { lean_deg: f64, jitter_deg: f64 },
}

pub struct AbdScene {
    pub kind: SceneKind,
    pub template: AffineBody,
    pub geoms: Vec<ContactGeometry>,
    pub ipc: IpcParams,
    pub friction: FrictionParams,
    pub gravity: Vec3,
    pub dt: f64,
}

/// Full state of one environment: enough to snapshot, fork and restore it exactly.
#[derive(Clone, Debug, PartialEq)]
pub struct EnvState {
    pub q: [f64; 12],
    pub q_dot: [f64; 12],
    pub anchors: Vec<Option<Vec3>>,
}

enum Storage {
    Soa {
        q: Vec<[f64; 12]>,
        q_dot: Vec<[f64; 12]>,
        anchors: Vec<Option<Vec3>>,
    },
    Aos(Vec<AffineBody>),
}

pub struct AbdBatch {
    pub scene: AbdScene,
    pub cfg: BatchConfig,
    pub seeds: Vec<u64>,
    /// Minimum contact clearance of each environment during its last step (m).
    pub clearance: Vec<f64>,
    n_slots: usize,
    storage: Storage,
    pool: Option<Pool>,
}

/// splitmix64 mapped to [-1, 1).
fn unit(seed: u64, stream: u64) -> f64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(stream.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
}

fn pose_to_q(pos: Vec3, rot: Mat3) -> [f64; 12] {
    let mut q = [0.0; 12];
    q[0..3].copy_from_slice(&pos.0);
    for c in 0..3 {
        q[3 + c * 3..6 + c * 3].copy_from_slice(&rot.col(c).0);
    }
    q
}

const HOLE_TOP_Z: f64 = 0.04;
const BOLT_LEN: f64 = 0.070;
const BOLT_R_HEAD: f64 = 0.018;
const BOLT_R_SHANK: f64 = 0.012;

impl AbdScene {
    pub fn new(kind: SceneKind) -> Self {
        match kind {
            SceneKind::ChamferHole { .. } => {
                let (r_part, h_part) = (0.0125, 0.020);
                let mut samples = Vec::new();
                for k in 0..8 {
                    let (s, c) = ((k as f64) * std::f64::consts::TAU / 8.0).sin_cos();
                    samples.push(Vec3::new(r_part * c, r_part * s, -0.5 * h_part));
                    samples.push(Vec3::new(r_part * c, r_part * s, 0.5 * h_part));
                }
                let mass = 0.030;
                Self {
                    kind,
                    template: AffineBody::new(
                        Vec3::ZERO,
                        Mat3::IDENTITY,
                        mass,
                        [mass * 1.5e-4, mass * 1.5e-4, mass * 1.0e-4],
                        2.0e-5,
                        1.0e9,
                        samples,
                    ),
                    geoms: vec![ContactGeometry::ChamferedHole {
                        center_xy: [0.0, 0.0],
                        top_z: HOLE_TOP_Z,
                        depth: 0.035,
                        hole_radius: 0.014,
                        chamfer_depth: 0.008,
                        chamfer_radius: 0.022,
                    }],
                    ipc: IpcParams { d_hat: 1.5e-3, kappa: 2.0e4 },
                    friction: FrictionParams {
                        mu_static: 0.12,
                        mu_kinetic: 0.10,
                        v_stribeck: 0.02,
                        eps_v: 1e-4,
                    },
                    gravity: Vec3::new(0.0, 0.0, -9.81),
                    dt: 0.025,
                }
            }
            SceneKind::LeaningBolt { .. } => {
                let mut samples = Vec::new();
                for k in 0..6 {
                    let (s, c) = ((k as f64) * std::f64::consts::TAU / 6.0).sin_cos();
                    samples.push(Vec3::new(BOLT_R_HEAD * c, BOLT_R_HEAD * s, -0.5 * BOLT_LEN));
                    samples.push(Vec3::new(BOLT_R_SHANK * c, BOLT_R_SHANK * s, 0.5 * BOLT_LEN));
                }
                let mass: f64 = 0.035;
                let i_side = mass * (BOLT_LEN * BOLT_LEN / 12.0 + BOLT_R_HEAD * BOLT_R_HEAD / 4.0);
                Self {
                    kind,
                    template: AffineBody::new(
                        Vec3::ZERO,
                        Mat3::IDENTITY,
                        mass,
                        [i_side, i_side, mass * BOLT_R_HEAD * BOLT_R_HEAD / 2.0],
                        3.0e-5,
                        2.0e9,
                        samples,
                    ),
                    geoms: vec![
                        ContactGeometry::Plane { point: Vec3::ZERO, normal: Vec3::new(0.0, 0.0, 1.0) },
                        ContactGeometry::Plane { point: Vec3::ZERO, normal: Vec3::new(1.0, 0.0, 0.0) },
                    ],
                    ipc: IpcParams { d_hat: 8.0e-4, kappa: 5.0e4 },
                    friction: FrictionParams {
                        mu_static: 0.55,
                        mu_kinetic: 0.40,
                        v_stribeck: 0.01,
                        eps_v: 1.0e-6,
                    },
                    gravity: Vec3::new(0.0, 0.0, -9.81),
                    dt: 0.05,
                }
            }
        }
    }

    /// Initial generalized coordinates of the environment with this seed.
    pub fn initial_q(&self, seed: u64) -> [f64; 12] {
        match self.kind {
            SceneKind::ChamferHole { jitter_m } => pose_to_q(
                Vec3::new(
                    0.0045 + jitter_m * unit(seed, 0),
                    0.001 + jitter_m * unit(seed, 1),
                    HOLE_TOP_Z + 0.013,
                ),
                Mat3::IDENTITY,
            ),
            SceneKind::LeaningBolt { lean_deg, jitter_deg } => {
                let tip_over_deg = (BOLT_R_HEAD / (0.5 * BOLT_LEN)).atan().to_degrees();
                let theta = (tip_over_deg + lean_deg + jitter_deg * unit(seed, 0)).to_radians();
                let rot = Mat3::rot_y(-theta);
                let gap0 = 3.0e-4;
                let (mut min_x, mut min_z) = (f64::INFINITY, f64::INFINITY);
                for &lp in &self.template.sample_points {
                    let w = rot.mul_vec(lp);
                    min_x = min_x.min(w.0[0]);
                    min_z = min_z.min(w.0[2]);
                }
                pose_to_q(Vec3::new(-min_x + gap0, 0.0, -min_z + gap0), rot)
            }
        }
    }

    /// A standalone body for this seed (the unoptimised reference path).
    pub fn body(&self, seed: u64) -> AffineBody {
        let mut b = self.template.clone();
        b.q = self.initial_q(seed);
        b.q_dot = [0.0; 12];
        b.anchors = vec![None; self.n_slots()];
        b
    }

    pub fn n_slots(&self) -> usize {
        self.template.sample_points.len() * self.geoms.len()
    }

    fn step_body(&self, b: &mut AffineBody, max_newton: usize) -> f64 {
        b.step_ipc(&self.geoms, self.ipc, self.friction, self.gravity, self.dt, max_newton)
    }
}

/// Split `len` items into `parts` contiguous chunk lengths that differ by at most one.
fn chunk_lens(len: usize, parts: usize) -> Vec<usize> {
    let parts = parts.clamp(1, len.max(1));
    (0..parts).map(|p| len / parts + usize::from(p < len % parts)).collect()
}

impl AbdBatch {
    pub fn new(scene: AbdScene, n: usize, cfg: BatchConfig, base_seed: u64) -> Self {
        assert!(cfg.threads >= 1, "threads must be >= 1");
        let seeds: Vec<u64> = (0..n as u64).map(|i| base_seed + i).collect();
        let n_slots = scene.n_slots();
        let storage = match cfg.layout {
            Layout::Soa => Storage::Soa {
                q: seeds.iter().map(|&s| scene.initial_q(s)).collect(),
                q_dot: vec![[0.0; 12]; n],
                anchors: vec![None; n * n_slots],
            },
            Layout::Aos => Storage::Aos(seeds.iter().map(|&s| scene.body(s)).collect()),
        };
        let pool = cfg.pool.then(|| Pool::new(cfg.threads));
        Self { scene, cfg, seeds, clearance: vec![f64::INFINITY; n], n_slots, storage, pool }
    }

    pub fn len(&self) -> usize {
        self.seeds.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seeds.is_empty()
    }

    /// Advance every environment by `k` steps. Threads are dispatched once per call, so `k = 1`
    /// is the closed-loop case (new actions every step) and `k > 1` the open-loop case.
    pub fn step_n(&mut self, k: usize) {
        let scene = &self.scene;
        let max_newton = self.cfg.max_newton;
        let n = self.seeds.len();
        let threads = self.cfg.threads;
        let lens = match self.cfg.chunk {
            0 => chunk_lens(n, threads),
            c => (0..n.div_ceil(c)).map(|j| c.min(n - j * c)).collect(),
        };
        let n_slots = self.n_slots;
        let mut clr_rest: &mut [f64] = &mut self.clearance;
        match &mut self.storage {
            Storage::Aos(bodies) => {
                let mut rest: &mut [AffineBody] = bodies;
                let mut jobs = Vec::with_capacity(lens.len());
                for &l in &lens {
                    let (b, r) = rest.split_at_mut(l);
                    let (c, cr) = clr_rest.split_at_mut(l);
                    rest = r;
                    clr_rest = cr;
                    jobs.push((b, c));
                }
                let run = |(bodies, clr): (&mut [AffineBody], &mut [f64])| {
                    for (b, c) in bodies.iter_mut().zip(clr.iter_mut()) {
                        for _ in 0..k {
                            *c = scene.step_body(b, max_newton);
                        }
                    }
                };
                dispatch_jobs(self.pool.as_ref(), jobs, threads, run);
            }
            Storage::Soa { q, q_dot, anchors } => {
                let (mut qr, mut qdr, mut ar): (&mut [[f64; 12]], &mut [[f64; 12]], &mut [Option<Vec3>]) =
                    (q, q_dot, anchors);
                let mut jobs = Vec::with_capacity(lens.len());
                for &l in &lens {
                    let (a, r) = qr.split_at_mut(l);
                    qr = r;
                    let (b, r) = qdr.split_at_mut(l);
                    qdr = r;
                    let (c, r) = ar.split_at_mut(l * n_slots);
                    ar = r;
                    let (d, r) = clr_rest.split_at_mut(l);
                    clr_rest = r;
                    jobs.push((a, b, c, d));
                }
                let run = |(q, qd, an, clr): (&mut [[f64; 12]], &mut [[f64; 12]], &mut [Option<Vec3>], &mut [f64])| {
                    // One scratch body per thread carries the shared static data (mass, samples).
                    let mut b = scene.template.clone();
                    b.anchors = vec![None; n_slots];
                    for i in 0..q.len() {
                        b.q = q[i];
                        b.q_dot = qd[i];
                        b.anchors.copy_from_slice(&an[i * n_slots..(i + 1) * n_slots]);
                        for _ in 0..k {
                            clr[i] = scene.step_body(&mut b, max_newton);
                        }
                        q[i] = b.q;
                        qd[i] = b.q_dot;
                        an[i * n_slots..(i + 1) * n_slots].copy_from_slice(&b.anchors);
                    }
                };
                dispatch_jobs(self.pool.as_ref(), jobs, threads, run);
            }
        }
    }

    pub fn step(&mut self) {
        self.step_n(1);
    }

    pub fn snapshot(&self, i: usize) -> EnvState {
        match &self.storage {
            Storage::Soa { q, q_dot, anchors } => EnvState {
                q: q[i],
                q_dot: q_dot[i],
                anchors: anchors[i * self.n_slots..(i + 1) * self.n_slots].to_vec(),
            },
            Storage::Aos(bodies) => EnvState {
                q: bodies[i].q,
                q_dot: bodies[i].q_dot,
                anchors: bodies[i].anchors.clone(),
            },
        }
    }

    pub fn restore(&mut self, i: usize, s: &EnvState) {
        assert_eq!(s.anchors.len(), self.n_slots, "snapshot from a different scene");
        match &mut self.storage {
            Storage::Soa { q, q_dot, anchors } => {
                q[i] = s.q;
                q_dot[i] = s.q_dot;
                anchors[i * self.n_slots..(i + 1) * self.n_slots].copy_from_slice(&s.anchors);
            }
            Storage::Aos(bodies) => {
                bodies[i].q = s.q;
                bodies[i].q_dot = s.q_dot;
                bodies[i].anchors.copy_from_slice(&s.anchors);
            }
        }
        self.clearance[i] = f64::INFINITY;
    }

    /// Copy environment `src` into `dst` (fork).
    pub fn copy_env(&mut self, src: usize, dst: usize) {
        let s = self.snapshot(src);
        self.restore(dst, &s);
    }

    /// Reset environment `i` to its seed's initial state; `seed` replaces its seed.
    pub fn reset(&mut self, i: usize, seed: u64) {
        self.seeds[i] = seed;
        let s = EnvState {
            q: self.scene.initial_q(seed),
            q_dot: [0.0; 12],
            anchors: vec![None; self.n_slots],
        };
        self.restore(i, &s);
    }

    pub fn q(&self, i: usize) -> [f64; 12] {
        match &self.storage {
            Storage::Soa { q, .. } => q[i],
            Storage::Aos(bodies) => bodies[i].q,
        }
    }

    /// Bytes of per-environment state (stack + heap), excluding data shared across the batch.
    pub fn bytes_per_env(&self) -> usize {
        let anchor = std::mem::size_of::<Option<Vec3>>();
        let per_env_common = std::mem::size_of::<u64>() + std::mem::size_of::<f64>(); // seed, clearance
        match &self.storage {
            Storage::Soa { .. } => per_env_common + 2 * std::mem::size_of::<[f64; 12]>() + self.n_slots * anchor,
            Storage::Aos(bodies) => {
                let b = &bodies[0];
                per_env_common
                    + std::mem::size_of::<AffineBody>()
                    + b.sample_points.capacity() * std::mem::size_of::<Vec3>()
                    + b.anchors.capacity() * anchor
            }
        }
    }
}

/// N environments of one World scene. Static data (bodies, shapes, options) lives once in `template`;
/// each environment is only its `WorldState`. A step restores a state into a per-job scratch World,
/// advances it and snapshots it back, so results are bitwise those of advancing each World alone.
pub struct WorldBatch {
    pub template: World,
    pub states: Vec<WorldState>,
    pub threads: usize,
    /// Environments per job pulled from the shared queue.
    pub chunk: usize,
    pool: Option<Pool>,
}

impl WorldBatch {
    pub fn new(template: World, states: Vec<WorldState>, threads: usize, chunk: usize, pool: bool) -> Self {
        assert!(threads >= 1 && chunk >= 1, "threads and chunk must be >= 1");
        let pool = pool.then(|| Pool::new(threads));
        Self { template, states, threads, chunk, pool }
    }

    pub fn len(&self) -> usize {
        self.states.len()
    }

    pub fn is_empty(&self) -> bool {
        self.states.is_empty()
    }

    /// Advance every environment to simulated time `t` (environments already there do not move).
    pub fn advance_to(&mut self, t: f64) {
        let template = &self.template;
        let jobs: Vec<&mut [WorldState]> = self.states.chunks_mut(self.chunk).collect();
        dispatch_jobs(self.pool.as_ref(), jobs, self.threads, |job: &mut [WorldState]| {
            let mut w = template.clone();
            for s in job {
                w.restore(s);
                w.advance_to(t);
                *s = w.snapshot();
            }
        });
    }

    /// Mean bytes of per-environment state (the template is shared and not counted).
    pub fn bytes_per_env(&self) -> usize {
        self.states.iter().map(WorldState::bytes).sum::<usize>() / self.states.len().max(1)
    }
}

/// Run `jobs` on `threads` workers that pull from one shared queue: the pool's persistent workers
/// plus the caller when `pool` is given, otherwise scoped threads spawned for this call.
pub fn dispatch_jobs<J: Send, F: Fn(J) + Sync>(pool: Option<&Pool>, jobs: Vec<J>, threads: usize, run: F) {
    let workers = threads.min(jobs.len());
    if workers <= 1 {
        jobs.into_iter().for_each(&run);
        return;
    }
    let queue = Mutex::new(jobs);
    let drain = || loop {
        let job = queue.lock().expect("batch queue poisoned").pop();
        match job {
            Some(j) => run(j),
            None => break,
        }
    };
    if let Some(p) = pool {
        p.run(&drain);
        return;
    }
    thread::scope(|s| {
        let handles: Vec<_> = (0..workers).map(|_| s.spawn(drain)).collect();
        for h in handles {
            h.join().expect("batch worker panicked");
        }
    });
}

/// A borrowed job with its lifetime erased; `Pool::run` does not return before every worker is done
/// with it, so the borrow outlives every use.
#[derive(Clone, Copy)]
struct Job(*const (dyn Fn() + Sync + 'static));
// SAFETY: the pointee is Sync and is only called while `Pool::run` keeps it alive.
unsafe impl Send for Job {}

const POOL_THREAD: &str = "ultisim-pool";

struct PoolState {
    epoch: u64,
    job: Option<Job>,
    running: usize,
    panicked: bool,
    quit: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    start: Condvar,
    done: Condvar,
}

/// Persistent worker threads: `run(f)` calls `f` once on each of `threads - 1` workers and on the
/// caller, and returns when all calls have returned.
pub struct Pool {
    shared: Arc<PoolShared>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl Pool {
    pub fn new(threads: usize) -> Self {
        assert!(threads >= 1, "threads must be >= 1");
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState { epoch: 0, job: None, running: 0, panicked: false, quit: false }),
            start: Condvar::new(),
            done: Condvar::new(),
        });
        let workers = (1..threads)
            .map(|_| {
                let sh = Arc::clone(&shared);
                thread::Builder::new().name(POOL_THREAD.into()).spawn(move || {
                    let mut seen = 0;
                    loop {
                        let job = {
                            let mut st = sh.state.lock().expect("pool state poisoned");
                            while st.epoch == seen && !st.quit {
                                st = sh.start.wait(st).expect("pool state poisoned");
                            }
                            if st.quit {
                                return;
                            }
                            seen = st.epoch;
                            st.job.expect("pool woke without a job")
                        };
                        // SAFETY: `run` keeps the job alive until `running` reaches 0 below.
                        let ok = panic::catch_unwind(AssertUnwindSafe(|| unsafe { (*job.0)() })).is_ok();
                        let mut st = sh.state.lock().expect("pool state poisoned");
                        st.panicked |= !ok;
                        st.running -= 1;
                        if st.running == 0 {
                            sh.done.notify_one();
                        }
                    }
                })
                .expect("could not spawn pool worker")
            })
            .collect();
        Self { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    pub fn run(&self, f: &(dyn Fn() + Sync)) {
        if self.workers.is_empty() {
            f();
            return;
        }
        // SAFETY: lifetime erasure only; this function waits for every worker before returning.
        let job = Job(unsafe { std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(f) });
        {
            let mut st = self.shared.state.lock().expect("pool state poisoned");
            st.job = Some(job);
            st.running = self.workers.len();
            st.epoch += 1;
        }
        self.shared.start.notify_all();
        let mine = panic::catch_unwind(AssertUnwindSafe(f));
        let mut st = self.shared.state.lock().expect("pool state poisoned");
        while st.running > 0 {
            st = self.shared.done.wait(st).expect("pool state poisoned");
        }
        st.job = None;
        let worker_panicked = std::mem::replace(&mut st.panicked, false);
        drop(st);
        if let Err(e) = mine {
            panic::resume_unwind(e);
        }
        assert!(!worker_panicked, "batch worker panicked");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.state.lock().expect("pool state poisoned").quit = true;
        self.shared.start.notify_all();
        for h in self.workers.drain(..) {
            h.join().expect("pool worker panicked outside a job");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::SimWorld;

    fn reference(scene: &AbdScene, seeds: &[u64], steps: usize, max_newton: usize) -> Vec<[f64; 12]> {
        seeds
            .iter()
            .map(|&s| {
                let mut b = scene.body(s);
                for _ in 0..steps {
                    scene.step_body(&mut b, max_newton);
                }
                b.q
            })
            .collect()
    }

    /// Every layout and thread count gives bitwise the same trajectories as stepping each body alone,
    /// and the unjittered hole environment reproduces `SimWorld::run_hole_insertion_test`.
    #[test]
    fn batch_is_bitwise_equal_to_serial_reference() {
        let kinds = [
            SceneKind::ChamferHole { jitter_m: 0.0015 },
            SceneKind::LeaningBolt { lean_deg: 8.0, jitter_deg: 3.0 },
        ];
        for kind in kinds {
            for layout in [Layout::Soa, Layout::Aos] {
                for (threads, chunk, pool) in [(1, 0, false), (3, 0, false), (3, 2, false), (3, 2, true)] {
                    let cfg = BatchConfig { threads, layout, max_newton: 10, chunk, pool };
                    let mut batch = AbdBatch::new(AbdScene::new(kind), 7, cfg, 11);
                    for _ in 0..20 {
                        batch.step();
                    }
                    let want = reference(&batch.scene, &batch.seeds, 20, 10);
                    for i in 0..batch.len() {
                        assert_eq!(batch.q(i), want[i], "{kind:?} {layout:?} threads={threads} chunk={chunk} pool={pool} env {i}");
                    }
                }
            }
        }

        let cfg = BatchConfig { threads: 2, layout: Layout::Soa, max_newton: 16, chunk: 0, pool: true };
        let mut batch = AbdBatch::new(AbdScene::new(SceneKind::ChamferHole { jitter_m: 0.0 }), 3, cfg, 0);
        batch.step_n(80);
        let p = batch.q(2);
        let radial_err_mm = (p[0] * p[0] + p[1] * p[1]).sqrt() * 1e3;
        let depth_mm = (HOLE_TOP_Z - (p[2] - 0.010)) * 1e3;
        let (_, want_radial, want_depth) = SimWorld::run_hole_insertion_test(false);
        assert_eq!((radial_err_mm, depth_mm), (want_radial, want_depth));
    }

    /// Snapshot / restore / copy / reset are exact: a restored or forked environment replays the
    /// same future bit for bit, and reset returns the seed's initial state.
    #[test]
    fn snapshot_restore_copy_reset_are_exact() {
        for layout in [Layout::Soa, Layout::Aos] {
            let cfg = BatchConfig { threads: 2, layout, max_newton: 10, chunk: 1, pool: true };
            let kind = SceneKind::LeaningBolt { lean_deg: 8.0, jitter_deg: 3.0 };
            let mut batch = AbdBatch::new(AbdScene::new(kind), 4, cfg, 5);
            batch.step_n(10);
            let snap = batch.snapshot(1);
            batch.copy_env(1, 3);
            batch.step_n(10);
            assert_eq!(batch.q(1), batch.q(3), "{layout:?}: fork diverged");
            let after = batch.snapshot(1);
            batch.restore(1, &snap);
            batch.step_n(10);
            assert_eq!(batch.snapshot(1), after, "{layout:?}: restored env did not replay its future");
            assert_ne!(after, snap, "{layout:?}: env did not move");
            batch.reset(0, 99);
            assert_eq!(batch.q(0), batch.scene.initial_q(99));
            assert_eq!(batch.snapshot(0).q_dot, [0.0; 12]);
        }
    }

    /// The pool keeps its threads: 30 dispatches run on the same `threads` OS threads (caller included),
    /// every dispatch uses all of them, and a worker panic reaches the caller. Spawning per dispatch
    /// creates new threads every time.
    #[test]
    fn pool_reuses_its_threads_and_raises_worker_panics() {
        use std::collections::HashSet;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let threads = 3;
        let pool = Pool::new(threads);
        for (p, want_reuse) in [(Some(&pool), true), (None, false)] {
            let ids = Mutex::new(HashSet::new());
            for _ in 0..30 {
                let calls = AtomicUsize::new(0);
                let jobs: Vec<usize> = (0..threads).collect();
                dispatch_jobs(p, jobs, threads, |_| {
                    ids.lock().unwrap().insert(thread::current().id());
                    calls.fetch_add(1, Ordering::SeqCst);
                    // hold the job long enough that every worker takes one
                    thread::sleep(std::time::Duration::from_millis(2));
                });
                assert_eq!(calls.into_inner(), threads);
            }
            let n = ids.into_inner().unwrap().len();
            assert_eq!(n <= threads, want_reuse, "pool={}: {n} distinct threads over 30 dispatches", p.is_some());
        }
        let hit = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.run(&|| {
                if thread::current().name() == Some(POOL_THREAD) {
                    panic!("worker failure");
                }
            })
        }));
        assert!(hit.is_err(), "worker panic was swallowed");
        let ran = AtomicUsize::new(0);
        pool.run(&|| {
            ran.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(ran.into_inner(), threads, "pool unusable after a worker panic");
    }

    /// World environments through the step / snapshot / restore interface: every thread count, chunking
    /// and pool setting gives bitwise the trajectories of advancing each World alone, and a restored or
    /// forked environment replays the same future.
    #[test]
    fn world_batch_is_bitwise_equal_to_serial_worlds_and_forks_exactly() {
        use crate::scene::{hole_insertion_world, leaning_bolt_world};
        use crate::world::SolverOptions;
        let opts = SolverOptions::fast();
        let scenes: [(&str, Box<dyn Fn(u64) -> World>); 2] = [
            ("leaning", Box::new(move |seed| leaning_bolt_world(8.0 + 3.0 * unit(seed, 0), opts))),
            ("hole", Box::new(move |seed| hole_insertion_world(false, [0.0015 * unit(seed, 0), 0.0015 * unit(seed, 1)], opts))),
        ];
        for (name, make) in &scenes {
            let seeds: Vec<u64> = (0..5).collect();
            let times = [0.05, 0.10, 0.15, 0.20];
            let want: Vec<WorldState> = seeds
                .iter()
                .map(|&s| {
                    let mut w = make(s);
                    for &t in &times {
                        w.advance_to(t);
                    }
                    w.snapshot()
                })
                .collect();
            for (threads, chunk, pool) in [(1, 1, false), (3, 1, false), (3, 2, true), (4, 1, true)] {
                let mut batch = WorldBatch::new(make(0), seeds.iter().map(|&s| make(s).snapshot()).collect(), threads, chunk, pool);
                for &t in &times {
                    batch.advance_to(t);
                }
                for i in 0..seeds.len() {
                    assert!(batch.states[i] == want[i], "{name} threads={threads} chunk={chunk} pool={pool} env {i}");
                }
                assert!(batch.bytes_per_env() > 0);
                // fork env 1 into 3, restore env 2 to an earlier snapshot: both replay exactly
                let snap = batch.states[2].clone();
                batch.states[3] = batch.states[1].clone();
                batch.advance_to(0.3);
                assert!(batch.states[1] == batch.states[3], "{name}: fork diverged");
                let after = batch.states[2].clone();
                batch.states[2] = snap;
                batch.advance_to(0.3);
                assert!(batch.states[2] == after, "{name}: restored env did not replay its future");
            }
        }
    }
    /// Starts jittered by up to 1.5 mm per axis never fail a World step. With the pocket as ONE distance
    /// field, 25 of 200 chamfered-hole starts and 3 of 200 hex-pocket starts ended in LineSearchFailed or
    /// NewtonNotConverged at dt_min: a bottom sample sat on the bisector of the concave floor-wall corner,
    /// where min(floor distance, wall distance) has a kink and the barrier energy rises on both sides.
    #[test]
    fn world_jittered_starts_never_fail() {
        use crate::scene::{fixture_seat_world, hole_insertion_world, FixtureSeat};
        use crate::world::SolverOptions;
        let opts = SolverOptions::fast();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        // ULTISIM_JITTER_MESH_STARTS=200 runs the real-mesh case on 200 starts (about 30 s of CPU each).
        let mesh_starts: u64 = std::env::var("ULTISIM_JITTER_MESH_STARTS").map_or(8, |v| v.parse().expect("ULTISIM_JITTER_MESH_STARTS: a count"));
        let cases: [(&str, u64, f64, World); 4] = [
            ("bolt in chamfered hole", 200, 1.0, hole_insertion_world(false, [0.0, 0.0], opts)),
            ("part in hex pocket", 200, 1.0, hole_insertion_world(true, [0.0, 0.0], opts)),
            ("M16 bolt in the analytic bore", 200, 0.6, fixture_seat_world(FixtureSeat::BoltM16Bore, true, [0.0, 0.0], opts).world),
            ("M16 bolt in the real fixture mesh", mesh_starts, 0.6, fixture_seat_world(FixtureSeat::BoltM16Bore, false, [0.0, 0.0], opts).world),
        ];
        for (name, n, t_end, template) in cases {
            let states: Vec<WorldState> = (0..n)
                .map(|seed| {
                    let mut s = template.snapshot();
                    s.x[0] = s.x[0] + Vec3::new(0.0015 * unit(seed, 0), 0.0015 * unit(seed, 1), 0.0);
                    s
                })
                .collect();
            let mut batch = WorldBatch::new(template, states, threads, 1, true);
            let steps = (t_end / 0.05_f64).round() as usize;
            for k in 1..=steps {
                batch.advance_to(0.05 * k as f64);
            }
            for (seed, s) in batch.states.iter().enumerate() {
                assert!(s.stats.min_gap > 0.0 && s.x.iter().all(|v| v.0.iter().all(|c| c.is_finite())), "{name} seed {seed}");
            }
        }
    }
}
