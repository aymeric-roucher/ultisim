//! Batched independent World environments for data generation, on a persistent thread pool.

use std::panic::{self, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::world::{World, WorldState};

/// splitmix64 mapped to [-1, 1).
pub fn unit(seed: u64, stream: u64) -> f64 {
    let mut z = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(stream.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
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
}
