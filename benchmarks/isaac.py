"""Isaac Sim side of UltiBench: fits and scores isaac_default and isaac_tuned on every case, through a pool of
benchmarks/isaac_worker.py servers (one Kit process each, each pinned to its own core).

    python benchmarks/isaac.py PACK OUT_JSON [--subset N] [--cases a,b] [--servers 8] [--eval-cache FILE]

--eval-cache appends every phase 1 evaluation (job and result) to FILE and reads it back on start, so a run on a
preemptible GPU container resumes where it stopped; the exclusive test replay of phase 2 is never cached.

Fairness (same rules as ultibench_cases for MuJoCo, train split only):
  - physical parameters use the SAME searches as ultisim and MuJoCo: ultibench_cases.fit_log_grid over MU_GRID
    (mit_push, peg_hex_real), fit_cd over RING_PHYS_GRID (copper_rings) and GRIP_MJ_GRID (ur12e_gripper, the part
    stop, as MuJoCo: both run the same 2f140.xml linkage), elasto_fit_e over E_GRID (silicone_biaxial);
  - isaac_default: ISAAC_DEFAULT, nothing authored but the 2 ms timestep (MuJoCo's default timestep; Isaac's own
    1/60 s is coarser than the 4 ms push records);
  - isaac_tuned: the same descent as MuJoCo tuned over ISAAC_TUNE_SPACE (timestep, solver type, position and
    velocity iterations, contact and rest offsets): ultibench_cases.tune_mujoco with a refit of the physical
    parameters after each of its two rounds (mit_push, leaning_bolt), or one joint coordinate descent over
    settings and physical parameters (copper_rings, ur12e_gripper), as each MuJoCo case does.
    GAP, peg_hex_real: one round, no friction refit (MuJoCo tuned gets two with refits); a peg train
    evaluation costs minutes of a Kit server.
The searches run their candidates in parallel over the servers (same result as sequentially, see fit_log_grid).
A diverged run scores +inf and is logged in "tried".

Phases: (1) every case fits and scores train / holdout concurrently over the pool (contended: no speed is
reported from it); (2) one server alone, every Kit thread pinned to ultibench.latency_cores(), re-runs each
frozen fit on the test split: the scores and the per-trial latency; (3) the PhysX GPU batch.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import queue
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from multiprocessing.connection import Connection, Listener
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ultibench import PARTS, latency_cores, load_pack, uc_json  # noqa: E402
import ultibench_cases as uc  # noqa: E402

WORKER = Path(__file__).resolve().parent / "isaac_worker.py"
ISAAC_DEFAULT: dict[str, object] = {"timestep": 0.002, "solver": None, "pos_iters": None, "vel_iters": None,
                                    "contact_offset": None, "rest_offset": None}
ISAAC_TUNE_SPACE: dict[str, list] = {"timestep": [0.0005, 0.001, 0.002, 0.005], "solver": ["TGS", "PGS"],
                                     "pos_iters": [4, 8, 16, 32, 64], "vel_iters": [0, 1, 4],
                                     "contact_offset": [0.0005, 0.002, 0.01], "rest_offset": [0.0, 0.0002]}
FEM_DEFAULT = {"n_xy": 3, "iters": 10}
FEM_TUNE_SPACE: dict[str, list] = {"n_xy": [2, 4, 5], "iters": [4, 20, 35]}
SPEED = {c.name: c.speed_key for c in uc.CASES}
BOOT_TIMEOUT_S = 900.0
MODELS = WORKER.read_text().split("Isaac's models, case by case:")[1].split('"""')[0]  # the worker's own description


class Pool:
    """Kit servers behind a queue: call() takes a free server, sends one job and waits for its answer."""

    def __init__(self, n: int, pack: str, subset: int | None, log_dir: Path) -> None:
        address = f"/tmp/isaac_pool_{os.getpid()}.sock"
        listener = Listener(address, family="AF_UNIX")
        listener._listener._socket.settimeout(BOOT_TIMEOUT_S)  # a server that dies while booting fails the accept
        cores = sorted(os.sched_getaffinity(0))[:n]
        self.logs = [log_dir / f"isaac_server_{i}.log" for i in range(n)]
        self.procs = [subprocess.Popen([sys.executable, "-u", str(WORKER), address, pack, str(subset or 0)],
                                       stdout=log.open("w"), stderr=subprocess.STDOUT) for log in self.logs]
        self.conns: list[Connection] = [listener.accept() for _ in range(n)]
        hello = [c.recv() for c in self.conns]
        self.log_of = {id(c): self.logs[[p.pid for p in self.procs].index(h["pid"])] for c, h in zip(self.conns, hello)}
        self.kit_boot_s = [h["kit_boot_s"] for h in hello]
        self.free: queue.Queue[Connection] = queue.Queue()
        for conn, core in zip(self.conns, cores):
            conn.send({"cmd": "pin", "cores": [core]})
            conn.recv()
            self.free.put(conn)
        self.threads = ThreadPoolExecutor(n)

    def call(self, job: dict) -> object:
        conn = self.free.get()
        conn.send(job)
        try:
            out = conn.recv()
        except EOFError as e:  # the server died on this job: its log holds the traceback
            tail = self.log_of[id(conn)].read_text(errors="replace")[-4000:]
            raise RuntimeError(f"Isaac server died on {json.dumps(uc_json(job))[:600]}\n{tail}") from e
        self.free.put(conn)
        return out

    def map(self, fn, seq):  # noqa: ANN001, ANN201
        return list(self.threads.map(fn, seq))

    def keep_one(self) -> None:
        """Stop every server but one (all idle), for the exclusive latency phase."""
        conns = [self.free.get() for _ in self.conns]
        for conn in conns[1:]:
            conn.send({"cmd": "exit"})
        for p in self.procs:
            if p.pid != self.pid_of(conns[0]):
                p.wait(timeout=300)
        self.conns = conns[:1]
        self.free.put(conns[0])

    def pid_of(self, conn: Connection) -> int:
        return self.procs[self.logs.index(self.log_of[id(conn)])].pid

    def kill(self) -> None:
        for p in self.procs:
            p.kill()

    def close(self) -> None:
        for conn in self.conns:
            conn.send({"cmd": "exit"})
        for p in self.procs:
            p.wait(timeout=300)


class EvalCache:
    """Phase 1 results by job, appended to a file as pickled (key, result) records."""

    def __init__(self, path: Path | None) -> None:
        self.path, self.lock, self.done = path, threading.Lock(), {}
        if path is not None and path.exists():
            with path.open("rb") as f:
                while True:
                    try:
                        key, result = pickle.load(f)
                    except EOFError:  # end of file, or a last record cut by the preemption
                        break
                    self.done[key] = result
            path.write_bytes(b"".join(pickle.dumps(kv) for kv in self.done.items()))  # drop a cut record
        print(f"[isaac] eval cache: {len(self.done)} results read", flush=True)

    def call(self, pool: Pool, job: dict) -> object:
        key = json.dumps(uc_json(job), sort_keys=True)
        if key in self.done:
            return self.done[key]
        out = pool.call(job)
        with self.lock:
            self.done[key] = out
            if self.path is not None:
                with self.path.open("ab") as f:
                    f.write(pickle.dumps((key, out)))
        return out


class Runner:
    def __init__(self, pool: Pool, pack: dict, cache: EvalCache) -> None:
        self.pool, self.pack, self.cache = pool, pack, cache
        self.rounds = 2  # descent rounds of the tuned fits of copper_rings and ur12e_gripper (--tune-rounds)
        self.exclusive = False  # phase 2: every evaluation is simulated on the lone pinned server
        self.grip_cache: dict[tuple[str, str], tuple] = {}

    def call(self, job: dict) -> object:
        return self.pool.call(job) if self.exclusive else self.cache.call(self.pool, job)

    def eval(self, case: str, part: str, fitted: dict, ids: list[str] | None = None) -> dict:
        if case == "ur12e_gripper":
            key = (part, json.dumps(fitted["settings"], sort_keys=True))
            if key not in self.grip_cache:  # one simulation scores every part stop
                self.grip_cache[key] = self.call({"cmd": "grip_raw", "case": case, "part": part, "ids": None,
                                                       "fitted": {"settings": fitted["settings"]}})
            preds, trial_ms = self.grip_cache[key]
            eps = self.pack[case]["items"][part]
            return uc.grip_scores(eps, [np.maximum(fitted["params"]["stop"] + e["shift"], pr) for e, pr in zip(eps, preds)], trial_ms)
        return copy.deepcopy(self.call({"cmd": "eval", "case": case, "part": part, "fitted": fitted, "ids": ids}))

    def train(self, case: str, settings: dict, params: dict, ids: list[str] | None = None) -> dict:
        r = self.eval(case, "train", {"settings": settings, "params": params}, ids)
        if not math.isfinite(r["score"]):
            r["score"] = float("inf")  # diverged: rejected by every search, logged with this score
        return r

    def fit_default(self, case: str) -> dict:
        D, pm = ISAAC_DEFAULT, self.pool.map
        if case == "mit_push":
            fit = uc.fit_log_grid(lambda p: self.train(case, D, p)["score"], ["mu_table", "mu_pusher"], uc.MU_GRID, pmap=pm)
        elif case == "peg_hex_real":
            fit = uc.fit_log_grid(lambda p: self.train(case, D, p)["score"], ["mu"], uc.MU_GRID, pmap=pm)
        elif case == "copper_rings":
            fit = uc.fit_cd(lambda p: self.train(case, D, p), uc.RING_PHYS_GRID, uc.RING_START, SPEED[case], pmap=pm)
        elif case == "ur12e_gripper":
            fit = uc.fit_cd(lambda p: self.train(case, D, p), uc.GRIP_MJ_GRID, {"stop": 0.21}, SPEED[case], pmap=pm)
        elif case == "silicone_biaxial":
            return {**self.fit_e(FEM_DEFAULT), "settings": FEM_DEFAULT}
        else:
            assert case == "leaning_bolt", case
            return {"params": {}, "settings": D, "train_score": self.train(case, D, {})["score"],
                    "note": "friction is the cell's (1.2), nothing fitted"}
        for t in fit.get("tried", []):
            t["fitted"]["settings"] = D
        return {**fit, "settings": D}

    def fit_e(self, settings: dict) -> dict:
        train = self.pack["silicone_biaxial"]["items"]["train"]
        by = {sp["material"]: sp["id"] for sp in train}
        return uc.elasto_fit_e(lambda m, e: self.train("silicone_biaxial", settings, {m: e}, [by[m]])["score"], train)

    def fit_tuned(self, case: str, default: dict) -> dict:
        pm, space = self.pool.map, ISAAC_TUNE_SPACE
        joint = lambda p: self.train(case, {k: p[k] for k in space}, {k: v for k, v in p.items() if k not in space})
        if case == "mit_push":
            names = ["mu_table", "mu_pusher"]
            refit = lambda s: uc.fit_log_grid(lambda p: self.train(case, s, p)["score"], names, uc.MU_GRID, pmap=pm)
            return uc.tune_mujoco(lambda s, p: self.train(case, s, p), SPEED[case], default["params"], refit,
                                  space=space, default=ISAAC_DEFAULT, pmap=pm)
        if case == "peg_hex_real":  # reduced tune, see the docstring
            fit = uc.tune_mujoco(lambda s, p: self.train(case, s, p), SPEED[case], default["params"], None, rounds=1,
                                 space=space, default=ISAAC_DEFAULT, pmap=pm)
            return {**fit, "on_grid_edge": default["on_grid_edge"],
                    "note": "reduced tune (budget): one round over the settings, no friction refit"}
        if case == "leaning_bolt":
            return uc.tune_mujoco(lambda s, p: self.train(case, s, p), SPEED[case], {}, None, space=space,
                                  default=ISAAC_DEFAULT, pmap=pm)
        if case == "copper_rings":
            return uc.fit_cd(joint, {**space, **uc.RING_PHYS_GRID}, {**ISAAC_DEFAULT, **uc.RING_START}, SPEED[case],
                             tuple(space), self.rounds, pm)
        if case == "ur12e_gripper":
            return uc.fit_cd(joint, {**space, **uc.GRIP_MJ_GRID}, {**ISAAC_DEFAULT, "stop": 0.21}, SPEED[case],
                             tuple(space), self.rounds, pm)
        assert case == "silicone_biaxial", case
        s, params, best = dict(FEM_DEFAULT), default["params"], default["train_score"]
        tried = []
        for key, values in FEM_TUNE_SPACE.items():  # the discretisation, then E again, as MuJoCo's flex tuning
            for v in values:
                cand = {**s, key: v}
                r = self.train(case, cand, params)
                tried.append({"fitted": {"settings": cand, "params": params}, "train_score": r["score"],
                              SPEED[case]: r[SPEED[case]]})
                if r["score"] < best:
                    s, best = cand, r["score"]
        refit = self.fit_e(s)
        if refit["train_score"] < best:
            params, best = refit["params"], refit["train_score"]
        return {"settings": s, "params": params, "train_score": best, "on_grid_edge": refit["on_grid_edge"], "tried": tried}

    def case(self, name: str) -> dict:
        """Phase 1 for one case: both fits, then train and holdout scores of each frozen fit."""
        t0 = time.perf_counter()
        print(f"[isaac] {name}: default fit", flush=True)
        fd = self.fit_default(name)
        print(f"[isaac] {name}: tuned fit ({time.perf_counter() - t0:.0f} s so far)", flush=True)
        ft = self.fit_tuned(name, fd)
        res: dict = {}
        for label, fitted in (("isaac_default", fd), ("isaac_tuned", ft)):
            r: dict = {"fitted": fitted, "fit_wall_s": time.perf_counter() - t0}
            for part in ("train", "holdout"):
                if self.pack[name]["items"][part]:
                    m = self.eval(name, part, fitted)
                    m.pop("trial_ms")
                    m.pop("trial_err")
                    r[part] = m
            res[label] = r
        print(f"[isaac] {name}: fits and train / holdout done in {time.perf_counter() - t0:.0f} s", flush=True)
        return res

    def test(self, name: str, r: dict) -> None:
        """Phase 2 for one frozen fit: the test split on the lone pinned server (score and latency)."""
        self.grip_cache.clear()  # the test replay is always simulated here, never taken from phase 1
        m = self.eval(name, "test", r["fitted"])
        ms = np.asarray(m.pop("trial_ms"))
        r["test_trial_err"] = m.pop("trial_err")
        r["test"] = m
        r["latency"] = {"part": "test", "n_trials": len(ms), "median_ms": float(np.median(ms)),
                        "p90_ms": float(np.percentile(ms, 90)), SPEED[name]: m[SPEED[name]], "score": m["score"],
                        "trial_ms": ms.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("out")
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--cases", default=",".join(c.name for c in uc.CASES))
    ap.add_argument("--servers", type=int, default=8)
    ap.add_argument("--eval-cache", type=Path, default=None)
    ap.add_argument("--tune-rounds", type=int, default=2, help="1 halves the tuned fits of copper_rings and ur12e_gripper")
    args = ap.parse_args()
    names = args.cases.split(",")
    t0 = time.perf_counter()
    pack = load_pack(Path(args.pack), args.subset)
    pool = Pool(args.servers, args.pack, args.subset, Path(args.out).parent)
    print(f"[isaac] {args.servers} servers up in {time.perf_counter() - t0:.0f} s", flush=True)
    run = Runner(pool, pack, EvalCache(args.eval_cache))
    run.rounds = args.tune_rounds
    out: dict = {"kit_boot_s": float(np.median(pool.kit_boot_s)), "kit_boot_s_each": pool.kit_boot_s,
                 "servers": args.servers, "subset": args.subset, "tune_rounds": args.tune_rounds, "default_settings": ISAAC_DEFAULT,
                 "tune_space": ISAAC_TUNE_SPACE, "models": MODELS,
                 "notes": "PhysX sleeping is at its default on the bolt and the pushed box. Fit wall times are "
                          "contended (parallel servers); speeds come from the exclusive test replay only."}
    cases = ThreadPoolExecutor(len(names))
    futures = {name: cases.submit(run.case, name) for name in names}
    failed = [f for f in wait(futures.values(), return_when=FIRST_EXCEPTION).done if f.exception() is not None]
    if failed:  # stop the servers so the other cases' threads end, then report the first failure
        pool.kill()
        raise failed[0].exception()
    out["cases"] = {name: f.result() for name, f in futures.items()}
    out["phase1_wall_s"] = time.perf_counter() - t0
    pool.keep_one()
    run.exclusive = True
    pool.call({"cmd": "pin", "cores": sorted(latency_cores())})
    for name in names:
        for label, r in out["cases"][name].items():
            t1 = time.perf_counter()
            run.test(name, r)
            print(f"[isaac] {name} / {label}: test replay {time.perf_counter() - t1:.0f} s", flush=True)
    pool.call({"cmd": "pin", "cores": sorted(os.sched_getaffinity(0))})
    out["batched_gpu"] = pool.call({"cmd": "batched_gpu"})
    pool.close()
    out["wall_s"] = time.perf_counter() - t0
    Path(args.out).write_text(json.dumps(uc_json(out)))
    print(f"[isaac] wrote {args.out} in {out['wall_s']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
