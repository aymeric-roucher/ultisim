"""Speed pass on one Modal A10G container: ultisim, MuJoCo CPU, mujoco-warp (GPU) and Isaac Sim (PhysX) on the
same leaning-bolt scene, plus ultisim's own throughput ablations. Run from the repo root inside the container:

    python benchmarks/a10g_throughput.py --threads 8 --out benchmarks/results_throughput_a10g.json
    options: --only mujoco_cpu,mujoco_warp,isaac   (a subset of simulators; ultisim is built only if selected)

Fairness: every CPU simulator gets the same explicit thread count (--threads: ultisim ULTISIM_THREADS, MuJoCo
rollout nthread); ultisim has no GPU physics, mujoco-warp and Isaac run on the GPU. Two regimes, reported
separately: per-trial latency (one environment, 60 s simulated) and batched throughput (N = 1, 64, 1024, 4096,
10 s simulated). Startup / initialisation is timed apart from stepping for every simulator. The load average is
logged before and after every section. Accuracy setting per simulator: each one's own leaning-bolt model
(ultisim AbdBatch, MuJoCo benchmarks/mujoco_batch_physics.py XML at 5 ms, Isaac 5 ms PhysX); the creep metric
(mean |tilt change| from step 5, deg, real bolt 0) is reported next to every timing.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
SIZES = (1, 64, 1024, 4096)
BATCH_STEPS, LATENCY_STEPS, SUBSTEPS = 200, 1200, 10
BENCH = str(ROOT / "target/release/ultisim_bench")


def loadavg() -> list[float]:
    return list(os.getloadavg())


def hardware(threads: int) -> dict:
    cpu = next((ln.split(":", 1)[1].strip() for ln in Path("/proc/cpuinfo").read_text().splitlines()
                if ln.lower().startswith("model name")), platform.processor())
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()
    quota = Path("/sys/fs/cgroup/cpu.max")
    return {"label": "Modal A10G container", "os": f"{platform.system()} {platform.release()}", "arch": platform.machine(),
            "cpu_model": cpu, "host_logical_cpus": os.cpu_count(), "cpus_in_affinity": len(os.sched_getaffinity(0)),
            "cgroup_cpu_max": quota.read_text().strip() if quota.exists() else None, "gpu": gpu,
            "threads_given_to_every_cpu_simulator": threads}


def section(out: dict, key: str, fn) -> None:
    """Run one measurement; record load before / after. A failure is recorded with its error and the run goes on
    to the next simulator, so one broken backend does not hide the others; the error text is in the results."""
    before = loadavg()
    t = time.perf_counter()
    try:
        res = fn()
    except Exception as e:  # noqa: BLE001 - recorded in the results file, never silent
        res = {"error": f"{type(e).__name__}: {e}"}
    out[key] = {"loadavg_before": before, "loadavg_after": loadavg(), "section_wall_s": time.perf_counter() - t,
                "result": res}
    print(f"[a10g] {key}: {json.dumps(out[key])[:400]}", flush=True)


def ultisim(n: int, steps: int, threads: int) -> dict:
    env = {**os.environ, "ULTISIM_THREADS": str(threads)}
    t = time.perf_counter()
    p = subprocess.run([BENCH, "leaning_batch", str(n), str(steps)], capture_output=True, text=True, env=env, check=True)
    return {**json.loads(p.stdout.strip().splitlines()[-1]), "process_wall_s": time.perf_counter() - t}


def mujoco_cpu(n: int, steps: int, threads: int) -> dict:
    import mujoco
    from mujoco import rollout
    from mujoco_batch_physics import XML, initial_qpos, tilt_deg

    t0 = time.perf_counter()
    model = mujoco.MjModel.from_xml_string(XML)
    spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
    data = mujoco.MjData(model)
    rng = np.random.default_rng(1000)
    states = np.zeros((n, mujoco.mj_stateSize(model, spec)))
    for i in range(n):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = initial_qpos(8.0 + 3.0 * rng.uniform(-1, 1))
        mujoco.mj_forward(model, data)
        mujoco.mj_getState(model, data, states[i], spec)
    datas = [mujoco.MjData(model) for _ in range(threads)]
    init_s = time.perf_counter() - t0
    qadr = 4
    with rollout.Rollout(nthread=threads) as r:
        out, _ = r.rollout(model, datas, states, nstep=5 * SUBSTEPS)
        states = out[:, -1, :].copy()
        tilt5 = tilt_deg(states[:, qadr:qadr + 4])
        t = time.perf_counter()
        done = 5
        while done < steps:
            k = min(100, steps - done)
            out, _ = r.rollout(model, datas, states, nstep=k * SUBSTEPS)
            states = out[:, -1, :].copy()
            done += k
        wall = time.perf_counter() - t
    return {"simulator": "mujoco_cpu_rollout", "mujoco_version": mujoco.__version__, "n_envs": n, "threads": threads,
            "control_steps": steps, "init_s": init_s, "wall_s_after_step_5": wall,
            "env_steps_per_s": n * (steps - 5) / wall,
            "mean_abs_tilt_change_deg": float(np.mean(np.abs(tilt_deg(states[:, qadr:qadr + 4]) - tilt5)))}


def mujoco_warp(n: int, steps: int) -> dict:
    """mujoco-warp stepped through one CUDA graph per 50 ms control step (10 physics steps). A plain Python
    loop over mjw.step pays about 6 ms of kernel launches per physics step whatever the batch size (the first
    A10G run: 16 control steps/s for one environment, 9,500 for 4096); the captured graph removes that. Model
    and solver options are the CPU run's (5 ms steps, implicitfast, elliptic cone, Newton, 100 iterations,
    which converge in 1); constraint and contact buffers are mujoco-warp's defaults, logged with their use."""
    import mujoco
    import mujoco_warp as mjw
    import warp as wp
    from mujoco_batch_physics import XML, initial_qpos, tilt_deg

    t0 = time.perf_counter()
    wp.init()
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    rng = np.random.default_rng(1000)
    qpos = np.stack([initial_qpos(8.0 + 3.0 * rng.uniform(-1, 1)) for _ in range(n)])
    m_w = mjw.put_model(m)
    d_w = mjw.put_data(m, d, nworld=n)
    d_w.qpos.assign(wp.array(qpos.astype(np.float32), dtype=d_w.qpos.dtype))
    init_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    for _ in range(SUBSTEPS):  # the first step compiles the kernels (about 60 s on a cold kernel cache)
        mjw.step(m_w, d_w)
    with wp.ScopedCapture() as capture:  # records the launches without running them
        for _ in range(SUBSTEPS):
            mjw.step(m_w, d_w)
    for _ in range(4):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    first_s = time.perf_counter() - t1
    tilt5 = tilt_deg(d_w.qpos.numpy()[:, 3:7].astype(float))
    t = time.perf_counter()
    for _ in range(steps - 5):
        wp.capture_launch(capture.graph)
    wp.synchronize()
    wall = time.perf_counter() - t
    return {"simulator": "mujoco_warp_gpu", "stepping": "one CUDA graph per control step", "n_envs": n,
            "control_steps": steps, "init_s": init_s,
            "first_5_control_steps_incl_jit_and_capture_s": first_s, "wall_s_after_step_5": wall,
            "env_steps_per_s": n * (steps - 5) / wall, "physics_step_ms": wall / ((steps - 5) * SUBSTEPS) * 1e3,
            "timestep": float(m.opt.timestep), "iterations": int(m.opt.iterations),
            "solver_niter_max_at_end": int(d_w.solver_niter.numpy().max()),
            "nefc_max_at_end": int(d_w.nefc.numpy().max()), "njmax_per_world": int(d_w.njmax),
            "contacts_at_end": int(d_w.nacon.numpy()[0]), "naconmax": int(d_w.naconmax),
            "mean_abs_tilt_change_deg": float(np.mean(np.abs(tilt_deg(d_w.qpos.numpy()[:, 3:7].astype(float)) - tilt5)))}


def isaac(n: int, steps: int, device: str) -> dict:
    t = time.perf_counter()
    p = subprocess.run([sys.executable, "-u", str(ROOT / "benchmarks/isaac_leaning_worker.py"), str(n), str(steps), device],
                       capture_output=True, text=True, timeout=1800)
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("ISAAC_JSON:")]
    if not lines:
        raise RuntimeError(f"Isaac worker rc={p.returncode}, stderr tail: {p.stderr[-1500:]}")
    return {**json.loads(lines[-1][len("ISAAC_JSON:"):]), "process_wall_s": time.perf_counter() - t}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="ultisim,mujoco_cpu,mujoco_warp,isaac")
    a = ap.parse_args()
    T = a.threads
    only = set(a.only.split(","))
    assert only <= {"ultisim", "mujoco_cpu", "mujoco_warp", "isaac"}, a.only
    out: dict = {"hardware": hardware(T), "scene": "leaning bolt, 8 +- 3 deg past tip-over, 50 ms control steps",
                 "regimes": {"latency": f"one environment, {LATENCY_STEPS} control steps (60 s simulated)",
                             "batched": f"N in {SIZES}, {BATCH_STEPS} control steps (10 s simulated)"},
                 "note": "ultisim has no GPU physics; mujoco-warp and Isaac run on the A10G. Never mix these numbers "
                         "with the laptop block."}
    out["simulators"] = sorted(only)
    s: dict = {}
    if "ultisim" in only:
        t = time.perf_counter()
        subprocess.run(["cargo", "build", "--release", "--bin", "ultisim_bench"], cwd=ROOT, check=True)
        out["ultisim_build_s"] = time.perf_counter() - t
        section(s, "latency_ultisim_1thread", lambda: ultisim(1, LATENCY_STEPS, 1))
    if "mujoco_cpu" in only:
        section(s, "latency_mujoco_cpu_1thread", lambda: mujoco_cpu(1, LATENCY_STEPS, 1))
    if "mujoco_warp" in only:
        section(s, "latency_mujoco_warp", lambda: mujoco_warp(1, LATENCY_STEPS))
    if "isaac" in only:
        section(s, "latency_isaac_cpu", lambda: isaac(1, LATENCY_STEPS, "cpu"))
        section(s, "latency_isaac_gpu", lambda: isaac(1, LATENCY_STEPS, "cuda:0"))
    for n in SIZES:
        if "ultisim" in only:
            section(s, f"batched_{n}_ultisim", lambda n=n: ultisim(n, BATCH_STEPS, T))
        if "mujoco_cpu" in only:
            section(s, f"batched_{n}_mujoco_cpu", lambda n=n: mujoco_cpu(n, BATCH_STEPS, T))
        if "mujoco_warp" in only:
            section(s, f"batched_{n}_mujoco_warp", lambda n=n: mujoco_warp(n, BATCH_STEPS))
        if "isaac" in only:
            section(s, f"batched_{n}_isaac_gpu", lambda n=n: isaac(n, BATCH_STEPS, "cuda:0"))
    env = {**os.environ, "ULTISIM_THREADS": str(T)}
    for mode in ("pool_ablation", "world_batch", "throughput_batch") if "ultisim" in only else ():
        section(s, f"ultisim_ablation_{mode}", lambda mode=mode: json.loads(subprocess.run(
            [BENCH, mode], capture_output=True, text=True, env=env, check=True).stdout.strip().splitlines()[-1]))
    out["sections"] = s
    a.out.write_text(json.dumps(out, indent=1))
    print(f"[a10g] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
