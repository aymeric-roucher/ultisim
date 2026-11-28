"""Debug: time the coupled World replay on given train episodes, N in parallel, with peak memory per process."""
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "benchmarks/ablation")
import real_reality_check as R  # noqa: E402

ids = [int(x) for x in sys.argv[1].split(",")]
jobs = int(sys.argv[2])
prm = dict(delay_s=0.1, v_close=0.11, v_open=0.09, accel=2.0, squeeze_m=0.002)


def one(i: int):
    t0 = time.perf_counter()
    p = subprocess.run(["/usr/bin/time", "-v", str(R.BIN), "real_replay_world"], input=R.world_line(i, prm, 1e6) + "\n",
                       text=True, capture_output=True, timeout=600)
    rss = next((ln for ln in p.stderr.splitlines() if "Maximum resident" in ln), "")
    return i, p.returncode, round(time.perf_counter() - t0, 1), rss.strip(), p.stdout[:40]


with ThreadPoolExecutor(jobs) as ex:
    for r in ex.map(one, ids):
        print(r, flush=True)
