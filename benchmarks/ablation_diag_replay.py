"""Debug: run the coupled World replay on every train episode in parallel and print exit status and errors."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "benchmarks")
import real_reality_check as R  # noqa: E402

split = R.make_split()
print({k: len(v) for k, v in split.items()})
prm = dict(delay_s=0.1, v_close=0.11, v_open=0.09, accel=2.0, squeeze_m=0.002)
opts = sys.argv[1:]


def one(i: int):
    p = subprocess.run([str(R.BIN), "real_replay_world", *opts], input=R.world_line(i, prm, 1e6) + "\n", text=True, capture_output=True)
    return i, p.returncode, p.stderr[-500:], p.stdout[:60]


with ThreadPoolExecutor(16) as ex:
    for r in ex.map(one, split["train"]):
        print(r, flush=True)
