"""The one hardware block of every results file: where the numbers come from."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path


def hardware(machine: str = "", **extra: object) -> dict:
    """Machine label, OS, CPU, cores, GPU, CPU quota and the load average now; `extra` holds the caller's own
    fields (processes used, library versions). Callers add "load_avg_end" when their run ends."""
    cpu, cpuinfo = platform.processor(), {}
    if Path("/proc/cpuinfo").exists():
        first = Path("/proc/cpuinfo").read_text().split("\n\n")[0]
        cpuinfo = {k.strip(): v.strip() for k, _, v in (ln.partition(":") for ln in first.splitlines())
                   if k.strip() in ("vendor_id", "cpu family", "model", "model name", "stepping", "cpu MHz")}
        cpu = cpuinfo["model name"]
    elif platform.system() == "Darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    gpu = None
    if shutil.which("nvidia-smi"):
        gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                       "--format=csv,noheader"], text=True).strip()
    where = "Modal container" if "MODAL_TASK_ID" in os.environ else "laptop" if platform.system() == "Darwin" else "Linux host"
    quota = Path("/sys/fs/cgroup/cpu.max")
    return {"machine": machine or f"{where}, {cpu}", "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(), "cpu": cpu, "cpuinfo": cpuinfo, "logical_cpus": os.cpu_count(),
            "usable_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
            "cpu_quota": quota.read_text().strip() if quota.exists() else None, "gpu": gpu,
            "compute": "A10G" if gpu and "A10" in gpu else (gpu or "CPU-only"), "python": platform.python_version(),
            "load_avg_start": list(os.getloadavg()), **extra}
