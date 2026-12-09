"""Start the API, put it under load with Locust, and record the result.

Records latency percentiles, throughput and error rate from Locust,
plus the server process's CPU and memory (RSS) sampled with psutil.

Profiles:
  baseline   fixed load, used for before/after comparisons and CI
  stress     users step up until latency or errors break down
  endurance  steady load for a long time, watching memory growth

Usage: python perf/run_load.py baseline --users 8 --duration 60 --json OUT
"""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import psutil

HOST = "127.0.0.1"
PORT = int(os.environ.get("SAT_GUARD_PERF_PORT", "8077"))
BASE = f"http://{HOST}:{PORT}"
HERE = Path(__file__).resolve().parent


def start_server(model: str, workers: int = 1) -> subprocess.Popen:
    env = dict(os.environ, SAT_GUARD_MODEL_PATH=model)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "sat_guard.api.main:app",
         "--host", HOST, "--port", str(PORT), "--log-level", "warning",
         "--workers", str(workers)],
        env=env,
    )
    for _ in range(100):
        try:
            urllib.request.urlopen(BASE + "/health", timeout=1)
            return proc
        except OSError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not start")


class Sampler(threading.Thread):
    """Samples server CPU % and RSS (summed over worker processes) once a second."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid)
        self.samples = []
        self.stop = threading.Event()
        self.procs = {pid: self.proc}

    def run(self):
        self.proc.cpu_percent(None)
        start = time.time()
        while not self.stop.wait(1.0):
            try:
                # Keep one Process object per pid: cpu_percent() measures
                # since the previous call on the same object.
                for child in self.proc.children(recursive=True):
                    if child.pid not in self.procs:
                        child.cpu_percent(None)
                        self.procs[child.pid] = child
                procs = [p for p in self.procs.values() if p.is_running()]
                self.samples.append({
                    "t": round(time.time() - start, 1),
                    "cpu_pct": round(sum(p.cpu_percent(None) for p in procs), 1),
                    "rss_mb": round(sum(p.memory_info().rss for p in procs) / 2**20, 1),
                    "threads": sum(p.num_threads() for p in procs),
                })
            except psutil.NoSuchProcess:
                continue


def run_locust(users: int, duration: int, prefix: str) -> dict:
    subprocess.run(
        [sys.executable, "-m", "locust", "-f", str(HERE / "locustfile.py"),
         "--headless", "-u", str(users), "-r", str(users),
         "-t", f"{duration}s", "--host", BASE, "--csv", prefix,
         "--only-summary", "--loglevel", "WARNING"],
        check=False, stdout=subprocess.DEVNULL,
    )
    with open(prefix + "_stats.csv") as f:
        rows = {r["Name"]: r for r in csv.DictReader(f)}
    r = rows["POST /api/v1/predict"]
    total = rows["Aggregated"]
    reqs = int(r["Request Count"])
    return {
        "users": users,
        "duration_s": duration,
        "predict_requests": reqs,
        "predict_rps": round(float(r["Requests/s"]), 1),
        "p50_ms": float(r["50%"]),
        "p95_ms": float(r["95%"]),
        "p99_ms": float(r["99%"]),
        "max_ms": round(float(r["Max Response Time"]), 1),
        "error_rate": round(int(total["Failure Count"]) / max(1, int(total["Request Count"])), 4),
    }


def resource_summary(samples: list) -> dict:
    if not samples:
        return {}
    cpu = [s["cpu_pct"] for s in samples]
    rss = [s["rss_mb"] for s in samples]
    return {
        "server_cpu_pct_mean": round(sum(cpu) / len(cpu), 1),
        "server_rss_mb_start": rss[0],
        "server_rss_mb_end": rss[-1],
        "server_rss_mb_max": max(rss),
        "server_threads_max": max(s["threads"] for s in samples),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", choices=["baseline", "stress", "endurance"])
    ap.add_argument("--model", default="artifacts/cadc0872_random_forest.joblib")
    ap.add_argument("--users", type=int, default=8)
    ap.add_argument("--duration", type=int, default=60)
    ap.add_argument("--workers", type=int, default=1, help="uvicorn worker processes")
    ap.add_argument("--steps", default="1,2,4,8,16,32", help="stress: user counts")
    ap.add_argument("--json")
    args = ap.parse_args()

    server = start_server(args.model, args.workers)
    sampler = Sampler(server.pid)
    sampler.start()
    tmp = tempfile.mkdtemp()
    try:
        if args.profile == "stress":
            steps = []
            for u in [int(x) for x in args.steps.split(",")]:
                step = run_locust(u, args.duration, f"{tmp}/s{u}")
                print(json.dumps(step))
                steps.append(step)
            result = {"profile": "stress", "steps": steps}
        else:
            result = {"profile": args.profile, **run_locust(args.users, args.duration, f"{tmp}/run")}
    finally:
        sampler.stop.set()
        server.send_signal(signal.SIGINT)
        server.wait(timeout=10)

    result.update(resource_summary(sampler.samples))
    result["cpu_count"] = os.cpu_count()
    result["workers"] = args.workers
    if args.profile == "endurance":
        result["rss_timeline"] = [(s["t"], s["rss_mb"]) for s in sampler.samples][:: max(1, len(sampler.samples) // 30)]
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
