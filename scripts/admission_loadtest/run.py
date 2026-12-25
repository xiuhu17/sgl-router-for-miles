#!/usr/bin/env python3
"""Run one level of the per-worker admission load test on one machine, without a GPU.

Starts ``--workers`` copies of ``fake_worker.py``, a router in front of them
(``python -m sglang_router.launch_router``, from the environment this runs in), and ``client.py``
with ``--concurrency`` sessions, and writes what the three of them measured to ``--out``:

* ``summary.json``: the numbers of the level, see ``summarize``
* ``samples.csv``: every half second the router's resident memory, the machine's available
  memory, and the router's own count of requests in flight and waiting
* ``client.json``, ``workers.json``, ``metrics_before.txt``, ``metrics_after.txt``, ``router.log``

With ``--hold-secs S`` the workers answer nothing until every session's first request is inside
the router, and for S seconds more: the router's memory then, less its memory before the load,
is what that many waiting requests cost.

``--max-inflight 0`` starts the router without per-worker admission, to compare.

The router is started with ``--listen-backlog 65535``, which the kernel caps at
``net.core.somaxconn`` (in ``summary.json``). The sessions connect a few thousand at a time, and
the backlog of 128 the router listens with otherwise drops part of them: every number of a level
above a few hundred sessions depends on this option. ``--listen-backlog 0`` starts the router
without it, to compare.

The run ends early, and says so in ``summary.json``, when the machine's available memory falls
below ``--mem-floor-gib``.

Example, in an environment where ``sglang_router`` is installed:

    python run.py --out /tmp/level --concurrency 32768 --workers 4 --max-inflight 256 \
        --priority body --turns 3 --service-ms 100 --client-procs 8 --hold-secs 5
"""

import argparse
import csv
import json
import os
import re
import resource
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)$")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http(url: str, method: str = "GET", timeout: float = 30) -> bytes:
    request = urllib.request.Request(url, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def wait_for(what: str, check, timeout: float = 120):
    deadline = time.time() + timeout
    while True:
        try:
            if check():
                return
        except OSError:
            pass
        if time.time() > deadline:
            raise SystemExit(f"timed out waiting for {what}")
        time.sleep(0.2)


def parse_metrics(page: str) -> list:
    """(name, labels, value) of every sample of a Prometheus text page."""
    samples = []
    for line in page.splitlines():
        match = None if line.startswith("#") else SAMPLE.match(line.strip())
        if match:
            samples.append((match.group(1), dict(LABEL.findall(match.group(2) or "")), float(match.group(3))))
    return samples


def total(samples: list, name: str, **labels) -> float:
    return sum(v for n, l, v in samples if n == name and all(l.get(k) == w for k, w in labels.items()))


def histogram(after: list, before: list, name: str, **labels) -> dict:
    """What a histogram gained between two pages, summed over the label sets that match.

    A quantile is the upper edge of the bucket it falls in.
    """

    def gained(metric: str) -> float:
        return total(after, metric, **labels) - total(before, metric, **labels)

    def edges(samples: list) -> dict:
        found = {}
        for n, l, v in samples:
            if n == f"{name}_bucket" and all(l.get(k) == w for k, w in labels.items()):
                found[float(l["le"])] = found.get(float(l["le"]), 0.0) + v
        return found

    count, seconds = gained(f"{name}_count"), gained(f"{name}_sum")
    start = edges(before)
    buckets = {edge: value - start.get(edge, 0.0) for edge, value in edges(after).items()}
    out = {"count": int(count), "mean": round(seconds / count, 4) if count else None}
    for q in (0.5, 0.9, 0.99):
        out[f"p{int(q * 100)}_le"] = next((edge for edge in sorted(buckets) if buckets[edge] >= q * count), None)
    return out


def listen_overflows() -> int:
    """Connections every listener of this machine has dropped for a full backlog, so far."""
    names, values = (line.split() for line in Path("/proc/net/netstat").read_text().splitlines()[:2])
    return int(values[names.index("ListenOverflows")])


def rss_mib(pid: int) -> float:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


def mem_available_gib() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576
    return 0.0


class Run:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.children = []
        self.samples = []
        self.stop = threading.Event()
        self.stopped_for_memory = False
        self.client = None

    def spawn(self, command: list, log: str) -> subprocess.Popen:
        with open(self.out / log, "w") as file:
            child = subprocess.Popen(command, stdout=file, stderr=subprocess.STDOUT, start_new_session=True)
        self.children.append(child)
        return child

    def start(self):
        args = self.args
        self.worker_urls = []
        for index in range(args.workers):
            port = free_port()
            self.spawn(
                [sys.executable, str(HERE / "fake_worker.py"), "--port", str(port), "--seed", str(index)]
                + ["--service-ms", str(args.service_ms), "--service-dist", args.service_dist],
                f"worker{index}.log",
            )
            self.worker_urls.append(f"http://127.0.0.1:{port}")
        for url in self.worker_urls:
            wait_for(f"the worker at {url}", lambda url=url: http(f"{url}/health") is not None)

        self.port, self.metrics_port = free_port(), free_port()
        command = [sys.executable, "-m", "sglang_router.launch_router", "--host", "0.0.0.0"]
        command += ["--port", str(self.port), "--prometheus-port", str(self.metrics_port)]
        command += ["--prometheus-host", "127.0.0.1", "--policy", "manual", "--assignment-mode", "min_load"]
        command += ["--allow-requests-without-routing-key", "--retry-max-retries", "3"]
        command += ["--retry-initial-backoff-ms", "500", "--retry-backoff-multiplier", "2"]
        command += ["--retry-max-backoff-ms", "8000", "--request-timeout-secs", "14400", "--log-level", "warn"]
        if args.max_inflight:
            command += ["--max-inflight-requests-per-worker", str(args.max_inflight)]
            command += ["--admission-queue-size", str(args.queue_size), "--admission-priority", args.priority]
            command += ["--admission-queue-timeout-secs", str(args.queue_timeout_secs)]
        if args.listen_backlog:
            command += ["--listen-backlog", str(args.listen_backlog)]
        command += args.router_args + ["--worker-urls"] + self.worker_urls
        self.router_command = command
        self.router = self.spawn(command, "router.log")

        def answers():
            if self.router.poll() is not None:
                raise SystemExit(f"the router ended during startup, see {self.out / 'router.log'}")
            probe = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/generate",
                data=b'{"text": "x"}',
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(probe, timeout=30) as response:
                return response.status == 200

        wait_for("the router to answer /generate", answers, timeout=300)
        for url in self.worker_urls:
            http(f"{url}/control?reset=1", "POST")
        self.reset_at = time.time()

    def metrics(self) -> str:
        return http(f"http://127.0.0.1:{self.metrics_port}/metrics").decode()

    def in_router(self) -> tuple:
        """(in flight, waiting) by the router's own count; without admission, what the workers hold."""
        if not self.args.max_inflight:
            held = sum(json.loads(http(f"{url}/stats"))["in_flight"] for url in self.worker_urls)
            return held, 0
        samples = parse_metrics(self.metrics())
        return int(total(samples, "smg_worker_admission_inflight")), int(total(samples, "smg_worker_admission_queued"))

    def sample(self):
        start = time.time()
        with open(self.out / "samples.csv", "w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["seconds", "router_rss_mib", "mem_available_gib", "in_flight", "waiting"])
            while not self.stop.wait(0.5):
                try:
                    in_flight, waiting = self.in_router()
                    row = (round(time.time() - start, 2), round(rss_mib(self.router.pid), 1))
                    row += (round(mem_available_gib(), 2), in_flight, waiting)
                except (OSError, ValueError):
                    continue
                writer.writerow(row)
                file.flush()
                self.samples.append(row)
                if row[2] < self.args.mem_floor_gib and not self.stopped_for_memory:
                    self.stopped_for_memory = True
                    if self.client and self.client.poll() is None:
                        os.killpg(self.client.pid, signal.SIGKILL)

    def load(self) -> dict:
        args = self.args
        times = {"idle_router_rss_mib": round(rss_mib(self.router.pid), 1)}
        self.overflows_before = listen_overflows()
        (self.out / "metrics_before.txt").write_text(self.metrics())
        if args.hold_secs:
            for url in self.worker_urls:
                http(f"{url}/control?hold=1", "POST")
        sampler = threading.Thread(target=self.sample, daemon=True)
        sampler.start()

        hosts = [f"127.0.0.{index + 1}" for index in range(args.client_procs)]
        command = [sys.executable, str(HERE / "client.py"), "--port", str(self.port), "--hosts", *hosts]
        command += ["--concurrency", str(args.concurrency), "--procs", str(args.client_procs)]
        command += ["--turns", str(args.turns), "--body-tokens", str(args.body_tokens)]
        command += ["--think-ms", str(args.think_ms)]
        command += ["--out", str(self.out / "client.json")]
        if args.priority == "body":
            command += ["--priority-by-turn"]
        start = time.time()
        self.client = self.spawn(command, "client.log")

        if args.hold_secs:
            # Every session's first request is inside the router, or their number stopped growing.
            last, since = -1, time.time()
            while self.client.poll() is None and not self.stopped_for_memory:
                inside = sum(self.in_router())
                if inside != last:
                    last, since = inside, time.time()
                if inside >= args.concurrency or time.time() - since > args.settle_secs:
                    break
                time.sleep(0.25)
            times["seconds_until_all_in_router"] = round(since - start, 2)
            times["in_router_at_hold"] = last
            hold_start = len(self.samples)
            time.sleep(args.hold_secs)
            held = self.samples[hold_start:]
            if held:
                times["hold_router_rss_mib"] = round(statistics.median(row[1] for row in held), 1)
                times["hold_in_flight"], times["hold_waiting"] = held[-1][3], held[-1][4]
            for url in self.worker_urls:
                http(f"{url}/control?hold=0", "POST")
            times["release_at_seconds"] = round(time.time() - start, 2)
            times["release_on_worker_clock"] = round(time.time() - self.reset_at, 2)

        try:
            self.client.wait(timeout=args.timeout_secs)
        except subprocess.TimeoutExpired:
            os.killpg(self.client.pid, signal.SIGKILL)
            times["client_timed_out"] = True
        times["client_seconds"] = round(time.time() - start, 2)
        time.sleep(1.5)
        self.stop.set()
        sampler.join()
        return times

    def summarize(self, times: dict) -> dict:
        args = self.args
        page = self.metrics()
        (self.out / "metrics_after.txt").write_text(page)
        after = parse_metrics(page)
        before = parse_metrics((self.out / "metrics_before.txt").read_text())
        workers = [json.loads(http(f"{url}/stats")) for url in self.worker_urls]
        (self.out / "workers.json").write_text(json.dumps(workers))
        client_file = self.out / "client.json"
        client = json.loads(client_file.read_text()) if client_file.exists() else {}

        # Open sessions on a worker while it was serving at its limit, that is after the hold.
        release = times.get("release_on_worker_clock", 0.0)
        open_sessions = []
        for worker in workers:
            series = sorted(
                row[2] for row in worker["samples"] if row[0] >= release and row[1] >= worker["max_in_flight"]
            )
            open_sessions.append(
                {
                    "max": worker["max_open_sessions"],
                    "median_at_limit": statistics.median(series) if series else None,
                    "p90_at_limit": series[int(0.9 * len(series))] if series else None,
                    "samples_at_limit": len(series),
                }
            )
        summary = {
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "args": vars(args),
            "router_command": self.router_command,
            "stopped_for_memory": self.stopped_for_memory,
            "limits": {
                "nofile": resource.getrlimit(resource.RLIMIT_NOFILE),
                "ip_local_port_range": Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split(),
                "somaxconn": int(Path("/proc/sys/net/core/somaxconn").read_text()),
                "cpus": os.cpu_count(),
            },
            # Of every listener of the machine, not of the router alone.
            "listen_overflows_of_the_machine": listen_overflows() - self.overflows_before,
            "times": times,
            "client": client,
            "workers": {
                "max_in_flight": [worker["max_in_flight"] for worker in workers],
                "arrived": [worker["arrived"] for worker in workers],
                "answered": sum(worker["answered"] for worker in workers),
                "arrived_by_class": [worker["arrived_by_class"] for worker in workers],
                "open_sessions": open_sessions,
            },
            "router": {
                "max_rss_mib": max((row[1] for row in self.samples), default=None),
                "end_rss_mib": round(rss_mib(self.router.pid), 1),
                "max_waiting": max((row[4] for row in self.samples), default=None),
                "max_in_flight": max((row[3] for row in self.samples), default=None),
                "min_mem_available_gib": min((row[2] for row in self.samples), default=None),
            },
        }
        if args.max_inflight:
            name = "smg_worker_admission_wait_seconds"
            probes = int(total(before, f"{name}_count"))
            summary["router"] |= {
                "admitted": int(total(after, f"{name}_count")) - probes,
                "wait_continuation": histogram(after, before, name, **{"class": "continuation"}),
                "wait_first": histogram(after, before, name, **{"class": "first"}),
                "rejected_queue_full": int(total(after, "smg_worker_admission_rejected_total", reason="queue_full")),
                "rejected_timeout": int(total(after, "smg_worker_admission_rejected_total", reason="timeout")),
                "in_flight_at_end": int(total(after, "smg_worker_admission_inflight")),
                "waiting_at_end": int(total(after, "smg_worker_admission_queued")),
            }
        summary["router"]["request_duration"] = histogram(after, before, "smg_router_request_duration_seconds")
        if "hold_router_rss_mib" in times and times.get("in_router_at_hold"):
            grown = times["hold_router_rss_mib"] - times["idle_router_rss_mib"]
            summary["router"]["kib_per_request_in_router"] = round(grown * 1024 / times["in_router_at_hold"], 2)
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1))
        return summary

    def end(self):
        self.stop.set()
        for child in self.children:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for child in self.children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-inflight", type=int, default=256, help="a worker; 0 for no per-worker admission")
    parser.add_argument("--queue-size", type=int, default=131072)
    parser.add_argument("--queue-timeout-secs", type=int, default=3600)
    parser.add_argument("--priority", choices=("none", "body"), default="body")
    parser.add_argument("--listen-backlog", type=int, default=65535, help="of the router; 0 for the router's own")
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--body-tokens", type=int, default=0)
    parser.add_argument("--think-ms", type=float, default=0.0, help="a session's pause between two turns")
    parser.add_argument("--service-ms", type=float, default=100.0)
    parser.add_argument("--service-dist", choices=("fixed", "uniform", "exp"), default="uniform")
    parser.add_argument("--client-procs", type=int, default=8)
    parser.add_argument("--hold-secs", type=float, default=0.0)
    parser.add_argument("--settle-secs", type=float, default=20.0)
    parser.add_argument("--timeout-secs", type=float, default=3600.0)
    parser.add_argument("--mem-floor-gib", type=float, default=16.0)
    parser.add_argument("--router-args", nargs=argparse.REMAINDER, default=[], help="more router arguments")
    args = parser.parse_args()

    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    if mem_available_gib() < args.mem_floor_gib:
        raise SystemExit(f"available memory is already below {args.mem_floor_gib} GiB")

    run = Run(args)
    try:
        run.start()
        summary = run.summarize(run.load())
    finally:
        run.end()
    short = {key: summary[key] for key in ("stopped_for_memory", "times", "workers", "router")}
    short["client"] = {key: value for key, value in summary["client"].items() if key != "client_max_rss_mib"}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    main()
