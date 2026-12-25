#!/usr/bin/env python3
"""A closed-loop load of multi-turn sessions against a router, for many concurrent sessions.

``--concurrency`` sessions run at once, split over ``--procs`` processes. A session is one
connection that sends ``--turns`` ``/generate`` requests, each as soon as the one before is
answered, or ``--think-ms`` later. Every request carries the session as ``X-SMG-Routing-Key``,
``<session>/<turn>/<turns>`` as ``X-Request-Id`` (``fake_worker.py`` reads it), and with
``--priority-by-turn`` a ``priority`` of 0 on a session's first turn and 1 on its later turns.

One address takes no more connections from one client address than there are local ports (28,232
by default on Linux), so process ``i`` connects to the ``i``-th of ``--hosts``. On Linux every
address in 127.0.0.0/8 reaches a server that listens on 0.0.0.0.

``--body-tokens K`` sends ``input_ids`` of K tokens, the size of a real rollout request; 0 sends a
few bytes of ``text``.
"""

import argparse
import array
import asyncio
import collections
import json
import multiprocessing
import random
import resource
import time


def percentile(ordered, q: float):
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else None


def spread(values) -> dict:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0}
    return {
        "count": len(ordered),
        "mean": round(sum(ordered) / len(ordered), 4),
        "p50": round(percentile(ordered, 0.50), 4),
        "p90": round(percentile(ordered, 0.90), 4),
        "p99": round(percentile(ordered, 0.99), 4),
        "max": round(ordered[-1], 4),
    }


async def read_response(reader: asyncio.StreamReader) -> int:
    head = await reader.readuntil(b"\r\n\r\n")
    lines = head.decode("latin-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    headers = {}
    for line in lines[1:]:
        name, _, value = line.partition(":")
        if name:
            headers[name.strip().lower()] = value.strip()
    if "chunked" in headers.get("transfer-encoding", ""):
        while True:
            size = int((await reader.readline()).split(b";")[0].strip() or b"0", 16)
            await reader.readexactly(size + 2)
            if size == 0:
                break
    else:
        await reader.readexactly(int(headers.get("content-length", 0)))
    return status


class Process:
    def __init__(self, args, index: int, sessions: int, host: str):
        self.args = args
        self.index = index
        self.sessions = sessions
        self.host = host
        self.connecting = asyncio.Semaphore(args.connect_concurrency)
        self.connect_seconds = array.array("f")
        self.connected_at = array.array("d")
        self.latency = {"first": array.array("f"), "later": array.array("f")}
        self.statuses = collections.Counter()
        self.errors = collections.Counter()
        self.finished_sessions = 0
        ids = random.Random(args.seed).choices(range(1000, 150000), k=args.body_tokens)
        # The same bytes for every session: only the few bytes before them are a session's own.
        self.shared = (
            (b'"input_ids":' + json.dumps(ids, separators=(",", ":")).encode() + b',"return_logprob":true,')
            if args.body_tokens
            else b'"text":"x",'
        ) + b'"sampling_params":{"max_new_tokens":1}}'

    async def session(self, number: int):
        args = self.args
        name = f"{args.tag}-p{self.index:02d}-s{number:06d}"
        try:
            async with self.connecting:
                start = time.monotonic()
                reader, writer = await asyncio.open_connection(self.host, args.port, limit=1 << 20)
                self.connect_seconds.append(time.monotonic() - start)
                self.connected_at.append(time.time())
        except OSError as error:
            self.errors[f"connect: {type(error).__name__}: {error.strerror or error}"] += 1
            return
        try:
            for turn in range(args.turns):
                if turn and args.think_ms:
                    await asyncio.sleep(args.think_ms / 1000.0)
                own = b'{"extra_key":"%s",' % name.encode()
                if args.priority_by_turn:
                    own += b'"priority":%d,' % (1 if turn else 0)
                head = (
                    f"POST /generate HTTP/1.1\r\nHost: {self.host}:{args.port}\r\n"
                    f"Content-Type: application/json\r\nContent-Length: {len(own) + len(self.shared)}\r\n"
                    f"X-SMG-Routing-Key: {name}\r\nX-Request-Id: {name}/{turn}/{args.turns}\r\n\r\n"
                ).encode()
                start = time.monotonic()
                writer.write(head + own)
                writer.write(self.shared)
                await writer.drain()
                status = await read_response(reader)
                self.latency["later" if turn else "first"].append(time.monotonic() - start)
                self.statuses[status] += 1
                if status != 200:
                    return
            self.finished_sessions += 1
        except (OSError, asyncio.IncompleteReadError, ValueError) as error:
            self.errors[f"request: {type(error).__name__}: {error}"[:200]] += 1
        finally:
            writer.close()

    async def run(self) -> dict:
        start = time.time()
        await asyncio.gather(*(self.session(number) for number in range(self.sessions)))
        return {
            "process": self.index,
            "host": self.host,
            "sessions": self.sessions,
            "finished_sessions": self.finished_sessions,
            "start": start,
            "end": time.time(),
            "last_connect": max(self.connected_at, default=None),
            "connect_seconds": list(self.connect_seconds),
            "latency": {name: list(values) for name, values in self.latency.items()},
            "statuses": dict(self.statuses),
            "errors": dict(self.errors),
            "max_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        }


def run_process(args, index: int, sessions: int, host: str, out):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))

    async def main():
        return await Process(args, index, sessions, host).run()

    out.put(asyncio.run(main()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hosts", nargs="+", default=["127.0.0.1"], help="addresses of the router, one a process")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True)
    parser.add_argument("--procs", type=int, default=4)
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--body-tokens", type=int, default=0)
    parser.add_argument("--priority-by-turn", action="store_true")
    parser.add_argument("--think-ms", type=float, default=0.0, help="a session's pause between two turns")
    parser.add_argument("--connect-concurrency", type=int, default=512, help="connects in progress, a process")
    parser.add_argument("--tag", default="load")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True, help="the file the summary is written to")
    args = parser.parse_args()

    out = multiprocessing.Queue()
    share, extra = divmod(args.concurrency, args.procs)
    processes = []
    start = time.time()
    for index in range(args.procs):
        host = args.hosts[index % len(args.hosts)]
        sessions = share + (1 if index < extra else 0)
        process = multiprocessing.Process(target=run_process, args=(args, index, sessions, host, out))
        process.start()
        processes.append(process)
    results = [out.get() for _ in processes]
    for process in processes:
        process.join()
    end = time.time()

    statuses, errors = collections.Counter(), collections.Counter()
    for result in results:
        statuses.update(result["statuses"])
        errors.update(result["errors"])
    last_connect = max((result["last_connect"] for result in results if result["last_connect"]), default=None)
    summary = {
        "concurrency": args.concurrency,
        "procs": args.procs,
        "turns": args.turns,
        "body_tokens": args.body_tokens,
        "priority_by_turn": args.priority_by_turn,
        "seconds": round(end - start, 3),
        "seconds_until_all_connected": round(last_connect - start, 3) if last_connect else None,
        "connected": sum(len(result["connect_seconds"]) for result in results),
        "finished_sessions": sum(result["finished_sessions"] for result in results),
        "statuses": dict(statuses),
        "errors": dict(errors),
        "connect_seconds": spread([v for result in results for v in result["connect_seconds"]]),
        "latency_first_turn": spread([v for result in results for v in result["latency"]["first"]]),
        "latency_later_turns": spread([v for result in results for v in result["latency"]["later"]]),
        "client_max_rss_mib": [result["max_rss_mib"] for result in sorted(results, key=lambda r: r["process"])],
    }
    with open(args.out, "w") as file:
        json.dump(summary, file, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "client_max_rss_mib"}))


if __name__ == "__main__":
    main()
