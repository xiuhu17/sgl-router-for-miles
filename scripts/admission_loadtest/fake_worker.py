#!/usr/bin/env python3
"""A stand-in for an SGLang engine that records what the router lets through to it.

It answers the endpoints the router calls to register a worker, and ``POST /generate`` after a
service time, with a small fixed body. It reads a request's body and throws it away: what it
needs to know of a request is in the ``X-Request-Id`` header, ``<session>/<turn>/<turns>``, which
the router forwards.

It counts the requests it holds at once, and the sessions that are open on it: the ones whose
first turn arrived and whose last turn it has not answered yet. A real engine holds the prefix of
such a session, so this is the number of prefixes per-worker admission makes an engine keep.

``GET /stats`` returns the counts and ``POST /control?reset=1`` zeroes them.
``POST /control?hold=1`` makes every request wait until ``POST /control?hold=0``.
"""

import argparse
import asyncio
import json
import random
import time
from urllib.parse import parse_qs, urlsplit

ANSWER = json.dumps(
    {
        "text": "",
        "output_ids": [1],
        "meta_info": {
            "id": "fake",
            "finish_reason": {"type": "length", "length": 1},
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "cached_tokens": 0,
        },
    }
).encode()


class Worker:
    def __init__(self, args):
        self.args = args
        self.random = random.Random(args.seed)
        self.released = asyncio.Event()
        self.released.set()
        self.reset()

    def reset(self):
        self.started = time.monotonic()
        self.in_flight = 0
        self.max_in_flight = 0
        self.arrived = 0
        self.answered = 0
        self.arrived_by_class = {"first": 0, "later": 0}
        self.body_bytes = 0
        # session -> the turns of it that are in flight; a session leaves when its last turn is answered
        self.open = {}
        self.max_open = 0
        # (seconds since start, in flight, open sessions), one a sample period
        self.samples = []

    def service_seconds(self) -> float:
        mean = self.args.service_ms / 1000.0
        if self.args.service_dist == "exp":
            return self.random.expovariate(1.0 / mean) if mean > 0 else 0.0
        if self.args.service_dist == "uniform":
            return self.random.uniform(0.5 * mean, 1.5 * mean)
        return mean

    async def sample(self):
        while True:
            await asyncio.sleep(self.args.sample_ms / 1000.0)
            if self.in_flight or self.open:
                now = round(time.monotonic() - self.started, 3)
                self.samples.append((now, self.in_flight, len(self.open)))

    def stats(self) -> dict:
        return {
            "in_flight": self.in_flight,
            "max_in_flight": self.max_in_flight,
            "arrived": self.arrived,
            "answered": self.answered,
            "arrived_by_class": self.arrived_by_class,
            "body_bytes": self.body_bytes,
            "open_sessions": len(self.open),
            "max_open_sessions": self.max_open,
            "samples": self.samples,
        }

    async def generate(self, headers: dict) -> bytes:
        session, _, rest = headers.get("x-request-id", "").partition("/")
        turn, _, turns = rest.partition("/")
        turn, turns = int(turn or 0), int(turns or 1)
        self.arrived += 1
        self.arrived_by_class["later" if turn else "first"] += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        if session:
            self.open[session] = self.open.get(session, 0) + 1
            self.max_open = max(self.max_open, len(self.open))
        try:
            await self.released.wait()
            await asyncio.sleep(self.service_seconds())
        finally:
            self.in_flight -= 1
            if session:
                self.open[session] -= 1
                if turn + 1 >= turns and not self.open[session]:
                    del self.open[session]
        self.answered += 1
        return ANSWER

    async def handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            while True:
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                except (asyncio.IncompleteReadError, ConnectionError):
                    return
                lines = head.decode("latin-1").split("\r\n")
                method, target, _ = lines[0].split(" ", 2)
                headers = {}
                for line in lines[1:]:
                    name, _, value = line.partition(":")
                    if name:
                        headers[name.strip().lower()] = value.strip()
                length = int(headers.get("content-length", 0))
                if length:
                    await reader.readexactly(length)
                    self.body_bytes += length
                url = urlsplit(target)
                status, body = 200, b"{}"
                if "chunked" in headers.get("transfer-encoding", ""):
                    status, body = 400, b'{"error": "chunked request bodies are not read"}'
                elif method == "POST" and url.path == "/generate":
                    body = await self.generate(headers)
                elif url.path == "/stats":
                    body = json.dumps(self.stats()).encode()
                elif url.path == "/control":
                    query = parse_qs(url.query)
                    if "reset" in query:
                        self.reset()
                    if "hold" in query:
                        self.released.clear() if query["hold"][0] == "1" else self.released.set()
                elif url.path in ("/server_info", "/get_server_info"):
                    body = b'{"model_path": "fake", "version": "fake"}'
                elif url.path in ("/model_info", "/get_model_info"):
                    body = b'{"model_path": "fake", "is_generation": true}'
                writer.write(
                    b"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                    % (status, b"OK" if status == 200 else b"Bad Request", len(body))
                    + body
                )
                await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--service-ms", type=float, default=50.0, help="mean seconds a request takes, in ms")
    parser.add_argument("--service-dist", choices=("fixed", "uniform", "exp"), default="uniform")
    parser.add_argument("--sample-ms", type=float, default=250.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    worker = Worker(args)
    server = await asyncio.start_server(worker.handle, args.host, args.port, backlog=4096, limit=1 << 20)
    sampler = asyncio.create_task(worker.sample())
    async with server:
        await server.serve_forever()
    sampler.cancel()


if __name__ == "__main__":
    asyncio.run(main())
