"""A small closed-loop load generator: N concurrent virtual users, each sending requests
back to back for a fixed duration. Reports throughput, error rate and latency percentiles.

Closed-loop (each user waits for its response) measures latency at a given concurrency; it
under-reports latency at overload compared with open-loop tools that send at a fixed rate
(coordinated omission). Use k6, Locust or vegeta for real capacity tests.

    uv run --no-sync python -m cognivex_api.modules.mlops.loadtest --url http://localhost:8000 \\
        --path /health --users 20 --seconds 10
"""

import argparse
import asyncio
import os
import time
from typing import Any

import httpx
import numpy as np

from cognivex_ml.mlops import latency_summary


async def run(
    client: httpx.AsyncClient,
    path: str,
    users: int,
    seconds: float,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    latencies: list[float] = []
    errors = 0
    deadline = time.perf_counter() + seconds

    async def user() -> None:
        nonlocal errors
        while time.perf_counter() < deadline:
            t = time.perf_counter()
            try:
                r = await client.get(path, headers=headers)
                if r.status_code >= 500:
                    errors += 1
            except httpx.HTTPError:
                errors += 1
            latencies.append((time.perf_counter() - t) * 1000)

    start = time.perf_counter()
    await asyncio.gather(*(user() for _ in range(users)))
    elapsed = time.perf_counter() - start
    return {
        "path": path,
        "users": users,
        "requests": len(latencies),
        "throughput_rps": round(len(latencies) / elapsed, 1),
        "error_rate": round(errors / max(len(latencies), 1), 4),
        **latency_summary(np.array(latencies)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--path", default="/health")
    ap.add_argument("--users", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=10.0)
    args = ap.parse_args()
    key = os.environ.get("COGNIVEX_API_KEY")  # never pass secrets on the command line
    headers = {"X-API-Key": key} if key else None

    async def go() -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=args.url, timeout=30) as c:
            return await run(c, args.path, args.users, args.seconds, headers)

    print(asyncio.run(go()))


if __name__ == "__main__":
    main()
