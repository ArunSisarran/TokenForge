"""
TokenForge: provoke the idle-connection race between the gateway and the engine. Each
worker sends a tiny request, then waits 4.5-5.5 s (around vLLM's 5 s idle timeout) so the
gateway's pooled connection to the engine sits idle right at the edge, and repeats.

Run:
    python bench/idle_probe.py --url http://localhost:8080 --api-key <key> \
        --workers 8 --requests 60 --label <label>
"""

import argparse
import asyncio
import collections
import json
import random
import time
from pathlib import Path

import httpx


async def worker(client, url, key, model, n, rng, results):
    """Send n tiny requests, each after an idle gap near the engine's keep-alive timeout."""
    for _ in range(n):
        await asyncio.sleep(rng.uniform(4.5, 5.5))
        body = {"model": model, "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 2, "stream": True}
        t = time.time()
        try:
            async with client.stream("POST", url, json=body, headers={"Authorization": f"Bearer {key}"}) as r:
                text = (await r.aread()).decode(errors="replace")
                ok = r.status_code == 200 and "[DONE]" in text
                results.append({"t": t, "ok": ok, "error": None if ok else f"HTTP {r.status_code}: {text[:120]}"})
        except Exception as e:
            results.append({"t": t, "ok": False, "error": repr(e)[:160]})


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--api-key", required=True)
    p.add_argument("--model", default="qwen3-8b")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--requests", type=int, default=60, help="per worker")
    p.add_argument("--label", required=True)
    p.add_argument("--out-dir", default="bench/results")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    results = []
    # A fresh client connection per request: the gateway's own server also closes idle
    # connections after 5 s, so reusing them here would add a second, unrelated race.
    limits = httpx.Limits(max_keepalive_connections=0)
    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        await asyncio.gather(*(worker(client, args.url.rstrip("/") + "/v1/chat/completions", args.api_key,
                                      args.model, args.requests, random.Random(args.seed + i), results)
                               for i in range(args.workers)))
    failed = [r for r in results if not r["ok"]]
    print(f"{args.label}: {len(results) - len(failed)}/{len(results)} ok")
    for err, n in collections.Counter(r["error"][:100] for r in failed).most_common(3):
        print(f"  {n:3d} x {err}")
    out = Path(args.out_dir) / f"{args.label}-idle-probe.json"
    out.write_text(json.dumps({"args": {k: v for k, v in vars(args).items() if k != "api_key"},
                               "results": results}, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    asyncio.run(main())
