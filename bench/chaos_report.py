"""
TokenForge: line up a chaos run's failed requests against the crashes that caused them.

Run:
    python bench/chaos_report.py bench/results/<label>-multi_prefix-<stamp>.json \
        bench/results/<label>-events.csv
"""

import argparse
import collections
import csv
import json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", help="loadgen result JSON")
    p.add_argument("events", help="CSV from bench/chaos.sh: t_unix,target,pod")
    args = p.parse_args()

    reqs = [r for level in json.load(open(args.result))["requests"].values() for r in level]
    events = sorted((float(e["t_unix"]), e["target"]) for e in csv.DictReader(open(args.events)))
    t0 = min(r["start_unix"] for r in reqs)
    print(f"{len(reqs)} requests, {sum(not r['ok'] for r in reqs)} failed")

    by_event = collections.defaultdict(list)
    for r in reqs:
        if r["ok"]:
            continue
        # Blame the latest crash before the request could have ended (requests here last
        # under 10 s): that also catches requests already in flight when the crash hit.
        cause = max((e for e in events if e[0] <= r["start_unix"] + 10), default=events[0])
        by_event[cause].append(r)

    for t, target in events:
        bad = by_event.get((t, target), [])
        print(f"\n{target} crashed at t={t - t0:.0f} s: {len(bad)} failed requests")
        if not bad:
            continue
        starts = sorted(r["start_unix"] - t for r in bad)
        cut = sum(r["ttft_s"] is not None for r in bad)
        print(f"  failures started {starts[0]:+.1f} s to {starts[-1]:+.1f} s after the crash")
        print(f"  {cut} cut mid-stream (after the first token), {len(bad) - cut} before the first token")
        for err, n in collections.Counter((r["error"] or "")[:90] for r in bad).most_common(3):
            print(f"  {n:4d} x {err}")


if __name__ == "__main__":
    main()
