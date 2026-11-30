"""
TokenForge: plot an autoscaling run over time: engine replicas (desired and ready) on
top, each request's TTFT by start time below, with the load levels shaded.

Run:
    python bench/plot_timeline.py bench/results/<label>-chat-<stamp>.json \
        bench/results/<label>-replicas.csv --out bench/results/<label>-timeline.png
"""

import argparse
import csv
import json

import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result", help="loadgen result JSON (records carry start_unix)")
    p.add_argument("replicas", help="CSV from bench/phase6_autoscale.sh: t_s,desired,ready")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    d = json.load(open(args.result))
    rows = list(csv.DictReader(open(args.replicas)))
    t0 = d["metadata"]["run_start_unix"]

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                                      gridspec_kw={"height_ratios": [1, 2]})
    t = [float(r["t_unix"]) - t0 for r in rows]
    top.step(t, [int(r["desired"] or 0) for r in rows], where="post", label="desired (KEDA/HPA)")
    top.step(t, [int(r["ready"] or 0) for r in rows], where="post", label="ready")  # "" = none ready
    top.set_ylabel("engine replicas")
    top.legend(loc="upper left")
    top.grid(alpha=0.3)

    for level in d["summary"]:
        recs = [r for r in d["requests"][str(level["concurrency"])] if r["ok"]]
        if not recs:
            continue
        lo, hi = (min(r["start_unix"] for r in recs) - t0, max(r["start_unix"] for r in recs) - t0)
        for ax in (top, bottom):
            ax.axvspan(lo, hi, alpha=0.06 if level["concurrency"] > 8 else 0.0, color="red")
        bottom.scatter([r["start_unix"] - t0 for r in recs], [r["ttft_s"] * 1000 for r in recs], s=4,
                       label=f"c={level['concurrency']}")
    bottom.set_yscale("log")
    bottom.set_ylabel("TTFT (ms), one dot per request")
    bottom.set_xlabel("seconds since the run started")
    bottom.grid(alpha=0.3)
    bottom.legend(loc="upper right", markerscale=3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
