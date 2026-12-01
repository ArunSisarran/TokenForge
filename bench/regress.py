"""
TokenForge: compare loadgen results for a base build and a PR build, and exit 1 if the PR
is worse by more than the tolerance on any watched metric at any concurrency.

Run:
    python bench/regress.py --base ci-results/base-*.json --pr ci-results/pr-*.json
"""

import argparse
import json
import sys
from statistics import mean

# metric -> True if higher is better
WATCHED = {"ttft_ms_p95": False, "tpot_ms_p95": False, "output_tok_per_s": True}


def load(paths):
    """Average each watched metric per concurrency level across repeated runs."""
    runs = [{s["concurrency"]: s for s in json.load(open(p))["summary"]} for p in paths]
    return {c: {m: mean(r[c][m] for r in runs) for m in WATCHED} for c in runs[0]}


def regressions(base, pr, tolerance, min_ms):
    """List (concurrency, metric, base, pr, change) for every metric that got worse beyond limits."""
    out = []
    for c, metrics in base.items():
        for m, higher_better in WATCHED.items():
            b, p = metrics[m], pr[c][m]
            change = (p - b) / b
            worse = -change if higher_better else change
            # Latency must also be worse by min_ms, so sub-millisecond jitter can't fail a PR.
            big_enough = higher_better or (p - b) > min_ms
            if worse > tolerance and big_enough:
                out.append((c, m, b, p, change))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--pr", nargs="+", required=True)
    ap.add_argument("--tolerance", type=float, default=0.10)
    ap.add_argument("--min-ms", type=float, default=5.0)
    args = ap.parse_args()
    base, pr = load(args.base), load(args.pr)

    print(f"{'conc':>5} {'metric':>17} {'base':>9} {'PR':>9} {'change':>8}")
    for c in base:
        for m in WATCHED:
            print(f"{c:>5} {m:>17} {base[c][m]:9.1f} {pr[c][m]:9.1f} {(pr[c][m] - base[c][m]) / base[c][m]:+8.1%}")
    bad = regressions(base, pr, args.tolerance, args.min_ms)
    for c, m, b, p, change in bad:
        print(f"REGRESSION c={c} {m}: {b:.1f} -> {p:.1f} ({change:+.1%})")
    print("FAIL" if bad else f"PASS (tolerance {args.tolerance:.0%}, latency also > {args.min_ms} ms)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
