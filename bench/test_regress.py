"""Tests for bench/regress.py. Run: python -m pytest bench -q"""

from bench.regress import regressions

BASE = {16: {"ttft_ms_p95": 100.0, "tpot_ms_p95": 22.0, "output_tok_per_s": 700.0}}


def test_regressions():
    same = {16: dict(BASE[16])}
    assert regressions(BASE, same, 0.10, 5.0) == []
    slow = {16: {**BASE[16], "ttft_ms_p95": 115.0}}           # +15% and +15 ms
    assert [r[1] for r in regressions(BASE, slow, 0.10, 5.0)] == ["ttft_ms_p95"]
    jitter = {16: {**BASE[16], "tpot_ms_p95": 25.0}}          # +14% but only +3 ms
    assert regressions(BASE, jitter, 0.10, 5.0) == []
    fewer = {16: {**BASE[16], "output_tok_per_s": 600.0}}     # -14% throughput
    assert [r[1] for r in regressions(BASE, fewer, 0.10, 5.0)] == ["output_tok_per_s"]
    faster = {16: {**BASE[16], "ttft_ms_p95": 50.0}}          # improvements never fail
    assert regressions(BASE, faster, 0.10, 5.0) == []
