# Phase 7: Observability, chaos testing and a CI benchmark gate

**Goal:** see what the platform is doing (metrics, dashboards, traces), find
out what breaks when parts of it fail, and stop a slower gateway from being
merged.

**Where it runs:** the kind cluster from Phases 5–6 with the llm-d simulator,
and GitHub Actions for CI. There's no GPU here, so the NVIDIA DCGM exporter
(GPU utilization and memory) isn't included; it needs a real GPU node, which
RunPod can't provide.

**Summary:**

| | Result |
| --- | --- |
| Gateway + router overhead, from traces | Redis 0.25 + 0.20 ms, router scheduling 0.12 ms, against ~830 ms to the first token |
| Worst single crash | the router (one pod): 34 failed requests out of 1,000 |
| Same crash with 2 router replicas | 5 failed requests, but the prefix-cache hit rate falls from 91% to 80% |
| CI gate | identical builds pass (noise ≤ 5.2%); a 20 ms slowdown fails (+18.6% to +24.8% TTFT p95) |

| Piece | Status |
| --- | --- |
| 1. Metrics: gateway counters, Prometheus, Grafana dashboard | ✅ done |
| 2. Tracing: OpenTelemetry → Jaeger, gateway + router | ✅ done |
| 3. Chaos test | ✅ done |
| 4. CI: tests, chart checks, benchmark regression gate | ✅ done (verified locally; runs on the next PR) |

---

## Piece 1: Metrics and dashboard

**The gateway had no metrics**, so nothing showed how many requests it
accepted, rejected or rate-limited. It now exposes `/metrics` with one counter,
`tokenforge_gateway_responses_total{code}`, counting every chat-completion
response by HTTP status (200, 401, 429, 502, 503, 504). A test checks that
200, 401 and 429 are counted separately. The gateway pods carry
`prometheus.io/*` annotations, so the Prometheus from Phase 6 scrapes them
every 5 s.

**Grafana** (community chart 14.7.0, Grafana 13.3) is installed by
`deploy/observability.sh` with the Prometheus data source and the dashboard
(`deploy/grafana/tokenforge.json`) already loaded:

| Panel | Query (simplified) |
| --- | --- |
| Gateway responses by status | `sum by (code) (rate(tokenforge_gateway_responses_total[1m]))` |
| Output tokens per second | `sum(rate(vllm:generation_tokens_total[1m]))` |
| Time to first token, p50 / p95 | `histogram_quantile(…, vllm:time_to_first_token_seconds_bucket)` |
| Time between tokens, p50 / p95 | `histogram_quantile(…, vllm:inter_token_latency_seconds_bucket)` |
| Requests in flight per replica | `vllm:num_requests_running` and `…_waiting` by pod |
| Engine replicas | `count(vllm:num_requests_running)` |
| Prefix-cache hit rate | `rate(vllm:prefix_cache_hits_total) / rate(…_queries_total)` |
| KV cache usage per replica | `vllm:kv_cache_usage_perc` by pod |

All panels use vLLM's own metric names, which the simulator also exposes, so
the dashboard works unchanged against real vLLM. I ran every query against
Prometheus under load, and each returned data.

```bash
kubectl port-forward -n monitoring svc/grafana 3000:80   # http://localhost:3000, anonymous viewer
```

## Piece 2: Tracing

The gateway uses OpenTelemetry (SDK 1.45, instrumentation 0.66b2) for FastAPI,
httpx and Redis. It exports over OTLP only when `OTEL_EXPORTER_OTLP_ENDPOINT`
is set (chart value `gateway.tracing.otlpEndpoint`), so tests and Docker Compose
are unchanged. The httpx instrumentation adds a `traceparent` header to the
engine call. The llm-d router has its own tracing setting; with it on, its
endpoint picker joins the same trace. Both sample 10% of requests, and the
router follows the gateway's decision (`parentbased_traceidratio`). Traces
go to **Jaeger 2.23** (all-in-one, in-memory), whose query API is now
`/api/v3`.

**Trace context passed through Envoy to the picker:** 45 of 46 sampled traces
contained spans from both `tokenforge-gateway` and `llm-d-router/epp`. Median
span durations under load (c=16):

| Span | Median |
| --- | --- |
| Gateway: API key lookup (`HGETALL`) | 0.25 ms |
| Gateway: rate-limit check (`EVALSHA`) | 0.20 ms |
| Router: whole scheduling decision (`request_orchestration`) | 0.12 ms |
| Router: all four scorers (`scoring`) | 0.02 ms |
| Gateway: call to the engine, until its first bytes (`POST`) | 827 ms |

**1. The gateway and router add under 1 ms to a request whose first token
takes ~830 ms;** everything else is the engine. (TTFT was high here because
autoscaling had shrunk the engine to one replica, too few to cache 48
tenants.) It agrees with Phase 3's 2.5 ms measurement, now broken down by
step.

**2. The FastAPI instrumentation's defaults made traces unreadable.** It
created a span for every chunk sent on the stream: 5,885 spans for 46
requests. `exclude_spans=["receive", "send"]` removed them.

## Piece 3: Chaos test

`bench/chaos.sh` runs 1,000 requests at c=16 through the router (4 engine
replicas, autoscaling off) and force-deletes the **busiest** pod of each
component in turn, 45 s apart. `bench/chaos_report.py` blames each failed
request on the latest crash before it could have ended.

A force-delete removes the pod from its Service immediately and kills the
container within a few seconds: a 2,000-token stream was cut 3 s after the
delete. So this simulates sudden pod loss, not an instant process kill.

| Crash (busiest pod) | 1 router | 2 all-active routers |
| --- | --- | --- |
| 1 of 4 engine pods | 1 failed (1 stream cut) | 2 failed (2 streams cut) |
| Redis | 7 failed: `503 rate limiter unavailable`, +1.3 to +1.7 s | 8 failed, same |
| **Router** | **34 failed**: 15 streams cut + 19 × `502`, −1.8 to +1.9 s | **5 failed**: 5 streams cut, no `502` |
| 1 of 2 gateway pods | 1 failed (1 stream cut) | 1 failed |
| **Total** | **43 / 1,000** | **16 / 1,000** |

**3. The single router pod was the weak point.** Its Envoy sits in the data
path: every token of every stream passes through it. Losing it cut every
stream it carried and refused new requests until the replacement started,
about 3.7 s. Engine and gateway crashes barely registered: the Service drops
the pod at once and the other replicas take the traffic.

**4. Redis failing closed costs about half a second of `503`s.** The
StatefulSet recreated the pod and the gateway reconnected within ~1.7 s.
This is the Phase 3 design (refuse rather than serve without limits) doing
what it should.

**5. Two all-active router replicas fixed it, at a cost.** The router crash
now cost only the 5 streams that were on the killed pod, and new requests
went to the survivor. But each replica keeps its own record of which engine
has which prefix, so a tenant's requests can be routed by a replica that
hasn't seen them. On the Phase 6 routing benchmark the hit rate fell from
91.2–91.4% (four runs, one router) to 80.4% (one run, two routers), and TTFT
p50 rose from 50 to 53 ms. The chart's experimental cross-replica sync
through Redis aims at this; I didn't test it.

Testing notes:

- My first run crashed the *first* pod in each list, not the busiest. A
  gateway crash then caused 0 failures, which proved nothing: that pod might
  not have been carrying traffic. The script now picks the busiest pod
  (gateway: open connections from `/proc/net/tcp`; engine: running requests
  from `/metrics`).
- A 2-router run was ruined when the laptop slept for 21 minutes in the
  middle (two crashes 1,265 s apart instead of 45). I discarded it and reran
  under `caffeinate`. The crash gaps in the reported runs are 45/45/45 s and
  45/45/46 s.

## Piece 4: CI

`.github/workflows/ci.yml` has two jobs:

- **test** (every push and PR): the gateway and bench unit tests (8), plus
  `helm lint` and `helm template` in every chart mode (simulator, GPU +
  autoscaling, external).
- **bench-gate** (PRs only): builds the gateway from the PR **and** from the
  base branch on the same runner, then benchmarks them alternately (base,
  PR, base, PR) behind the fixed-timing fake engine in the compose stack
  (`bench/ci_bench.sh`: chat workload, c=1/16/64, 64-token outputs).
  `bench/regress.py` averages each side and fails the job if TTFT p95 or TPOT
  p95 is more than **10% and 5 ms** worse, or throughput is more than 10%
  lower, at any level.

**6. Comparing against the base branch on the same runner is what makes the
gate usable.** Shared CI runners differ in speed from day to day, so stored
baseline numbers would make the gate flaky. Building both versions on one
runner cancels that out. The 5 ms floor stops a 2 ms wobble on a 20 ms
number from counting as 10%.

**7. Tested locally (laptop, Docker Desktop):** identical builds passed, with
the largest difference +5.2% (TTFT p95 at c=64). A build with a deliberate
20 ms pause in every request failed at all three levels (TTFT p95 +24.8%,
+18.6%, +21.1%). The gate's sensitivity follows from the noise: it catches a
slowdown of about 10% or more (roughly 9 ms at c=1, 16 ms at c=64) and will
miss smaller ones. The workflow itself hasn't run on GitHub yet; the first PR
after this commit will run it.

## What I didn't do

- GPU metrics (DCGM exporter): needs a real GPU node.
- Alerting rules (for example, on the 502 rate or the TTFT SLO).
- Cross-replica prefix sync for the router (alpha in the chart).
- Running the benchmark gate against real vLLM: CI has no GPU, so it guards
  the gateway, not the engine.
