# Phase 5: Kubernetes

**Goal:** run the platform on Kubernetes with one Helm chart: the gateway,
Redis and an engine that is either the llm-d inference simulator (inside the
cluster) or real vLLM (outside it), with probes, safe rolling updates and GPU
scheduling.

**Where it runs:** a local `kind` cluster (one control plane, two workers).
All GPU work in this project stays on RunPod, and a RunPod pod can't host
Kubernetes. So real vLLM runs on a RunPod pod that the cluster reaches through
a Service, and **GPU scheduling was tested on a simulated GPU node**: a kind
worker that advertises one `nvidia.com/gpu` with no real device behind it.

**Summary:**

| | Result |
| --- | --- |
| Rolling update of the gateway under load (500 requests, 2 restarts) | 18 and 15 failed → **0 and 0** with a 5 s `preStop` pause |
| 3,000-token stream during a gateway update | cut at 1,532 tokens with the default 30 s grace period → complete with 360 s |
| The cluster in front of real vLLM on an L4 | 949–951 tok/s at c=64 vs 945–951 direct: no measurable cost |
| Engine update with one GPU | the default strategy gets stuck forever; stop-first costs one model load of downtime (60 s on the simulator) |

| Piece | Status |
| --- | --- |
| 1. kind cluster + Helm chart | ✅ done |
| 2. Rolling updates under load | ✅ done |
| 3. The cluster in front of real vLLM on RunPod | ✅ done |
| 4. GPU scheduling (simulated GPU node) | ✅ done |

---

## Piece 1: Cluster and chart

```bash
kind create cluster --name tokenforge --config deploy/kind.yaml
docker build --target gateway -t tokenforge-gateway:dev gateway/
kind load docker-image tokenforge-gateway:dev --name tokenforge
helm install tf deploy/helm/tokenforge --wait --timeout 6m
kubectl exec deploy/tf-gateway -- python -m gateway.keys create alice --rpm 60
```

The chart (`deploy/helm/tokenforge`):

- **Gateway:** a Deployment with 2 replicas and a NodePort Service (kind
  maps it to `localhost:8080`). With two replicas, the Phase 3 design claim
  becomes testable: with a 3-requests-per-minute key, four requests split 3 and 1
  across the pods and the fourth still got `429`, because both pods charge
  the same Redis bucket.
- **Redis:** a StatefulSet with a 1 GiB volume, so the pod keeps its disk,
  and the API keys, across restarts. I deleted the pod and the keys were
  still there. For ~5 s after it came back, the gateway couldn't reach it
  while the Service picked up the new pod address, and returned 503 as
  designed (fail closed).
- **A NetworkPolicy lets only gateway pods reach Redis,** which has no
  password. A test pod was blocked; the same test against the engine, which
  has no policy, connected.
- **The engine** is the llm-d inference simulator v1.2.0, configured with
  INT4's L4 timings (TTFT 80 ms, 21 ms between tokens, 64 concurrent
  sequences) and a 60 s pretend model load. It streams in vLLM's format,
  honors `max_tokens` and `ignore_eos`, and serves vLLM's metric names.
- **A startup probe** on the simulator's `/health/ready` (which returns 503
  during the load) allows up to 5 minutes before the liveness probe starts
  counting. Without it, liveness could kill a pod in the middle of a slow
  model load. Helm's `--wait` correctly waited: the install took 66 s.
- **Every pod is locked down:** non-root, read-only root filesystem, all
  capabilities dropped, default seccomp profile.
- **The chart refuses unsafe settings:** an external engine without an API
  key, or an unknown engine mode, fails the install with a message. A hash
  of the engine Secret in the gateway's pod template restarts the gateway
  pods when the key changes (environment variables are read only at start).

## Piece 2: Rolling updates without dropping requests

`bench/rollout.sh` keeps 32 users busy (500 requests) while the gateway
Deployment is restarted twice, so every failure comes from replacing pods.

| `gateway.preStopSeconds` | Run 1 | Run 2 |
| --- | --- | --- |
| 0 | 18 failed / 500 | 15 failed / 500 |
| 5 | **0** / 500 | **0** / 500 |

**1. Every failure happened before the first token.** No stream was cut part-way:
uvicorn already finishes in-flight requests on SIGTERM. The failures were new
requests that reached a pod that had just started shutting down
(`ReadError`, "server disconnected without sending a response").

**2. The cause is a race when a pod is deleted.** Kubernetes sends SIGTERM and
removes the pod from the Service at the same moment, and each node updates its
routing a little later. For that moment, requests still arrive at a pod that
is closing. The `preStop` pause (Kubernetes' built-in `sleep` action, so no
`sleep` binary needed) keeps the pod serving normally for 5 s after it has
left the Service; SIGTERM comes after nothing is routed to it any more. The
cost: each pod takes 5 s longer to replace, and TTFT p95 rose from ~102 to
~114 ms during the rollouts.

**3. Kubernetes' default 30 s grace period silently cut a long stream.** A
3,000-token stream (~63 s) got 1,532 tokens and no error when the gateway was
updated 3 s in: 5 s of pause plus the 30 s grace period, then the pod was
killed. I set `terminationGracePeriodSeconds` from the gateway's own limits
(4,096 tokens × ~75 ms TPOT p95 at c=64 ≈ 310 s → 360 s), and the stream
completed: 3,000 of 3,000. The trade-off: a replaced pod can stay
`Terminating` for up to 6 minutes while its streams finish, but nothing waits
on it, since the new pods are already serving.

## Piece 3: The cluster in front of real vLLM

`bench/phase5.sh` creates the RunPod pod through RunPod's REST API, waits for
it, refuses to continue if vLLM answers without a key, switches the chart to
`engine.mode=external`, benchmarks direct and through the cluster
alternately (direct, cluster, direct, cluster), and on any exit (including
Ctrl-C) deletes the pod and switches back to the simulator.

| c=64 | Direct r1 | Cluster r1 | Direct r2 | Cluster r2 |
| --- | --- | --- | --- | --- |
| tok/s | 951.0 | 948.6 | 944.7 | 950.8 |
| TPOT p50 | 57.7 ms | 59.8 ms | 57.6 ms | 58.2 ms |
| Steady-state TTFT p50 | 465 ms | 334 ms | 478 ms | 372 ms |
| Steady-state SLO met | 184/192 | 189/192 | 167/192 | 173/192 |

**4. The cluster costs nothing measurable.** Throughput and TPOT through
NodePort → kube-proxy → gateway pod → Service → RunPod matched the direct
runs at every level.

**5. Alternating the runs measured the noise and corrected Phase 4.** The
two direct runs differ by ~20 ms of TTFT at c=1 and 17 points of SLO
attainment at c=64, which is the noise floor of this internet path. From c=8
up, the cluster path was 100–150 ms *faster* to the first token in both
rounds. Phase 4 saw the same thing and I put it down to the network drifting
between runs; alternating rules that out. My hypothesis was the client: going
direct, loadgen on macOS receives every stream over the internet itself,
while via the cluster a Linux process does. **The final session (Phase 7)
ruled that out:** a Linux pod in the cluster saw the same gap. The cause is
still open.

**6. Three of 2,048 requests through the cluster failed with `502 engine
unavailable`, and none direct.** I suspect an idle-connection race: vLLM
closes keep-alive connections after 5 s idle, and httpx's pool also keeps
idle connections for 5 s. The usual fix is a shorter client-side idle limit
(4 s), plus logging the real error. **Confirmed in the final session (Phase 7):**
an idle-connection probe got 5 × `502` in 800 requests at 5 s and 0 in 800 at
4 s, which is now the default.

Two bugs found while testing the script against a fake RunPod API:

- **Stale endpoints.** I first made external mode by removing the selector
  from the simulator's Service. Kubernetes kept that Service's automatically
  created EndpointSlices, still pointing at the deleted simulator pod, so
  kube-proxy sent some connections there and the gateway returned 504s.
  External mode now uses its own Service (`tf-engine-external`). Don't switch
  a Service between having a selector and not having one.
- **`helm upgrade` with no `--set` or `-f` reuses the last release's
  values,** so "switch back to the simulator" silently did nothing. The
  script now always passes `--reset-values`.

## Piece 4: GPU scheduling (simulated)

```bash
bash deploy/fake-gpu.sh                      # tokenforge-worker: nvidia.com/gpu=1 + taint
helm upgrade tf deploy/helm/tokenforge --reset-values --set engine.gpus=1 --wait
```

`deploy/fake-gpu.sh` adds `nvidia.com/gpu: 1` to the node's capacity (an
extended resource: the scheduler counts it, nothing backs it) and the taint
`nvidia.com/gpu=present:NoSchedule`, like a real GPU node. With
`engine.gpus=1`, the engine requests one GPU (as a limit; Kubernetes copies
it to the request) and tolerates the taint. I picked `tokenforge-worker`
because Redis's volume is pinned to the other worker, and a tainted node
could never take Redis back.

**7. Placement:** the engine ran on the GPU node, and the gateways and Redis
stayed off it. The node showed `nvidia.com/gpu 1/1` allocated.

**8. A second replica waits for a GPU:** scaled to 2, the new pod stayed
`Pending` with "0/3 nodes are available: 1 node(s) had untolerated taint(s)
[the control plane], 2 Insufficient nvidia.com/gpu". In a real cluster, that
`Pending` pod is the signal a node autoscaler would act on.

**9. Kubernetes' default update strategy gets stuck with one GPU.** The
default starts the new pod before stopping the old one (25% surge, 0%
unavailable, rounded). The new pod waits for the old pod's GPU, and the old pod
waits for the new pod to be ready. Nothing breaks, because the old pod keeps
serving, but the update never happens; after the Deployment's 10-minute
progress deadline it's marked failed. The chart sets `maxSurge: 0,
maxUnavailable: 1` for GPU engines: stop the old pod, then start the new one.

**10. Stopping first costs one model load of downtime.** With a request every
0.5 s through the gateway during an engine update: **60 s of outage**, exactly
the simulator's 60 s pretend load (106 fast `502`s and one request that hung
until its 5 s timeout). With real vLLM, that's ~2–3 minutes per engine
update. The only ways to update with no outage are a spare GPU
(N+1 capacity, which lets the new pod start first) or more than one replica
behind the Service.

Side lesson: to show the stuck update I changed the strategy with
`kubectl patch`. Helm 4 applies changes server-side and records who owns each
field, so the next `helm upgrade` refused to overwrite fields "owned by
kubectl-patch" rather than silently discarding a manual change.
`--force-conflicts` took them back.

## What this sets up

- **Phase 6:** several simulated engine replicas behind cache-aware routing,
  and autoscaling on vLLM's queue-length metric. Finding 8 (a `Pending` GPU
  pod) and finding 10 (one model load of downtime per change) are the
  constraints an autoscaler has to work within.
- **Saved for one final real-vLLM session:** the keep-alive fix for the
  502s, and loadgen run from inside the cluster to test the
  faster-indirect hypothesis.
- **Not done:** GPU scheduling on a real GPU node (NVIDIA GPU Operator,
  device plugin), which RunPod can't provide; Redis replication.
