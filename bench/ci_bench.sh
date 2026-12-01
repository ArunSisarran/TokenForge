#!/usr/bin/env bash
# TokenForge CI: benchmark one gateway image behind the fixed-timing fake engine, using the
# compose stack. The CI gate runs it for the base branch's and the PR's gateway on the same
# runner, so runner speed cancels out (bench/regress.py compares them).
#
#     bash bench/ci_bench.sh <gateway image> <label>
set -euo pipefail
IMAGE=$1 LABEL=$2
export GATEWAY_IMAGE=$IMAGE GATEWAY_PORT=${GATEWAY_PORT:-8080}
docker compose --profile fake up -d --no-build --force-recreate --wait
key=$(docker compose exec -T gateway python -m gateway.keys create "ci-$LABEL" --rpm 1000000 --tpm 1000000000)
python bench/loadgen.py --url http://localhost:$GATEWAY_PORT --workload bench/workloads/chat.jsonl --model fake \
  --concurrency 1 16 64 --num-requests 32 --min-rounds 4 --ignore-eos --max-tokens-cap 64 \
  --api-key "$key" --label "$LABEL" --out-dir ci-results | sed -n '/conc /,/^$/p'
docker compose --profile fake down -v > /dev/null 2>&1
