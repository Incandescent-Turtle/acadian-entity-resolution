#!/usr/bin/env bash
# Re-evaluate RQ1 on a config's existing benchmark settings WITHOUT retraining the R-GCNs:
# rebuild the (seeded) benchmark, then evaluate and run the no-blocking search with the
# checkpoints already in results/<name>/rq1/checkpoints/. Use it after adding tiers.
# Launch (from this repo):  nohup bash scripts/run_rq1_reuse.sh configs/rq1_webtrees.yaml > results/logs/rq1_reuse.log 2>&1 &
# Progress:  cat results/logs/rq1_reuse.status   (one line per step: START / DONE / FAILED)
# Stops at the first failure; a step's own log is results/logs/<step>.log.
# Only valid if every new tier's anchors were already excluded from training (see ADR 0017).
set -uo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:?usage: run_rq1_reuse.sh <config.yaml>}
TAG=$(basename "$CONFIG" .yaml)
mkdir -p results/logs
STATUS=results/logs/rq1_reuse.status
echo "$(date -Is) CONFIG $CONFIG" >> "$STATUS"

step() {                        # step <name> <command...>
    local name=$1; shift
    echo "$(date -Is) START  $name" >> "$STATUS"
    if "$@" > "results/logs/$name.log" 2>&1; then
        echo "$(date -Is) DONE   $name" >> "$STATUS"
    else
        echo "$(date -Is) FAILED $name (see results/logs/$name.log)" >> "$STATUS"
        exit 1
    fi
}

step "reuse_${TAG}_benchmark"  uv run acadian-er benchmark      --config "$CONFIG"
step "reuse_${TAG}_evaluate"   uv run acadian-er evaluate       --config "$CONFIG"
step "reuse_${TAG}_unblocked"  uv run acadian-er rq1-unblocked  --config "$CONFIG"
echo "$(date -Is) ALL DONE $CONFIG" >> "$STATUS"
