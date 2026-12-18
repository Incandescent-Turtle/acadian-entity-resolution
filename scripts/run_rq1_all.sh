#!/usr/bin/env bash
# The whole RQ1 rerun, one step after another, with no one watching.
# Launch (from this repo):  nohup bash scripts/run_rq1_all.sh > results/logs/rq1_all.log 2>&1 &
# Progress:  cat results/logs/rq1_all.status   (one line per step: START / DONE / FAILED)
# Stops at the first failure; the step's own log is results/logs/<step>.log.
# Order: depth 1 (main), the nameless-record suggestions (needs depth 1's checkpoints), depth 2, depth 3.
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/logs
STATUS=results/logs/rq1_all.status
: > "$STATUS"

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

step check_setup  uv run python scripts/check_setup.py
step tests        uv run pytest -q
step rq1_depth1   uv run acadian-er rq1 --config configs/rq1_webtrees.yaml
step rq1_nameless uv run acadian-er rq1-nameless --config configs/rq1_webtrees.yaml
step rq1_depth2   uv run acadian-er rq1 --config configs/rq1_webtrees_depth2.yaml
step rq1_depth3   uv run acadian-er rq1 --config configs/rq1_webtrees_depth3.yaml
echo "$(date -Is) ALL DONE" >> "$STATUS"
