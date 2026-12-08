#!/usr/bin/env bash
# RL v3 (decide-fast test): demos -> train (live, live_gap x 3 seeds) -> val selection (incl. the clone)
# -> the 42 Phase 5 test days. Resumable: each step skips finished work.
#   bash scripts/run_rl_v3.sh
set -euo pipefail
PY=.venv/Scripts/python.exe; LOG=results/rl_v3/logs; mkdir -p "$LOG"
[ -f results/rl_v3/demos/actuated.npz ] || $PY -u scripts/collect_demos.py --config configs/rl_v3.yaml > "$LOG/demos.log" 2>&1
$PY -u scripts/train_all.py --config configs/rl_v3.yaml --init bc --tag v3 --variants live live_gap --parallel 2 > "$LOG/train_all.log" 2>&1
$PY -u scripts/select_checkpoints.py --config configs/rl_v3.yaml --tag v3 --workers 12 > "$LOG/select.log" 2>&1
$PY -u scripts/run_phase5.py --configs configs/rl_v3_test_normal.yaml configs/rl_v3_test_heavy.yaml configs/rl_v3_test_event.yaml --tag v3_best --variants live live_gap --workers 12 > "$LOG/test.log" 2>&1
echo "RL v3 pipeline done" > "$LOG/DONE"
