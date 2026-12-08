#!/usr/bin/env bash
# RL v2 pipeline (resumable: every stage skips finished work). Run from the repo root in Git Bash:
#   bash scripts/run_rl_v2.sh
# demos (tuned actuated, calibrated camera) -> train live+hybrid x 3 seeds (600k, as rd600)
# -> checkpoint selection on val -> v2 on the 42 test days -> v1 with the calibrated camera (heavy, event)
set -euo pipefail
PY=.venv/Scripts/python.exe
LOG=results/rl_v2/logs
mkdir -p "$LOG"
[ -f results/rl_v2/demos/actuated.npz ] || $PY -u scripts/collect_demos.py --config configs/rl_v2.yaml > "$LOG/demos.log" 2>&1
$PY -u scripts/train_all.py --config configs/rl_v2.yaml --init bc --tag v2 --variants live hybrid --parallel 2 > "$LOG/train_all.log" 2>&1
$PY -u scripts/select_checkpoints.py --config configs/rl_v2.yaml --tag v2 --workers 12 > "$LOG/select.log" 2>&1
$PY -u scripts/run_phase5.py --configs configs/rl_v2_test_normal.yaml configs/rl_v2_test_heavy.yaml configs/rl_v2_test_event.yaml \
    --tag v2_best --variants live hybrid --workers 12 > "$LOG/test.log" 2>&1
$PY -u scripts/run_phase5.py --configs configs/rl_v2_v1cal_heavy.yaml configs/rl_v2_v1cal_event.yaml \
    --tag rd600_best --variants live hybrid --workers 12 > "$LOG/v1cal.log" 2>&1
echo "RL v2 pipeline done" > "$LOG/DONE"
