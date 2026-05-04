#!/bin/bash
# Option E: real-world only, 2 datasets × LGB. ~1.5-2h target.
set -u
PY=/opt/anaconda3/envs/illume/bin/python
LOG_DIR=../results/_logs
mkdir -p "$LOG_DIR"
SUMMARY="$LOG_DIR/sweep_summary.txt"
: > "$SUMMARY"

run() {
  local label="$1"; shift
  local logfile="$LOG_DIR/${label}.log"
  echo "[$(date '+%H:%M:%S')] START  $label" | tee -a "$SUMMARY"
  local t0=$(date +%s)
  if "$@" > "$logfile" 2>&1; then
    local dt=$(( $(date +%s) - t0 ))
    echo "[$(date '+%H:%M:%S')] OK     $label (${dt}s)" | tee -a "$SUMMARY"
  else
    local dt=$(( $(date +%s) - t0 ))
    echo "[$(date '+%H:%M:%S')] FAIL   $label (${dt}s) — see $logfile" | tee -a "$SUMMARY"
  fi
}

for ds in compas breast; do
  run "real_FI_ill_${ds}_lgbm"  "$PY" train_eval_feature_importance.py    --dataset $ds --bb lgbm
  run "real_DT_ill_${ds}_lgbm"  "$PY" train_eval_decision_rule.py         --dataset $ds --bb lgbm
  run "real_FI_base_${ds}_lgbm" "$PY" baseline_eval_feature_importance.py --dataset $ds --bb lgbm
  run "real_DT_base_${ds}_lgbm" "$PY" baseline_eval_decision_rule.py      --dataset $ds --bb lgbm
done

echo "[$(date '+%H:%M:%S')] DONE all scripts" | tee -a "$SUMMARY"
