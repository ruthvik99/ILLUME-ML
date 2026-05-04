#!/bin/bash
set -u
PY=/opt/anaconda3/envs/illume/bin/python
LOG_DIR=../results/_logs
SUMMARY="$LOG_DIR/sweep_summary.txt"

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
    echo "[$(date '+%H:%M:%S')] FAIL   $label (${dt}s)" | tee -a "$SUMMARY"
  fi
}

run "real_FI_ill_diabetes_lgbm"  "$PY" train_eval_feature_importance.py    --dataset diabetes --bb lgbm
run "real_DT_ill_diabetes_lgbm"  "$PY" train_eval_decision_rule.py         --dataset diabetes --bb lgbm
run "real_FI_base_diabetes_lgbm" "$PY" baseline_eval_feature_importance.py --dataset diabetes --bb lgbm
run "real_DT_base_diabetes_lgbm" "$PY" baseline_eval_decision_rule.py      --dataset diabetes --bb lgbm
