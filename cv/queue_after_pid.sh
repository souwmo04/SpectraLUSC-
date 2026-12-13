#!/usr/bin/env bash
# Wait for another process to exit, then run both CV runs and their analysis.
# Usage: bash queue_after_pid.sh <windows-pid> "<patch_dataset folder>"
PID="$1"
DATA="$2"
cd "$(dirname "$0")"
echo "[$(date '+%F %T')] waiting for PID $PID to exit"
while powershell -NoProfile -Command "if (Get-Process -Id $PID -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"; do
  sleep 60
done
echo "[$(date '+%F %T')] PID $PID finished; starting CV (selection by macro-F1)"
python run_cv.py --data "$DATA" --tag select_macro_f1 --select macro_f1
echo "[$(date '+%F %T')] starting CV (selection by accuracy)"
python run_cv.py --data "$DATA" --tag select_acc --select acc
echo "[$(date '+%F %T')] analysing"
python analyze_cv.py --tag select_macro_f1
python analyze_cv.py --tag select_acc
echo "[$(date '+%F %T')] all done"
