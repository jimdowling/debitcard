#!/bin/bash
# Scratch helper (untracked): run train.py, print elapsed + key metrics.
cd /mnt/hopsfs/visa/Users/meb10000/debitcard
LOG="${1:-exp_run.log}"
START=$(date +%s)
uv run python train.py > "$LOG" 2>&1
RC=$?
echo "=== EXIT: $RC | elapsed $(( $(date +%s) - START ))s ==="
grep -v -i "Reading data from Hopsworks, using" "$LOG" | grep -iE "fraud rate|Oversampled|threshold|^\s*f1|precision|recall|roc auc|average precision|anomalies detected|Traceback|Error|Pipeline complete" | tail -25
