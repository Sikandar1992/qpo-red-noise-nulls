#!/bin/bash
# M2 ablation chain on the PG 1553+113 fixed-index flux template; skips finished runs
cd "$(dirname "$0")"
C=pg1553_fixed_monthly.csv
COMMON="--K 16000 --bank 20000 --ncal 8000 --truths 0 1 2 5"
run(){ lab=$1; shift; [ -f q13_${lab}_far.csv ] && { echo "skip $lab"; return; }; python3 q13_ablation.py $C --label $lab $COMMON "$@" > q13_${lab}.log 2>&1; }
run base
run white0 --white 0
run equal --errors equal
run tk --generator tk
run fill --fill-gaps
run tk_white0 --generator tk --white 0
