#!/bin/bash
# M12: censoring test at K 2000 per row; waits for run_q14.sh; resumes if restarted
cd "$(dirname "$0")"
while pgrep -f run_q14.sh >/dev/null; do sleep 30; done
python3 q11_censoring_far.py pks0521_fixed_monthly.csv --label pks0521_ul10_K2000 --upper-limits gap \
  --ul-frac 0.10 --K 2000 --bank 1000 --ncal 2000 >> q11_K2000.log 2>&1
