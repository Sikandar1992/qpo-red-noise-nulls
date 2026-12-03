#!/bin/bash
# M3 / free-index Table 5: waits for the q13 chain, then four light curves; skips finished runs
cd "$(dirname "$0")"
while pgrep -f run_q13.sh >/dev/null; do sleep 30; done
O="--bank 20000 --ncal 8000 --K 8000"
run(){ lab=$1; shift; [ -f q14_${lab}_summary.json ] && { echo "skip $lab"; return; }; python3 q14_double_calibration.py "$@" --label $lab $O > q14_${lab}.log 2>&1; }
run fixed_flux pg1553_fixed_monthly.csv --p-paper 5.402e-04 3.076e-03
run free_flux  pg1553_free_monthly.csv  --p-paper 5.960e-03 2.852e-02
run fixed_ln   pg1553_fixed_monthly.csv --quantity logflux --p-paper 2.243e-04 2.882e-03
run free_ln    pg1553_free_monthly.csv  --quantity logflux --p-paper 3.852e-03 6.011e-02
[ -f q15_tk.csv ] || python3 q15_masked_e13.py --generator tk --out q15_tk > q15_tk.log 2>&1
[ -f q15_e13.csv ] || python3 q15_masked_e13.py --generator e13 --out q15_e13 > q15_e13.log 2>&1
