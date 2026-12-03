#!/bin/bash
# Out-of-sample test of PG 1553+113 marginalised over the published period (Table 6, marginal rows).
cd "$(dirname "$0")"
for q in flux logflux; do
  [ -f q17_pg1553_fixed_${q}.json ] || python3 q17_pred_marginal.py pg1553_fixed_monthly.csv --period 2.18 \
    --sigma-period 0.08 --cutoff_mjd 57222.65 --quantity $q --mnull 50000 \
    --label "PG 1553+113 fixed $q marginal" --out q17_pg1553_fixed_${q} > q17_pg1553_fixed_${q}.log 2>&1
done
