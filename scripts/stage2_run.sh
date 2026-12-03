#!/bin/bash
set -u
echo '=== PG 1553+113 (J1555.7+1111) ==='
python -u q02_batch_lat_qpo.py --script ./analyse_lat_qpo_emp.py --dirs /home/sikandar/xposat/fermi_lat_work /home/sikandar/xposat/fermi_lat_bllac --outdir qpo_batch_emp_s2 --cadence monthly --quantity flux --bank 10000 --ncal 50000 --nproc 8 --only 'J1555.7+1111'
echo '=== NVSS J141826-023336 (J1418.4-0233) ==='
python -u q02_batch_lat_qpo.py --script ./analyse_lat_qpo_emp.py --dirs /home/sikandar/xposat/fermi_lat_work /home/sikandar/xposat/fermi_lat_bllac --outdir qpo_batch_emp_s2 --cadence monthly --quantity flux --bank 10000 --ncal 50000 --nproc 8 --only 'J1418.4-0233'
echo '=== PKS 0447-439 (J0449.4-4350) ==='
python -u q02_batch_lat_qpo.py --script ./analyse_lat_qpo_emp.py --dirs /home/sikandar/xposat/fermi_lat_work /home/sikandar/xposat/fermi_lat_bllac --outdir qpo_batch_emp_s2 --cadence monthly --quantity flux --bank 10000 --ncal 50000 --nproc 8 --only 'J0449.4-4350'
echo '=== PKS 0537-441 (J0538.8-4405) ==='
python -u q02_batch_lat_qpo.py --script ./analyse_lat_qpo_emp.py --dirs /home/sikandar/xposat/fermi_lat_work /home/sikandar/xposat/fermi_lat_bllac --outdir qpo_batch_emp_s2 --cadence monthly --quantity flux --bank 10000 --ncal 50000 --nproc 8 --only 'J0538.8-4405'
echo '=== TXS 0059+581 (J0102.8+5824) ==='
python -u q02_batch_lat_qpo.py --script ./analyse_lat_qpo_emp.py --dirs /home/sikandar/xposat/fermi_lat_work /home/sikandar/xposat/fermi_lat_bllac --outdir qpo_batch_emp_s2 --cadence monthly --quantity flux --bank 10000 --ncal 50000 --nproc 8 --only 'J0102.8+5824'
echo '=== all ==='
python -u q02_batch_lat_qpo.py --script ./analyse_lat_qpo_emp.py --dirs /home/sikandar/xposat/fermi_lat_work /home/sikandar/xposat/fermi_lat_bllac --outdir qpo_batch_emp_s2 --cadence monthly --quantity flux --summary-only
