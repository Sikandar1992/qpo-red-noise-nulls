# qpo-red-noise-nulls

Code and result files for

> S. Akbar, Z. Shah and Z. Malik (2026), *The red-noise model sets the significance
> of gamma-ray quasi-periodic oscillations in blazars* (submitted).

The paper asks how much the significance of a QPO in a Fermi-LAT light curve depends
on the red-noise model used as the null. It compares nine null procedures on simulated
light curves with known truth, applies them to PG 1553+113 and PKS 0521$-$36, tests
published periods out of sample, and runs the procedure on a sample of blazars.

Every table and figure can be redrawn from the files in `results/` without rerunning
any simulation. Rerunning the simulations reproduces the numbers to within the Monte
Carlo error; with `--nproc 2` (the setting used) they are reproduced exactly, because
each script splits its seeds by process.

## Layout

| Folder | Content |
|---|---|
| `scripts/` | All scripts, one task each, no shared imports |
| `data/lcr/` | Monthly LAT Light Curve Repository (LCR) light curves of PG 1553+113 and PKS 0521$-$36, fixed and free photon index, as downloaded on 16 and 17 Nov 2026 |
| `data/sample_lcr/` | The 68 monthly LCR light curves of the blazar sample |
| `results/simulations/` | Simulation-study outputs (false-alarm rates, power, checks) |
| `results/real_data/` | Period search and out-of-sample tests on the two sources |
| `results/figure_data/` | Saved data from which Figs 3 to 5 are drawn (`*_plot.npz`) |
| `results/revision/` | Outputs of the revision runs (`q08` to `q17`) |
| `results/sample/` | Blazar-sample summaries and per-source JSON files |

## Installation

Python 3.8 or later with the packages in `requirements.txt`:

    pip install -r requirements.txt

No Fermitools are needed: all inputs are LCR CSV files.

`scripts/check_delcgen.py` (one cross-check in Appendix A) needs `DELCgen.py` by
S. D. Connolly (https://github.com/samconnolly/DELightcurveSimulation). That repository
carries no licence, so `DELCgen.py` is not included here; place a Python 3 copy of it
next to `check_delcgen.py`. Nothing else uses it.

## Where each table and figure comes from

All commands are run inside `scripts/`. `PGF`, `PGV`, `PKF` and `PKV` stand for the
four files in `data/lcr/`:

    PGF=../data/lcr/4FGL_J1555.7+1111_monthly_16_11_2026.csv   # PG 1553+113, fixed index
    PGV=../data/lcr/4FGL_J1555.7+1111_monthly.csv              # PG 1553+113, free index
    PKF=../data/lcr/4FGL_J0522.9-3628_monthly_17_11_2026.csv   # PKS 0521-36, fixed index
    PKV=../data/lcr/4FGL_J0522.9-3628_monthly.csv              # PKS 0521-36, free index

| Item | Script | Result file(s) |
|---|---|---|
| Table 1, Fig 1 | `qpo_null_final.py`, `plot_far_fig1.py` | `results/simulations/final_far.csv` |
| Fig 2, Table D1 | `qpo_null_final.py`, `plot_power_fig2.py` | `results/simulations/final_power.csv` |
| Table C1 | `qpo_null_final.py` | `results/simulations/rob_*_far.csv` |
| Appendix A | `validate_components.py`, `validate_emp.py`, `check_delcgen.py` | `results/simulations/validate_emp.log` |
| Table B1 | `qpo_null_final_emp.py` | `results/simulations/emp*_far.csv` |
| Table 2 | `q10_pipeline_far.py` | `results/revision/q10_*_far.csv` |
| Tables 3 and 7, Figs 3 and 5 | `analyse_lat_qpo_emp.py`, `analyse_lat_qpo.py`, `plot_lc_periodogram.py` | `results/real_data/pg1553_*`, `pks0521_*`; `results/figure_data/*_plot.npz` |
| Table 4 | `psd_fit_without_peak.py` | `results/real_data/peakmask.log` |
| Table 5 | `q14_double_calibration.py`, `q14_make_table.py` | `results/revision/q14_*` |
| Tables 6 and 8, Fig 4 | `predictive_period_test_emp.py`, `predictive_period_test.py`, `q17_pred_marginal.py`, `plot_prediction.py` | `results/real_data/pred_*`, `results/revision/q17_*.json` |
| Tables 9 and 10 | `q02_batch_lat_qpo.py`, `q05_stage2_list.py`, `stage2_run.sh` | `results/sample/` |
| Appendix E | `prediction_window_chance.py` | printed |
| Table F1 | `q09_masked_psd_null.py`, `q15_masked_e13.py` | `results/revision/q09.csv`, `q15_*.csv` |
| Table F2 | `q12_expected_r.py` | `results/revision/q12_*.csv` |
| Table F3 | `q13_ablation.py` (`run_q13.sh`) | `results/revision/q13_*_far.csv` |
| Table F4 | `q16_absorb_inject.py` | `results/revision/q16_inject.csv` |
| Calibration checks (Sections 4.2 and 4.3) | `q08_calibration_diagnostics.py`, `q11_censoring_far.py` | `results/revision/q08_*`, `q11_*` |

## Commands

### Simulation study (Table 1, Figs 1 and 2, Tables C1 and D1, Appendix A)

    python qpo_null_final.py --nproc 2 --out final
    python qpo_null_final.py --nproc 2 --no-power --no-marg --seed 999 --out rob_seed
    python qpo_null_final.py --nproc 2 --no-power --no-marg --years 12 --out rob_12yr
    python qpo_null_final.py --nproc 2 --no-power --no-marg --stretch 32 --out rob_stretch32
    python qpo_null_final.py --nproc 2 --no-power --no-marg --dt 7 --K 4000 --bank 2000 \
           --ncal 4000 --M 10000 --out rob_weekly
    python validate_components.py
    python validate_emp.py > validate_emp.log
    python qpo_null_final_emp.py --emp-truths 0.5 --null-gen tk  --no-power --no-marg --out emp05_tk
    python qpo_null_final_emp.py --emp-truths 0.5 --null-gen emp --null-sig 0.5 --no-power --no-marg --out emp05_emp
    python qpo_null_final_emp.py --emp-truths 1.0 --null-gen tk  --no-power --no-marg --out emp10_tk
    python qpo_null_final_emp.py --emp-truths 1.0 --null-gen emp --null-sig 1.0 --no-power --no-marg --out emp10_emp
    python plot_far_fig1.py ../results/simulations/final_far.csv final_far.png
    python plot_power_fig2.py ../results/simulations/final_power.csv --out final_power_v2

The main run takes about 25 min on 2 cores. `rob_seed3_far.csv` is an earlier run of the
main settings with the default seed of 19 Nov, kept as a third seed.

### PG 1553+113 and PKS 0521$-$36 (Tables 3, 4, 6, 7, 8; Figs 3 to 5)

    for v in "fixed $PGF" "free $PGV"; do set -- $v
      for q in flux logflux; do
        python analyse_lat_qpo_emp.py $2 --quantity $q --bank 50000 --ncal 50000 \
          --label "PG 1553+113, monthly, $1 index, $q" --out pg1553_$1_${q}_emp > pg1553_$1_${q}_emp.log
      done; done
    for v in "fixed $PKF" "free $PKV"; do set -- $v
      for q in flux logflux; do
        python analyse_lat_qpo_emp.py $2 --upper-limits gap --quantity $q --bank 20000 --ncal 20000 \
          --label "PKS 0521-36, monthly, $1 index, $q" --out pks0521_$1_${q}_emp > pks0521_$1_${q}_emp.log
      done; done
    python analyse_lat_qpo.py $PGF --quantity flux --bank 50000 --ncal 50000 --out pg1553_fixed_flux
    for v in "$PGF flux" "$PGF logflux" "$PGV flux" "$PGV logflux"; do set -- $v
      python psd_fit_without_peak.py $1 --period 2.12 --quantity $2
    done > peakmask.log
    for v in "fixed $PGF" "free $PGV"; do set -- $v
      for q in flux logflux; do
        python predictive_period_test_emp.py $2 --period 2.18 --cutoff_mjd 57222.65 --quantity $q --mnull 50000 \
          --out pred_pg1553_$1_${q}_emp > pred_pg1553_$1_${q}_emp.log
      done; done
    for v in "1p1yr 1.1 59304" "268d 0.7337 60187" "295d 0.8077 60187" "806d 2.2067 60187"; do set -- $v
      for q in flux logflux; do
        python predictive_period_test_emp.py $PKF --upper-limits gap --period $2 --cutoff_mjd $3 \
          --quantity $q --mnull 20000 --out pred_pks0521_$1_${q}_emp
      done; done
    python plot_lc_periodogram.py ../results/figure_data/pg1553_fixed_flux_emp_plot.npz       # Fig 3
    python plot_prediction.py ../results/figure_data/pred_pg1553_fixed_flux_emp_plot.npz      # Fig 4
    python plot_lc_periodogram.py ../results/figure_data/pks0521_fixed_logflux_emp_plot.npz   # Fig 5

The PKS 0521$-$36 logflux result files are named `pred_pks0521_<period>_logflux_emp` in
`results/real_data/`.

### Revision runs (Tables 2, 5, F1 to F4)

These expect the light curves under short names in `scripts/`:

    cp $PGF pg1553_fixed_monthly.csv; cp $PKF pks0521_fixed_monthly.csv
    cp ../data/lcr/pg1553_free_monthly.csv .
    python q08_calibration_diagnostics.py --nproc 2 --out q08_grid3
    python q08_calibration_diagnostics.py --nproc 2 --pl-max 4 --ah-max 4 --out q08_grid4
    python q08_calibration_diagnostics.py --nproc 2 --taper hann --out q08_hann
    python q08_calibration_diagnostics.py --nproc 2 --taper endmatch --out q08_endmatch
    python q08_calibration_diagnostics.py --nproc 2 --dt 30 --years 18.25 --out q08_dt30
    python q08_calibration_diagnostics.py --nproc 2 --truths B3 --seed 11 --out q08_b3s11
    python q08_calibration_diagnostics.py --nproc 2 --truths B3 --seed 22 --out q08_b3s22
    python q09_masked_psd_null.py --nproc 2
    python q10_pipeline_far.py pg1553_fixed_monthly.csv --label pg1553_b20k --bank 20000 --nproc 2
    python q10_pipeline_far.py pks0521_fixed_monthly.csv --label pks0521 --upper-limits gap --nproc 2
    python q10_pipeline_far.py pg1553_fixed_monthly.csv --label pg1553 --nproc 2
    bash run_q13.sh
    python q11_censoring_far.py pks0521_fixed_monthly.csv --label pks0521_ul10_K2000 --upper-limits gap \
        --ul-frac 0.10 --K 2000 --bank 1000 --ncal 2000 --nproc 2
    bash run_q14.sh
    python q14_make_table.py
    python q15_masked_e13.py --generator tk  --nproc 2 --out q15_tk
    python q15_masked_e13.py --generator e13 --nproc 2 --out q15_e13
    python q12_expected_r.py pks0521_fixed_monthly.csv --quantity logflux
    python q12_expected_r.py pks0521_fixed_monthly.csv --quantity flux
    python q16_absorb_inject.py --generator e13 --K 3000 --nproc 2 --out q16_inject
    bash run_q17.sh

`q10_pipeline_far.py` also takes `--quantity logflux`; the `q10_pg1553_ln*` and
`*_K16k` files in `results/revision/` come from that option and from `--K 16000`.

### Blazar sample (Tables 9 and 10)

`q02_batch_lat_qpo.py` collects the monthly light curves from the folders given with
`--dirs`; the copies used are in `data/sample_lcr/`. Stage 1 (4000 null and 8000
calibration simulations per shape; several hours on 8 cores per run):

    python q02_batch_lat_qpo.py --script ./analyse_lat_qpo.py --dirs <folders> --cadence monthly \
        --quantity flux --bank 4000 --ncal 8000 --nproc 8
    python q02_batch_lat_qpo.py --script ./analyse_lat_qpo.py --dirs <folders> --cadence monthly \
        --quantity logflux --bank 4000 --ncal 8000 --nproc 8
    python q02_batch_lat_qpo.py --script ./analyse_lat_qpo_emp.py --dirs <folders> --outdir qpo_batch_emp \
        --cadence monthly --quantity flux --bank 4000 --ncal 8000 --nproc 8
    python q05_stage2_list.py          # sources with p < 0.01 -> stage2_list.txt, stage2_run.sh
    bash stage2_run.sh                 # E13, 10 000 / 50 000

The stage-1 E13 batch was run with the 25 Nov version of `analyse_lat_qpo_emp.py`. The
version here differs only in saving the figure data to `<out>_plot.npz`; rerunning the
real-data cases with it gave the same p-values in every log.

### Appendix E

    python prediction_window_chance.py

## Licence

MIT (see `LICENSE`). The LCR light curves in `data/` are public Fermi-LAT data products
(https://fermi.gsfc.nasa.gov/ssc/data/access/lat/LightCurveRepository/).
