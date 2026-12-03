#!/usr/bin/env python3
"""
q05_stage2_list.py

Stage 2 of the QPO sample run: pick the sources that reach p < --pcut under
any null in any of the stage-1 batch runs (Gaussian flux, Gaussian logflux,
E13 flux), and write a shell script that reruns them with the E13 generator
at larger simulation counts (default bank 10,000, ncal 50,000).

Stage 2 uses q02_batch_lat_qpo.py with --only <4FGL> and a new --outdir, so
stage-1 results are not touched and finished stage-2 sources are skipped if
the script is restarted.

Usage (in ~/xposat/fermi_lat_bllac/qpo_project):
    python q05_stage2_list.py
    python q05_stage2_list.py --pcut 0.01 --runs qpo_batch_monthly_flux \
        qpo_batch_monthly_logflux qpo_batch_emp_monthly_flux
    bash stage2_run.sh > q02_emp_stage2.log 2>&1 &

Outputs:
    stage2_list.txt   one line per source: 4FGL, name, smallest p, null, run
    stage2_run.sh     the commands
"""

import argparse
import os
import sys

import pandas as pd

METHODS = ["pl_fit", "pl_cal", "bpl_fit", "bpl_cal", "bpl_avg", "bpl_sup"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+",
                    default=["qpo_batch_monthly_flux", "qpo_batch_monthly_logflux",
                             "qpo_batch_emp_monthly_flux"])
    ap.add_argument("--pcut", type=float, default=0.01)
    ap.add_argument("--script", default="./analyse_lat_qpo_emp.py")
    ap.add_argument("--dirs", nargs="+",
                    default=["/home/sikandar/xposat/fermi_lat_work",
                             "/home/sikandar/xposat/fermi_lat_bllac"])
    ap.add_argument("--bank", type=int, default=10000)
    ap.add_argument("--ncal", type=int, default=50000)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--outdir", default="qpo_batch_emp_s2")
    a = ap.parse_args()

    pick = {}
    for run in a.runs:
        f = os.path.join(run, "qpo_batch_summary.csv")
        if not os.path.exists(f):
            sys.exit(f"{f} not found. Stage-1 run unfinished, or rerun q02 with --summary-only "
                     f"to write it.")
        D = pd.read_csv(f)
        ok = D[D["status"] == "ok"]
        print(f"{run}: {len(ok)} analysed of {len(D)}")
        for r in ok.itertuples():
            ps = {m: getattr(r, f"p_{m}") for m in METHODS if hasattr(r, f"p_{m}")}
            m_min = min(ps, key=ps.get)
            if ps[m_min] < a.pcut:
                old = pick.get(r.FGL4)
                if old is None or ps[m_min] < old[1]:
                    pick[r.FGL4] = (r.ASSOC, ps[m_min], m_min, run)
                print(f"   {r.ASSOC:<24s} {m_min:<8s} p = {ps[m_min]:.1e}")

    if not pick:
        print(f"No source with p < {a.pcut}.")
        return
    with open("stage2_list.txt", "w") as fo:
        fo.write("# 4FGL  name  smallest_p  null  run\n")
        for k, (nm, p, m, run) in sorted(pick.items(), key=lambda x: x[1][1]):
            fo.write(f"{k}\t{nm}\t{p:.2e}\t{m}\t{run}\n")
    with open("stage2_run.sh", "w") as fo:
        fo.write("#!/bin/bash\nset -u\n")
        for k, (nm, p, m, run) in sorted(pick.items(), key=lambda x: x[1][1]):
            fo.write(f"echo '=== {nm} ({k}) ==='\n")
            fo.write(f"python -u q02_batch_lat_qpo.py --script {a.script} --dirs {' '.join(a.dirs)} "
                     f"--outdir {a.outdir} --cadence monthly --quantity flux "
                     f"--bank {a.bank} --ncal {a.ncal} --nproc {a.nproc} --only '{k}'\n")
        fo.write(f"echo '=== all ==='\npython -u q02_batch_lat_qpo.py --script {a.script} "
                 f"--dirs {' '.join(a.dirs)} --outdir {a.outdir} --cadence monthly --quantity flux "
                 f"--summary-only\n")
    print(f"\n{len(pick)} sources for stage 2 (bank {a.bank}, ncal {a.ncal}, E13). "
          f"Wrote stage2_list.txt and stage2_run.sh")


if __name__ == "__main__":
    main()
