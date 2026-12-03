#!/usr/bin/env python3
"""
q02_batch_lat_qpo.py

Follow-up idea 3: run analyse_lat_qpo.py (the procedure of the QPO
null-model paper, unchanged) on every LCR light curve already on disk
for the FSRQ and BL Lac samples, and summarise how many sources reach
'3 sigma' under each null procedure. Nothing is downloaded.

Why: real blazars are not expected to be mostly periodic. If pl_fit
gives many more 3-sigma periods than bpl_avg on real data, that is the
real-data counterpart of the paper's false-alarm result. The sample is
split by GeV flare duty cycle (s03), because flares are what bend the
periodogram away from a simple power law.

Steps per source:
  1. Read lcr_raw/<4FGL>_<cadence>_fixed.json (same parser as s03).
     Bins with fit_convergence != 0 are dropped (missing bins).
     Upper-limit bins are dropped too (analyse_lat_qpo --upper-limits
     gap); sources with more than --max-ul of their bins as upper
     limits are skipped, because gaps that track low flux bias the test.
  2. Write a CSV in LCR format to <outdir>/csv/.
  3. Run analyse_lat_qpo.py on it (skipped if its JSON already exists,
     so the batch can be stopped and restarted).
  4. Collect the JSON results.

Outputs (in <outdir>):
  csv/<4FGL>.csv, runs/<4FGL>.json/.png/.log    per source
  qpo_batch_summary.csv                           one row per source
  qpo_batch_pvalues.pdf/.png                      p(pl_fit) vs p(bpl_avg)

Usage:
  python q02_batch_lat_qpo.py --script ./analyse_lat_qpo.py \
      --dirs ~/xposat/fermi_lat_work ~/xposat/fermi_lat_bllac
  options: --cadence monthly --quantity flux --max-ul 0.1
           --bank 4000 --ncal 8000 --nproc 0 --only J1512.8-0906
           --summary-only   (collect existing JSONs, run nothing)

Requires: numpy, pandas, scipy, matplotlib (and what analyse_lat_qpo.py needs)
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MET0_MJD = 51910.0
P3 = 0.0027
METHODS = ["pl_fit", "pl_cal", "bpl_fit", "bpl_cal", "bpl_avg", "bpl_sup"]
FK = "Photon Flux [0.1-100 GeV](photons cm-2 s-1)"
EK = "Photon Flux Error(photons cm-2 s-1)"
plt.rcParams.update({"font.size": 17, "axes.labelsize": 19,
                     "xtick.labelsize": 16, "ytick.labelsize": 16,
                     "legend.fontsize": 14, "axes.grid": False})


def load_lcr(fn):
    """Per-bin arrays from an LCR JSON: t (MET), status, flux, err, ul, ts."""
    with open(fn) as f:
        js = json.load(f)
    t = np.array([x[0] for x in js["ts"]], float)
    tsv = np.array([x[1] for x in js["ts"]], float)
    conv = {x[0]: x[1] for x in js.get("fit_convergence", [])}
    fl = {x[0]: x[1] for x in js.get("flux", [])}
    fe = {x[0]: (x[1], x[2]) for x in js.get("flux_error", [])}
    ul = {x[0]: x[1] for x in js.get("flux_upper_limits", [])}
    ratios = [fe[k][1] / fl[k] for k in fl if k in fe and fl[k] > 0]
    bounds = np.median(ratios) > 1.0 if ratios else True
    n = len(t)
    status = np.empty(n, dtype="U4")
    flux, err, ulv = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for i, ti in enumerate(t):
        if conv.get(ti, 0) != 0:
            status[i] = "bad"
        elif ti in fl:
            status[i] = "det"
            flux[i] = fl[ti]
            lo, hi = fe.get(ti, (np.nan, np.nan))
            err[i] = 0.5 * (hi - lo) if bounds else 0.5 * (lo + hi)
        elif ti in ul:
            status[i] = "ul"
            ulv[i] = ul[ti]
        else:
            status[i] = "bad"
    status[(status == "det") & ~(err > 0)] = "bad"
    status[(status == "det") & ~(flux > 0)] = "bad"
    return t, status, flux, err, ulv, tsv


def write_csv(path, t, status, flux, err, ulv, tsv):
    """LCR-format CSV as read by analyse_lat_qpo.read_lcr. Bad bins are
    left out; upper-limit rows carry a non-numeric error ('-')."""
    rows = []
    for i in range(len(t)):
        if status[i] == "bad":
            continue
        mjd = MET0_MJD + t[i] / 86400.0
        if status[i] == "det":
            f, e = f"{flux[i]:.6e}", f"{err[i]:.6e}"
        else:
            f, e = f"< {ulv[i]:.6e}", "-"
        rows.append({"Julian Date": f"{mjd + 2400000.5:.5f}", "MET": f"{t[i]:.1f}",
                     "Date(UTC)": f"MJD {mjd:.2f}", "TS": f"{tsv[i]:.2f}", FK: f, EK: e})
    pd.DataFrame(rows).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, help="path to analyse_lat_qpo.py")
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--cadence", default="monthly", choices=["monthly", "weekly"])
    ap.add_argument("--quantity", default="flux", choices=["flux", "logflux"])
    ap.add_argument("--max-ul", type=float, default=0.1, help="max fraction of UL bins")
    ap.add_argument("--min-bins", type=int, default=120)
    ap.add_argument("--bank", type=int, default=4000)
    ap.add_argument("--ncal", type=int, default=8000)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--only", default="")
    ap.add_argument("--outdir", default="qpo_batch")
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args()

    script = os.path.abspath(os.path.expanduser(a.script))
    if not a.summary_only and not os.path.exists(script):
        sys.exit(f"{script} not found")
    od = a.outdir + f"_{a.cadence}_{a.quantity}"
    os.makedirs(os.path.join(od, "csv"), exist_ok=True)
    os.makedirs(os.path.join(od, "runs"), exist_ok=True)

    info = {}
    for d in a.dirs:
        d = os.path.expanduser(d)
        fs = os.path.join(d, "flare_summary.csv")
        sm = os.path.join(d, "analysis_sample.csv")
        dsrc = pd.read_csv(fs, keep_default_na=False) if os.path.exists(fs) else None
        if dsrc is None or not os.path.exists(sm):
            print(f"{d}: flare_summary.csv or analysis_sample.csv missing, skipped")
            continue
        typ = "BLL" if "bllac" in os.path.basename(os.path.normpath(d)) else "FSRQ"
        for r in dsrc.itertuples():
            if r.FGL4 in info:
                if typ == "BLL":          # BL Lac folder decides the type
                    info[r.FGL4]["type"] = "BLL"
                continue
            if typ == "FSRQ" and str(r.group) == "comparison":
                typ_r = "comparison"
            else:
                typ_r = typ
            info[r.FGL4] = dict(ASSOC=str(r.ASSOC), type=typ_r, group=str(r.group),
                                duty=float(r.duty_time),
                                json=os.path.join(d, "lcr_raw", f"{r.FGL4}_{a.cadence}_fixed.json"))
    if a.only:
        info = {k: v for k, v in info.items() if k == a.only}
    print(f"{len(info)} sources listed; cadence {a.cadence}; quantity {a.quantity}")

    rows, t0 = [], time.time()
    for k, (short, v) in enumerate(sorted(info.items(), key=lambda x: x[1]["ASSOC"]), 1):
        row = dict(FGL4=short, ASSOC=v["ASSOC"], type=v["type"], group=v["group"],
                   duty=v["duty"], status="")
        if not os.path.exists(v["json"]):
            row["status"] = "no LCR file"
            rows.append(row)
            continue
        t, st, fl, er, ul, tsv = load_lcr(v["json"])
        good = st != "bad"
        n_ul, n_det = int((st == "ul").sum()), int((st == "det").sum())
        row.update(n_det=n_det, n_ul=n_ul, n_bad=int((~good).sum()))
        if n_ul > a.max_ul * good.sum():
            row["status"] = f"skipped: UL fraction {n_ul / good.sum():.2f}"
            rows.append(row)
            continue
        if n_det < a.min_bins:
            row["status"] = f"skipped: {n_det} detections"
            rows.append(row)
            continue
        det = (st == "det") & np.isfinite(fl) & np.isfinite(er)
        if a.quantity == "logflux":
            n_nonpos = int(np.sum(det & ~(fl > 0)))
            if n_nonpos:
                row["status"] = f"skipped: {n_nonpos} detected bins with flux <= 0 (logflux)"
                rows.append(row)
                continue
            qv, qe = np.log(fl[det]), er[det] / fl[det]
        else:
            qv, qe = fl[det], er[det]
        wf = float(np.mean(qe ** 2) / np.var(qv))
        row["white_fraction_pre"] = wf
        if wf >= 1.0:
            # analyse_lat_qpo uses sqrt(1 - white_fraction): no red-noise variance left
            row["status"] = f"skipped: measurement noise {100 * wf:.0f}% of variance ({a.quantity})"
            rows.append(row)
            continue
        csvp = os.path.join(od, "csv", f"{short}.csv")
        base = os.path.join(od, "runs", short)
        write_csv(csvp, t, st, fl, er, ul, tsv)
        if not os.path.exists(base + ".json") and not a.summary_only:
            cmd = [sys.executable, script, csvp, "--quantity", a.quantity,
                   "--upper-limits", "gap", "--bank", str(a.bank), "--ncal", str(a.ncal),
                   "--nproc", str(a.nproc), "--label", v["ASSOC"], "--out", base]
            t1 = time.time()
            env = dict(os.environ)
            for ev in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                      "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
                env[ev] = "1"      # one BLAS thread per worker: avoids fork deadlocks
            with open(base + ".log", "w") as lg:
                rc = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, env=env).returncode
            if rc != 0:
                row["status"] = f"analyse_lat_qpo failed (see {base}.log)"
                rows.append(row)
                print(f"{k:3d} {v['ASSOC']:<24s} FAILED", flush=True)
                continue
            dt_run = time.time() - t1
        else:
            dt_run = 0.0
        if not os.path.exists(base + ".json"):
            row["status"] = "no result"
            rows.append(row)
            continue
        js = json.load(open(base + ".json"))
        row.update(status="ok", white_fraction=js["white_fraction"],
                   best_pl=js["best_pl"], best_overall=js["best_overall"],
                   dlogL_bpl_minus_pl=js["dlogL_bpl_minus_pl"], p_floor=js["p_floor"])
        for m in METHODS:
            row[f"p_{m}"] = js["results"][m]["p"]
            row[f"P_{m}_yr"] = js["results"][m]["period_yr"]
        rows.append(row)
        print(f"{k:3d} {v['ASSOC']:<24s} {row['best_overall']:<28s} "
              f"pl_fit {row['p_pl_fit']:.1e}  bpl_avg {row['p_bpl_avg']:.1e}  "
              f"P {row['P_pl_fit_yr']:.2f} yr  ({dt_run:.0f} s, total {time.time() - t0:.0f} s)",
              flush=True)

    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(od, "qpo_batch_summary.csv"), index=False)
    ok = D[D["status"] == "ok"].copy()
    print(f"\nStatus: " + ", ".join(f"{s}: {c}" for s, c in D["status"].value_counts().items()))
    n = len(ok)
    if n == 0:
        return
    print(f"\n{n} light curves analysed. Chance expectation at 3 sigma: {P3 * n:.2f}")
    print(f"Bending shape chosen as best: {ok['best_overall'].str.startswith('BPL').sum()} of {n}")
    print(f"{'procedure':<10s} {'p<0.0027':>9s} {'p<0.0455':>9s}")
    for m in METHODS:
        c = ok[f"p_{m}"]
        print(f"{m:<10s} {(c < P3).sum():9d} {(c < 0.0455).sum():9d}")
    med = ok["duty"].median()
    print(f"\nSplit by duty cycle (median {100 * med:.1f}%): counts at 3 sigma")
    for lab, m in (("duty above median", ok["duty"] > med),
                   ("duty at/below median", ok["duty"] <= med)):
        s = ok[m]
        print(f"  {lab:<22s} N {len(s):3d}  " +
              "  ".join(f"{mm} {(s[f'p_{mm}'] < P3).sum()}" for mm in METHODS))
    for typ in ("FSRQ", "BLL", "comparison"):
        s = ok[ok["type"] == typ]
        if len(s) == 0:
            continue
        print(f"  {typ:<22s} N {len(s):3d}  " +
              "  ".join(f"{mm} {(s[f'p_{mm}'] < P3).sum()}" for mm in METHODS))
    hit = ok[(ok["p_pl_fit"] < P3) | (ok["p_bpl_avg"] < P3)]
    if len(hit):
        print("\nSources at 3 sigma with pl_fit or bpl_avg:")
        print(hit[["ASSOC", "type", "duty", "best_overall", "P_pl_fit_yr", "p_pl_fit",
                   "p_bpl_fit", "p_bpl_avg", "p_bpl_sup"]].to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 7))
    lo = float(ok["p_floor"].min()) / 2
    for typ, col, mk in (("FSRQ", "tab:red", "D"), ("BLL", "tab:blue", "o"),
                         ("comparison", "tab:gray", "s")):
        s = ok[ok["type"] == typ]
        if len(s) == 0:
            continue
        ax.scatter(np.maximum(s["p_pl_fit"], lo), np.maximum(s["p_bpl_avg"], lo), c=col,
                   marker=mk, s=50, edgecolor="k", lw=0.4, label=f"{typ} ({len(s)})")
    ax.plot([lo, 1], [lo, 1], color="0.5", lw=1)
    ax.axvline(P3, color="0.6", ls=":")
    ax.axhline(P3, color="0.6", ls=":")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("p (power law, best fit)")
    ax.set_ylabel("p (bending PL, calibrated, averaged)")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(od, f"qpo_batch_pvalues.{ext}"), dpi=200)
    print(f"\nWrote {od}/qpo_batch_summary.csv and qpo_batch_pvalues.*")


if __name__ == "__main__":
    main()
