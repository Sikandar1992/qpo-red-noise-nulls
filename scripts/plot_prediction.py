#!/usr/bin/env python3
"""
plot_prediction.py

Figure of the out-of-sample test of a published period: top, the
standardised light curve with the cycle whose phase is fitted to the bins
before the cutoff; bottom, the distribution of the correlation r under the
best power law, the best shape and the most cautious allowed shape, with the
observed r. Reads the <out>_plot.npz written by
predictive_period_test_emp.py; nothing is recomputed.

Usage: python plot_prediction.py pred_pg1553_fixed_flux_emp_plot.npz [--out NAME]
Output: NAME.png and NAME.pdf
Requires: numpy, matplotlib
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def shape_label(c):
    a_lo, a_hi, pb = (float(v) for v in c)
    if a_lo == a_hi:
        return rf"PL ${a_hi:g}$"
    return rf"BPL ${a_lo:g}\rightarrow{a_hi:g}$, bend ${pb:g}$ yr"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = np.load(a.npz)
    out = a.out or a.npz.replace("_plot.npz", "")
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "legend.fontsize": 12,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.5))
    ax = axes[0]
    for sel, col, lab in ((d["train"], "#1f77b4", "before the cutoff (sets the phase)"),
                          (d["test"], "#d62728", "after the cutoff (test)")):
        ax.errorbar(d["year"][sel], d["x"][sel], yerr=d["xerr"][sel], fmt="o", ms=3.5,
                    color=col, lw=0.7, label=lab)
    ax.plot(d["model_year"], d["model"], color="k", lw=1.1,
            label=rf"${float(d['period']):g}$ yr cycle, phase from data before the cutoff")
    ax.axvline(float(d["cutoff_year"]), color="0.4", ls="--", lw=1)
    ax.set_xlabel("Year")
    ax.set_ylabel(r"standardised $F$" if str(d["quantity"]) == "flux" else r"standardised $\ln F$")
    ax.legend(loc="upper left", frameon=False)
    ax = axes[1]
    for role, col, lab in (("pl", "#d62728", "best power law"), ("best", "#2ca02c", "best shape"),
                           ("cautious", "0.4", "most cautious")):
        ax.hist(d[f"r_{role}"], bins=60, histtype="step", density=True, color=col, lw=1.4,
                label=f"{lab}: {shape_label(d[f'shape_{role}'])}")
    r_obs = float(d["r_obs"])
    ax.axvline(r_obs, color="k", lw=1.6, label=rf"observed $r = {r_obs:.2f}$")
    ax.set_xlabel(r"Correlation $r$ between post-cutoff data and predicted cycle")
    ax.set_ylabel(r"Density of $r$ under the null")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print(f"wrote {out}.png, {out}.pdf")


if __name__ == "__main__":
    main()
