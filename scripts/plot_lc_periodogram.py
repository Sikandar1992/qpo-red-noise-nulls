#!/usr/bin/env python3
"""
plot_lc_periodogram.py

Figure of a LAT light curve and its Lomb-Scargle periodogram, with the mean
null power (dotted) and the uncalibrated global 3 sigma threshold (dashed)
of the best power law and the best overall shape. Reads the <out>_plot.npz
written by analyse_lat_qpo_emp.py; nothing is recomputed.

Usage: python plot_lc_periodogram.py pg1553_fixed_flux_emp_plot.npz [--out NAME]
Output: NAME.png and NAME.pdf (default: input name without _plot.npz)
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
    flux = str(d["quantity"]) == "flux"
    plt.rcParams.update({"font.size": 15, "axes.labelsize": 16, "legend.fontsize": 12,
                         "xtick.labelsize": 14, "ytick.labelsize": 14})
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.5))
    ax = axes[0]
    y, ye = d["q"], d["qe"]
    scale = 1e-7 if flux else 1.0
    ax.errorbar(d["year"], y / scale, yerr=ye / scale, fmt="o", ms=3.5, color="#1f77b4", lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel(r"$F$ [$10^{-7}$ cm$^{-2}$ s$^{-1}$]" if flux else r"$\ln F$")
    ax = axes[1]
    per = d["period_yr"]
    ax.plot(per, d["power"], color="k", lw=1.3, label="data")
    for role, col, lab in (("pl", "#d62728", "best power law"), ("best", "#2ca02c", "best overall")):
        mu = d[f"{role}_mu"]
        ax.plot(per, mu, color=col, lw=1, ls=":")
        ax.plot(per, mu * float(d[f"{role}_T3"]), color=col, lw=1.4, ls="--",
                label=rf"{lab} ({shape_label(d[f'{role}_shape'])}): global $3\sigma$")
    ax.set_xscale("log")
    ticks = [t for t in (0.5, 1, 2, 3, 5, 10) if per.min() * 0.99 <= t <= per.max() * 1.01]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Period [yr]")
    ax.set_ylabel("Lomb–Scargle power")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print(f"wrote {out}.png, {out}.pdf")


if __name__ == "__main__":
    main()
