#!/usr/bin/env python3
"""
plot_power_fig2.py

Redraw the detection-power figure (Fig. 2) from <out>_power.csv written by
qpo_null_final.py, without rerunning the simulations. Changes from the
original plot:
  - each panel carries a small label in its upper-left corner with the
    noise model and the injected period (e.g. "PL 1, 1.2 yr"); no titles;
  - the legend sits below the figure in five columns and uses the procedure
    names of the paper (PL-reg ... Known), as in Fig. 1, so it covers no data;
  - panel size reduced (3.3 x 2.7 in) so the fonts stay readable when the
    figure is printed at 0.9 of the text width.
Rows are injected periods, columns are noise models, in the order they
appear in the CSV (as in the original figure). No grid.

Usage:
    python plot_power_fig2.py final_power.csv
    python plot_power_fig2.py final_power.csv --out final_power_v2 --methods pl_reg pl_fit ...
Writes <out>.png and <out>.pdf.
"""

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METHODS = ["pl_reg", "pl_fit", "pl_cal", "bpl_fit", "bpl_marg", "bpl_cal", "bpl_avg",
           "bpl_sup", "oracle"]
LABELS = {"pl_reg": "PL-reg", "pl_fit": "PL-fit", "pl_cal": "PL-cal", "bpl_fit": "BPL-fit",
          "bpl_marg": "BPL-marg", "bpl_cal": "BPL-cal", "bpl_avg": "BPL-avg", "bpl_sup": "BPL-sup",
          "oracle": "Known"}          # procedure names as in the paper and Fig. 1
STY = {"pl_reg": ("s", "#d62728", "none"), "pl_fit": ("o", "#d62728", "#d62728"),
       "pl_cal": ("^", "#ff7f0e", "#ff7f0e"), "bpl_fit": ("D", "#2ca02c", "none"),
       "bpl_marg": ("v", "#17becf", "#17becf"), "bpl_cal": ("D", "#2ca02c", "#2ca02c"),
       "bpl_avg": ("P", "#9467bd", "#9467bd"), "bpl_sup": ("*", "#1f77b4", "#1f77b4"),
       "oracle": ("x", "0.3", "0.3")}


def short(name):
    """Panel label with the slope change in mathtext, e.g. BPL $0\\rightarrow2$."""
    import re
    return re.sub(r"(\d+(?:\.\d+)?)->(\d+(?:\.\d+)?)", r"$\1\\rightarrow\2$", name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default="final_power_v2")
    ap.add_argument("--methods", nargs="+", default=None, help="subset and order of procedures")
    ap.add_argument("--fontsize", type=float, default=14)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv)))
    if not rows:
        raise SystemExit(f"{a.csv}: empty")
    avail = [m for m in METHODS if f"{m}_3sig_%" in rows[0]]
    methods = [m for m in (a.methods or avail) if m in avail]
    truths = list(dict.fromkeys(r["true_noise"] for r in rows))
    periods = sorted({float(r["period_yr"]) for r in rows})

    plt.rcParams.update({"font.size": a.fontsize})
    fig, axes = plt.subplots(len(periods), len(truths), figsize=(3.3 * len(truths), 2.7 * len(periods) + 0.9),
                             sharex=True, sharey=True, squeeze=False)
    for ci, tr in enumerate(truths):
        for ri, per in enumerate(periods):
            ax = axes[ri, ci]
            sel = sorted([r for r in rows if r["true_noise"] == tr and float(r["period_yr"]) == per],
                         key=lambda r: float(r["amplitude"]))
            amps = [float(r["amplitude"]) for r in sel]
            for m in methods:
                mk, col, face = STY[m]
                ax.plot(amps, [float(r[f"{m}_3sig_%"]) for r in sel], marker=mk, color=col,
                        mfc=face, label=LABELS[m], lw=1, ms=6)
            ax.text(0.04, 0.95, f"{short(tr)}\nperiod {per:g} yr", transform=ax.transAxes,
                    ha="left", va="top", fontsize=a.fontsize - 3, linespacing=1.1)
    for ax in axes[-1]:
        ax.set_xlabel("Amplitude / noise rms")
    for ax in axes[:, 0]:
        ax.set_ylabel("Detected at $3\\sigma$ [%]")
    axes[0, 0].set_ylim(-4, 108)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=a.fontsize - 1,
               columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print(f"{len(truths)} noise models x {len(periods)} periods, {len(methods)} procedures; "
          f"wrote {a.out}.png and {a.out}.pdf")


if __name__ == "__main__":
    main()
