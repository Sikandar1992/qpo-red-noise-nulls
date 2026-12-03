#!/usr/bin/env python3
"""Redraw Fig. 1 (false-alarm rates at 3 sigma) from final_far.csv.

Usage:  python3 plot_far_fig1.py final_far.csv final_far.png
Zero counts are drawn as downward triangles at 100/n_lc per cent
(the value one false alarm would give).
"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else "final_far.csv"
out = sys.argv[2] if len(sys.argv) > 2 else "final_far.png"

df = pd.read_csv(csv)

nulls = [("pl_reg", "PL-reg"), ("pl_fit", "PL-fit"), ("pl_cal", "PL-cal"),
         ("bpl_fit", "BPL-fit"), ("bpl_marg", "BPL-marg"), ("bpl_cal", "BPL-cal"),
         ("bpl_avg", "BPL-avg"), ("bpl_sup", "BPL-sup"), ("oracle", "Known")]
markers = ["o", "s", "D", "^", "v", "P", "*", "X", "h"]
colors = plt.cm.tab10(np.arange(len(nulls)))

plt.rcParams.update({"font.size": 15, "axes.labelsize": 17,
                     "xtick.labelsize": 13, "ytick.labelsize": 14,
                     "legend.fontsize": 13})

x = np.arange(len(df))
width = 0.8 / len(nulls)
fig, ax = plt.subplots(figsize=(16, 6))

for k, ((key, label), m, c) in enumerate(zip(nulls, markers, colors)):
    xs = x - 0.4 + width * (k + 0.5)
    val = df[f"{key}_3sig_%"].to_numpy(float)
    err = df[f"{key}_3sig_err_%"].to_numpy(float)
    floor = 100.0 / df["n_lc"].to_numpy(float)
    pos = val > 0
    ms = 11 if m == "*" else 7
    ax.errorbar(xs[pos], val[pos], yerr=err[pos], fmt=m, color=c, ms=ms,
                capsize=2, lw=1, label=label)
    ax.plot(xs[~pos], floor[~pos], "v", color=c, ms=7, mfc="none", mew=1.5)

ax.axhline(0.27, ls="--", color="k", lw=1.2)
ax.set_yscale("log")
ax.set_ylabel(r"False alarms at $3\sigma$ (%)")
ax.set_xticks(x)
labels = [t.replace("->", r"$\rightarrow$").replace(", bend", "\nbend")
          .replace(", lognormal", "\nlognormal").replace(", +", "\n+")
          for t in df["true_noise"]]
ax.set_xticklabels(labels, fontsize=12)
ax.set_xlim(-0.6, len(df) - 0.4)
for xi in x[:-1]:
    ax.axvline(xi + 0.5, color="0.85", lw=0.8, zorder=0)
ax.legend(ncol=9, loc="lower center", bbox_to_anchor=(0.5, 1.0),
          frameon=False, handletextpad=0.2, columnspacing=1.0)
fig.tight_layout()
fig.savefig(out, dpi=200, bbox_inches="tight")

i = [k for k, _ in nulls].index("bpl_avg")
print(f"wrote {out}; BPL-avg 3sig range: "
      f"{df['bpl_avg_3sig_%'].min():.2f} to {df['bpl_avg_3sig_%'].max():.2f} %")
