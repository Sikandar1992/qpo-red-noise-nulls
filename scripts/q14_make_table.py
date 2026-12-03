#!/usr/bin/env python3
"""Builds the LaTeX body of Table 5 (tab:pgcal) from the four q14 summaries,
using the observed p-values of the paper (50 000-simulation bank).
Usage: python q14_make_table.py  -> q14_table5.tex"""
import json

LCS = [("fixed_flux", "fixed, flux"), ("free_flux", "free, flux"),
       ("fixed_ln", "fixed, ln flux"), ("free_ln", "free, ln flux")]
SHAPES = [("PL 1", "PL 1"), ("PL 1.2", "PL 1.2"), ("PL 1.4", "PL 1.4"), ("PL 1.5", "PL 1.5"),
          ("BPL 0.5->2, bend 3 yr", r"BPL 0.5$\to$2, bend 3~yr"),
          ("BPL 0->1.5, bend 10 yr", r"BPL 0$\to$1.5, bend 10~yr")]
S = {k: json.load(open(f"q14_{k}_summary.json")) for k, _ in LCS}


def cell(sig, n):
    return f"{sig:.2f}" + ("$^{*}$" if n < 10 else "")


lines = []
for key, lab in SHAPES:
    v = []
    for k, _ in LCS:
        sa, sp, na, npl = S[k][f"table5_paper_{key}"]
        v += [cell(sa, na), cell(sp, npl)]
    lines.append(f"{lab} & " + " & ".join(v) + r" \\")
lines.append(r"\midrule")
for m, lab in (("weighted", "Likelihood-weighted, allowed shapes"), ("sup", "Most cautious allowed shape")):
    v = []
    for k, _ in LCS:
        v += [f"{S[k][f'avg_paper_{m}_sig']:.2f}", f"{S[k][f'plfit_paper_{m}_sig']:.2f}"]
    lines.append(f"{lab} & " + " & ".join(v) + r" \\")
open("q14_table5.tex", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
for k, _ in LCS:
    s = S[k]
    print(k, "n_allowed", s["n_allowed"], "own p", round(s["p_obs_plfit"], 5), round(s["p_obs_avg"], 5),
          "own weighted/sup avg", round(s["avg_own_weighted_sig"], 2), round(s["avg_own_sup_sig"], 2))
