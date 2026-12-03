#!/usr/bin/env python3
"""
analyse_lat_qpo.py

Apply the QPO significance procedure from qpo_null_final.py to a real
Fermi-LAT Light Curve Repository CSV (monthly bins).

What it does
  1. Reads the CSV (MET, flux, flux error). Missing bins are kept as
     gaps; upper-limit bins (non-numeric error) stop the run, because
     they are not handled.
  2. Analyses flux or log flux (--quantity).
  3. Every simulated light curve copies the real data: same length,
     same missing bins, and per-bin Gaussian measurement noise from the
     reported errors. The red-noise part carries the remaining
     variance. So the measurement-noise floor is part of every null.
     With --upper-limits gap, upper-limit bins become missing bins.
  4. Fits a grid of 151 PSD shapes (31 power laws, 120 bending power
     laws) by Whittle likelihood against simulated mean periodograms.
     For this fit only, the missing bin is filled by linear
     interpolation, identically in data and simulations.
  5. Statistic: T = max over trial periods (0.5 yr to length/3) of
     Lomb-Scargle power / null mean power. Trials-corrected.
  6. Reports p-values for:
       pl_fit   power-law null, best fit (what most papers do)
       bpl_fit  bending-power-law null, best fit
       pl_cal   pl_fit calibrated for the fit step (double bootstrap)
       bpl_cal  bpl_fit calibrated at the best-fit shape
       bpl_avg  bpl_fit calibrated, averaged over shapes the fit allows
                (the recommended procedure)
       bpl_sup  least favourable shape in the confidence set
  7. Plots the light curve and the periodogram with plug-in global
     3 sigma thresholds.

Sigma is the two-sided Gaussian equivalent: p = 0.0027 -> 3 sigma.
The smallest reachable calibrated p-value is 1/(ncal+1).

Requires: numpy, scipy, matplotlib.

Example:
  python analyse_lat_qpo.py lc.csv --quantity flux --out pg1553_flux
"""

import argparse
import csv
import json
import time
from multiprocessing import Pool, cpu_count

import numpy as np
from scipy.stats import norm

YEAR = 365.25
PL_CELLS = [(round(b, 2), round(b, 2), 1.0) for b in np.arange(0.0, 3.01, 0.1)]
BPL_CELLS = [(al, ah, pb)
             for al in (0.0, 0.5, 1.0, 1.5)
             for ah in (1.5, 2.0, 2.5, 3.0) if ah - al >= 0.5
             for pb in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)]
CELLS = PL_CELLS + BPL_CELLS
N_PL = len(PL_CELLS)
G = {}


def cell_name(c):
    return f"PL {c[1]:g}" if c[0] == c[1] else f"BPL {c[0]:g}->{c[1]:g}, bend {c[2]:g} yr"


def sigma(p):
    return float(norm.isf(p / 2.0))


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def read_lcr(path, ul_mode="stop"):
    rows = list(csv.DictReader(open(path)))
    fk = [k for k in rows[0] if k.startswith("Photon Flux [")][0]
    ek = [k for k in rows[0] if k.startswith("Photon Flux Error")][0]
    met, fl, er, ts = [], [], [], []
    for r in rows:
        try:
            e = float(r[ek])
            f = float(r[fk])
        except ValueError:
            if ul_mode == "gap":
                print(f"upper limit at {r['Date(UTC)']} ({r[fk]}): treated as a missing bin")
                continue
            raise SystemExit(f"Upper limit or non-numeric flux at {r['Date(UTC)']}: rerun with "
                             "--upper-limits gap to treat upper-limit bins as missing.")
        met.append(float(r["MET"]))
        fl.append(f)
        er.append(e)
        ts.append(float(r["TS"]))
    return np.array(met) / 86400.0, np.array(fl), np.array(er), np.array(ts)


def simulate(rng, psd, m, chunk=2000):
    """Light curves matching the data: red noise on the full even grid,
    plus per-bin measurement noise, gaps removed, standardised."""
    c = G["cfg"]
    n, dt, stretch = c["n_grid"], c["dt"], c["stretch"]
    L = int(stretch * n)
    L += L % 2
    f = np.fft.rfftfreq(L, d=dt)[1:]
    amp = np.sqrt(0.5 * psd(f))
    start = (L - n) // 2
    out = np.empty((m, c["present"].sum()))
    done = 0
    while done < m:
        k = min(chunk, m - done)
        spec = np.zeros((k, f.size + 1), dtype=complex)
        spec[:, 1:] = rng.standard_normal((k, f.size)) * amp + 1j * rng.standard_normal((k, f.size)) * amp
        spec[:, -1] = spec[:, -1].real
        red = standardise(np.fft.irfft(spec, n=L, axis=1)[:, start:start + n])[:, c["present"]]
        red = standardise(red)
        x = np.sqrt(1.0 - c["wfrac"]) * red + rng.standard_normal(red.shape) * c["err_std"]
        out[done:done + k] = standardise(x)
        done += k
    return out


def build_ls(t, freqs):
    w = 2.0 * np.pi * freqs[:, None]
    tau = np.arctan2(np.sin(2 * w * t).sum(axis=1),
                     np.cos(2 * w * t).sum(axis=1)) / (2.0 * w[:, 0])
    arg = w * (t[None, :] - tau[:, None])
    C, S = np.cos(arg), np.sin(arg)
    return C, S, (C ** 2).sum(axis=1), (S ** 2).sum(axis=1)


def ls_power(X):
    C, S, CC, SS = G["ls"]
    return 0.5 * ((X @ C.T) ** 2 / CC + (X @ S.T) ** 2 / SS)


def fft_periodogram(X):
    """Gap-filled (linear interpolation) periodogram for the PSD fit."""
    c = G["cfg"]
    idx = c["idx"]
    full = np.arange(c["n_grid"])
    if idx.size < full.size:
        Xf = np.empty((X.shape[0], full.size))
        for i in range(X.shape[0]):
            Xf[i] = np.interp(full, idx, X[i])
    else:
        Xf = X
    Xf = Xf - Xf.mean(axis=1, keepdims=True)
    n = full.size
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    return (np.abs(np.fft.rfft(Xf, axis=1)) ** 2)[:, 1:hi]


def whittle(I):
    S = G["S"]
    A = I @ (1.0 / S).T / I.shape[1]
    return -np.log(S).sum(axis=1)[None, :] - I.shape[1] * np.log(A)


def plug_in(Pobs, cell):
    mb = G["T"].shape[1]
    p = np.empty(Pobs.shape[0])
    j_out = np.empty(Pobs.shape[0], dtype=int)
    for c in np.unique(cell):
        idx = np.where(cell == c)[0]
        Z = Pobs[idx] / G["MU"][c]
        j = Z.argmax(axis=1)
        T = Z[np.arange(idx.size), j]
        p[idx] = (mb - np.searchsorted(G["T"][c], T, side="left") + 1.0) / (mb + 1.0)
        j_out[idx] = j
    return p, j_out


def w_bank(job):
    cells, mb, seed = job
    rng = np.random.default_rng(seed)
    bank_mu, bank_T, bank_S = [], [], []
    for cell in cells:
        X = simulate(rng, psd_shape(*cell), mb)
        P = ls_power(X)
        mu = P.mean(axis=0)
        bank_mu.append(mu)
        bank_T.append(np.sort((P / mu).max(axis=1)))
        bank_S.append(fft_periodogram(X).mean(axis=0))
    return np.array(bank_mu), np.array(bank_T), np.array(bank_S)


def w_calib(job):
    idxs, ncal, seed = job
    rng = np.random.default_rng(seed)
    o_pl, o_bpl = [], []
    for ci in idxs:
        X = simulate(rng, psd_shape(*CELLS[ci]), ncal)
        Pobs = ls_power(X)
        logL = whittle(fft_periodogram(X))
        o_bpl.append(np.sort(plug_in(Pobs, logL.argmax(axis=1))[0]))
        o_pl.append(np.sort(plug_in(Pobs, logL[:, :N_PL].argmax(axis=1))[0]) if ci < N_PL else None)
    return idxs, o_pl, o_bpl


def cal_p(cal_c, p):
    return (np.searchsorted(cal_c, p, side="right") + 1.0) / (cal_c.size + 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--quantity", choices=["flux", "logflux"], default="flux")
    ap.add_argument("--upper-limits", choices=["stop", "gap"], default="stop",
                    help="gap: treat upper-limit bins as missing bins (biased if there are many)")
    ap.add_argument("--bank", type=int, default=4000)
    ap.add_argument("--ncal", type=int, default=8000)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--delta", type=float, default=8.0)
    ap.add_argument("--pmin", type=float, default=0.5)
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--oversample", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--out", type=str, default="lat_qpo")
    a = ap.parse_args()

    t_day, flux, err, ts = read_lcr(a.csv, a.upper_limits)
    dt = float(np.median(np.diff(t_day)))
    idx = np.round((t_day - t_day[0]) / dt).astype(int)
    n_grid = idx.max() + 1
    present = np.zeros(n_grid, dtype=bool)
    present[idx] = True
    if a.quantity == "flux":
        q, qe = flux, err
    else:
        q, qe = np.log(flux), err / flux
    sd = q.std()
    wfrac = float(np.mean(qe ** 2) / q.var())
    t = idx * dt
    Ttot = n_grid * dt
    freqs = np.arange(a.cycles / Ttot, 1.0 / (a.pmin * YEAR), 1.0 / (a.oversample * Ttot))
    G["cfg"] = dict(n_grid=n_grid, dt=dt, stretch=a.stretch, present=present, idx=idx,
                    wfrac=wfrac, err_std=qe / sd, freqs=freqs)
    G["ls"] = build_ls(t, freqs)
    nproc = a.nproc or cpu_count()
    ss = iter(np.random.SeedSequence(a.seed).spawn(8 * nproc + 10))

    print(f"{a.label or a.csv}: {present.sum()} of {n_grid} bins of {dt:g} d "
          f"({Ttot / YEAR:.1f} yr), {n_grid - present.sum()} missing; quantity {a.quantity}; "
          f"measurement noise = {100 * wfrac:.1f} % of variance; {freqs.size} trial periods "
          f"{a.pmin:g}-{Ttot / YEAR / a.cycles:.1f} yr", flush=True)
    t0 = time.time()
    parts = [p for p in np.array_split(np.arange(len(CELLS)), 4 * nproc) if p.size]
    with Pool(nproc) as pool:
        res = pool.map(w_bank, [([CELLS[i] for i in p], a.bank, next(ss)) for p in parts])
    G["MU"] = np.concatenate([r[0] for r in res])
    G["T"] = np.concatenate([r[1] for r in res])
    G["S"] = np.concatenate([r[2] for r in res])
    with Pool(nproc) as pool:
        res = pool.map(w_calib, [(list(p), a.ncal, next(ss)) for p in parts])
    cal_pl, cal_bpl = [None] * N_PL, [None] * len(CELLS)
    for idxs, o_pl, o_bpl in res:
        for ci, x_pl, x_bpl in zip(idxs, o_pl, o_bpl):
            cal_bpl[ci] = x_bpl
            if ci < N_PL:
                cal_pl[ci] = x_pl
    print(f"simulations done in {time.time() - t0:.0f} s", flush=True)

    # ---------------------------------------------------------- data
    x = ((q - q.mean()) / sd)[None, :]
    Pobs = ls_power(x)
    logL = whittle(fft_periodogram(x))[0]
    c_pl = int(logL[:N_PL].argmax())
    c_bpl = int(logL.argmax())
    p_pl, j_pl = plug_in(Pobs, np.array([c_pl]))
    p_bpl, j_bpl = plug_in(Pobs, np.array([c_bpl]))
    p_pl, j_pl, p_bpl, j_bpl = p_pl[0], j_pl[0], p_bpl[0], j_bpl[0]

    d = logL.max() - logL
    keep = np.where(d < a.delta)[0]
    pc = np.array([cal_p(cal_bpl[c], p_bpl)[()] for c in keep])
    w = np.exp(-d[keep])
    p_avg = float((w * pc).sum() / w.sum())
    p_sup = float(pc.max())
    floor = 1.0 / (a.ncal + 1.0)
    dlogL_pl = float(logL[c_bpl] - logL[c_pl])

    results = {
        "pl_fit": (p_pl, j_pl), "bpl_fit": (p_bpl, j_bpl),
        "pl_cal": (cal_p(cal_pl[c_pl], p_pl)[()], j_pl),
        "bpl_cal": (cal_p(cal_bpl[c_bpl], p_bpl)[()], j_bpl),
        "bpl_avg": (p_avg, j_bpl), "bpl_sup": (p_sup, j_bpl),
    }
    names = {"pl_fit": "power law, best fit", "bpl_fit": "bending PL, best fit",
             "pl_cal": "power law, calibrated", "bpl_cal": "bending PL, calibrated at best fit",
             "bpl_avg": "bending PL, calibrated, averaged (recommended)",
             "bpl_sup": "bending PL, confidence set (most cautious)"}
    print(f"\nBest power law: {cell_name(CELLS[c_pl])}")
    print(f"Best overall:   {cell_name(CELLS[c_bpl])}  (log-likelihood better than best power law by {dlogL_pl:.1f})")
    print(f"Shapes within log-likelihood {a.delta:g} of best: {keep.size} "
          f"({sum(k >= N_PL for k in keep)} bending)")
    print(f"\n{'null procedure':48s} {'period [yr]':>11s} {'p-value':>10s} {'sigma':>6s}")
    out = {"label": a.label, "quantity": a.quantity, "n_bins": int(present.sum()),
           "n_missing": int(n_grid - present.sum()), "white_fraction": wfrac,
           "best_pl": cell_name(CELLS[c_pl]), "best_overall": cell_name(CELLS[c_bpl]),
           "dlogL_bpl_minus_pl": dlogL_pl, "n_conf_set": int(keep.size),
           "p_floor": floor, "results": {}}
    for k, (p, j) in results.items():
        per = 1.0 / freqs[j] / YEAR
        flag = " (at floor)" if p <= floor * 1.0001 and k in ("pl_cal", "bpl_cal", "bpl_avg", "bpl_sup") else ""
        print(f"{names[k]:48s} {per:11.2f} {p:10.2e} {sigma(p):6.2f}{flag}")
        out["results"][k] = {"period_yr": per, "p": float(p), "sigma": sigma(p)}
    jpk = int(Pobs[0].argmax())
    out["lsp_peak_period_yr"] = float(1.0 / freqs[jpk] / YEAR)
    print(f"\nHighest Lomb-Scargle peak: {out['lsp_peak_period_yr']:.2f} yr")
    print(f"Smallest calibrated p-value reachable: {floor:.1e} ({sigma(floor):.2f} sigma)")
    json.dump(out, open(f"{a.out}.json", "w"), indent=1)

    # ---------------------------------------------------------- plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5))
    yr = 2008.0 + (t_day - 54466.0 + 0 * t_day) / YEAR  # MJD 54466 = 2008.0
    ax = axes[0]
    ax.errorbar(2001.0 + t_day / YEAR, q if a.quantity == "flux" else q, yerr=qe, fmt="o", ms=3,
                color="#1f77b4", lw=0.8)
    ax.set_xlabel("Year")
    ax.set_ylabel("Photon flux [cm$^{-2}$ s$^{-1}$]" if a.quantity == "flux" else "ln(photon flux)")
    #ax.set_title(a.label or a.csv, fontsize=10)
    #ax.grid(alpha=0.25)
    ax = axes[1]
    per = 1.0 / freqs / YEAR
    ax.plot(per, Pobs[0], color="k", lw=1.2, label="data")
    for c, col, lab in ((c_pl, "#d62728", f"best power law ({cell_name(CELLS[c_pl])})"),
                        (c_bpl, "#2ca02c", f"best overall ({cell_name(CELLS[c_bpl])})")):
        mu = G["MU"][c]
        T3 = np.quantile(G["T"][c], 1 - 0.0027)
        ax.plot(per, mu, color=col, lw=1, ls=":")
        ax.plot(per, mu * T3, color=col, lw=1.2, ls="--", label=f"{lab}: global 3$\\sigma$")
    ax.set_xscale("log")
    ax.set_xlabel("Period [yr]")
    ax.set_ylabel("Lomb-Scargle power")
    ax.legend(fontsize=8)
    #ax.grid(which="both", alpha=0.25)
    ax.text(0.01, 0.97, "dotted: null mean; dashed: plug-in global 3$\\sigma$ (not calibrated)",
            transform=ax.transAxes, fontsize=7.5, va="top")
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=160)
    print(f"wrote {a.out}.json, {a.out}.png")


if __name__ == "__main__":
    main()
