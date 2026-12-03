#!/usr/bin/env python3
"""
q08_calibration_diagnostics.py

Revision runs for the QPO paper (Zahoor's major comments 3 and 5, and the
minor point on 2 sigma rates). Same simulation set-up as
qpo_null_final.py (18 yr, 28-d bins, Lomb-Scargle, T = max P/mu over the
trial periods, 151-shape grid, Whittle fit, double parametric bootstrap),
with Timmer & Koenig noise as in Table 1.

What is new
  1. Oracle calibration (comment 3). The p-value of the fitted null is
     calibrated with the table of the TRUE shape instead of the fitted one:
        pl_cal_or   power-law fit, calibrated at the true shape
        bpl_cal_or  bending fit, calibrated at the true shape
     If these are nominal, the plug-in calibration fails because the
     distribution of the fitted p-value changes with the fitted shape;
     if not, there is a bug in the calibration step.
  2. Where the plug-in calibration goes wrong: false-alarm rate of pl_fit
     and pl_cal split by the fitted index, and the rank correlation
     between fitted index and plug-in p.
  3. BPL-avg with confidence-set depths delta = 2, 4, 8 and with equal
     weight per family (power law vs bending), against the
     likelihood-weighted default (comment 5).
  4. Delta lnL = max(bending) - max(power law) under power-law noise:
     fraction with Delta lnL > 0 and its 95 and 99 per cent points, i.e. the
     calibrated threshold for "a bend is preferred" (comment 5).
  5. 2 sigma rates for every procedure (minor point).

Usage
  python q08_calibration_diagnostics.py --out q08          # defaults below
  python q08_calibration_diagnostics.py --K 2000 --bank 1000 --ncal 2000 --out q08_quick
Options: --taper none|hann|endmatch (leakage test)
         --pl-max 3.0 --ah-max 3.0 (grid limits; 4.0 tests the grid-edge effect)
         --truths PL1 PL1.5 PL2 B1 B3 (B1 = BPL 0->2 bend 1 yr, B3 = bend 3 yr)
         --nproc N (default all cores) --seed

Runtime: on 2 cores about 15 min at the defaults (bank 3000, ncal 6000,
K 6000 per noise model). Memory about 1 GB.
Output: <out>_far.csv (rates per procedure and noise model),
        <out>_byindex.csv (rates by fitted power-law index),
        <out>_dlnl.csv (Delta lnL quantiles under power-law noise)
Requires: numpy
"""

import argparse
import csv
import time
from multiprocessing import Pool, cpu_count

import numpy as np

YEAR = 365.25
P2SIG, P3SIG = 0.0455, 0.0027

def make_grid(pl_max=3.0, ah_max=3.0):
    pl = [(round(b, 2), round(b, 2), 1.0) for b in np.arange(0.0, pl_max + 0.01, 0.1)]
    ahs = [x for x in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0) if x <= ah_max + 1e-9]
    bpl = [(al, ah, pb) for al in (0.0, 0.5, 1.0, 1.5) for ah in ahs
           if ah - al >= 0.5 for pb in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)]
    return pl, bpl


PL_CELLS, BPL_CELLS = make_grid()
CELLS = PL_CELLS + BPL_CELLS
N_PL = len(PL_CELLS)
TRUTHS = {"PL1": (1.0, 1.0, 1.0), "PL1.5": (1.5, 1.5, 1.0), "PL2": (2.0, 2.0, 1.0),
          "B1": (0.0, 2.0, 1.0), "B3": (0.0, 2.0, 3.0)}
G = {}


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def tk_simulate(rng, psd, m, chunk=2000):
    c = G["cfg"]
    n, dt, stretch = c["n"], c["dt"], c["stretch"]
    L = int(stretch * n)
    L += L % 2
    f = np.fft.rfftfreq(L, d=dt)[1:]
    amp = np.sqrt(0.5 * psd(f))
    start = (L - n) // 2
    out = np.empty((m, n))
    done = 0
    while done < m:
        k = min(chunk, m - done)
        spec = np.zeros((k, f.size + 1), dtype=complex)
        re = rng.standard_normal((k, f.size)) * amp
        im = rng.standard_normal((k, f.size)) * amp
        im[:, -1] = 0.0
        spec[:, 1:] = re + 1j * im
        out[done:done + k] = np.fft.irfft(spec, n=L, axis=1)[:, start:start + n]
        done += k
    return standardise(out)


def build_ls(t, freqs):
    w = 2.0 * np.pi * freqs[:, None]
    tau = np.arctan2(np.sin(2 * w * t).sum(axis=1), np.cos(2 * w * t).sum(axis=1)) / (2.0 * w[:, 0])
    arg = w * (t[None, :] - tau[:, None])
    C, S = np.cos(arg), np.sin(arg)
    return C, S, (C ** 2).sum(axis=1), (S ** 2).sum(axis=1)


def ls_power(X):
    C, S, CC, SS = G["ls"]
    return 0.5 * ((X @ C.T) ** 2 / CC + (X @ S.T) ** 2 / SS)


def fft_periodogram(X):
    """Periodogram used for the PSD fit. --taper hann applies a Hann window
    (to data and simulations alike) to reduce red-noise leakage; --taper
    endmatch subtracts the line joining the first and last points."""
    n = X.shape[1]
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    tp = G["cfg"].get("taper", "none")
    if tp == "hann":
        X = (X - X.mean(axis=1, keepdims=True)) * np.hanning(n)[None, :]
    elif tp == "endmatch":
        ramp = np.linspace(0.0, 1.0, n)[None, :]
        X = X - (X[:, :1] + (X[:, -1:] - X[:, :1]) * ramp)
    return (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:hi]


def whittle(I):
    S = G["S"]
    A = I @ (1.0 / S).T / I.shape[1]
    return -np.log(S).sum(axis=1)[None, :] - I.shape[1] * np.log(A)


def plug_in(Pobs, cell):
    mb = G["T"].shape[1]
    p = np.empty(Pobs.shape[0])
    for c in np.unique(cell):
        idx = np.where(cell == c)[0]
        Z = Pobs[idx] / G["MU"][c]
        T = Z.max(axis=1)
        p[idx] = (mb - np.searchsorted(G["T"][c], T, side="left") + 1.0) / (mb + 1.0)
    return p


def fit_and_plugin(X):
    Pobs = ls_power(X)
    logL = whittle(fft_periodogram(X))
    c_pl = logL[:, :N_PL].argmax(axis=1)
    c_bpl = logL.argmax(axis=1)
    return plug_in(Pobs, c_pl), plug_in(Pobs, c_bpl), c_pl, c_bpl, logL


def cal_p(table, p):
    return (np.searchsorted(table, p, side="right") + 1.0) / (table.size + 1.0)


# ------------------------------------------------------------- workers
def w_bank(job):
    cells, mb, seed = job
    rng = np.random.default_rng(seed)
    out = []
    for cell in cells:
        X = tk_simulate(rng, psd_shape(*cell), mb)
        P = ls_power(X)
        mu = P.mean(axis=0)
        out.append((mu, np.sort((P / mu).max(axis=1)), fft_periodogram(X).mean(axis=0)))
    return out


def w_calib(job):
    idxs, ncal, seed = job
    rng = np.random.default_rng(seed)
    res = []
    for ci in idxs:
        X = tk_simulate(rng, psd_shape(*CELLS[ci]), ncal)
        p_pl, p_bpl, _, _, _ = fit_and_plugin(X)
        res.append((ci, np.sort(p_pl) if ci < N_PL else None, np.sort(p_bpl)))
    return res


def avg_variants(logL, p_bpl, cal_bpl, deltas):
    """BPL-avg for several confidence-set depths, likelihood weights and
    equal-family weights; also BPL-sup at the default depth."""
    out = {f"bpl_avg_d{d:g}": np.empty(p_bpl.size) for d in deltas}
    out.update({f"bpl_avgfam_d{d:g}": np.empty(p_bpl.size) for d in deltas})
    out["bpl_sup_d8"] = np.empty(p_bpl.size)
    is_pl = np.arange(len(CELLS)) < N_PL
    for i in range(p_bpl.size):
        d_all = logL[i].max() - logL[i]
        dmax = max(deltas)
        keep = np.where(d_all < dmax)[0]
        pc = np.array([cal_p(cal_bpl[c], p_bpl[i]) for c in keep])
        dk = d_all[keep]
        for d in deltas:
            m = dk < d
            w = np.exp(-dk[m])
            out[f"bpl_avg_d{d:g}"][i] = (w * pc[m]).sum() / w.sum()
            fam = []
            for flag in (True, False):
                mm = m & (is_pl[keep] == flag)
                if mm.any():
                    ww = np.exp(-dk[mm])
                    fam.append((ww * pc[mm]).sum() / ww.sum())
            out[f"bpl_avgfam_d{d:g}"][i] = np.mean(fam)
        out["bpl_sup_d8"][i] = pc[dk < 8].max()
    return out


def w_truth(job):
    name, K, seed, deltas = job
    rng = np.random.default_rng(seed)
    tr = TRUTHS[name]
    ci_true = CELLS.index(tr)
    X = tk_simulate(rng, psd_shape(*tr), K)
    p_pl, p_bpl, c_pl, c_bpl, logL = fit_and_plugin(X)
    CAL_PL, CAL_BPL = G["CAL_PL"], G["CAL_BPL"]
    res = dict(pl_fit=p_pl, bpl_fit=p_bpl)
    res["pl_cal"] = np.array([cal_p(CAL_PL[c], p) for c, p in zip(c_pl, p_pl)])
    res["bpl_cal"] = np.array([cal_p(CAL_BPL[c], p) for c, p in zip(c_bpl, p_bpl)])
    if ci_true < N_PL:
        res["pl_cal_or"] = cal_p(CAL_PL[ci_true], p_pl)
    res["bpl_cal_or"] = cal_p(CAL_BPL[ci_true], p_bpl)
    res.update(avg_variants(logL, p_bpl, CAL_BPL, deltas))
    dlnl = logL.max(axis=1) - logL[:, :N_PL].max(axis=1)
    idx_fit = np.array([CELLS[c][1] for c in c_pl])
    top = max(c[1] for c in CELLS)
    edge = np.array([CELLS[c][1] >= top - 1e-9 for c in c_bpl])
    res["_edge"] = edge
    return name, K, res, idx_fit, dlnl


def rate(p, lev):
    k = int((p < lev).sum())
    return 100.0 * k / p.size, 100.0 * np.sqrt(max(k, 1)) / p.size


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    return np.corrcoef(rx, ry)[0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=18.0)
    ap.add_argument("--dt", type=float, default=28.0)
    ap.add_argument("--K", type=int, default=6000)
    ap.add_argument("--bank", type=int, default=3000)
    ap.add_argument("--ncal", type=int, default=6000)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--truths", nargs="+", default=list(TRUTHS))
    ap.add_argument("--deltas", type=float, nargs="+", default=[2.0, 4.0, 8.0])
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--out", default="q08")
    ap.add_argument("--taper", choices=["none", "hann", "endmatch"], default="none",
                    help="window for the PSD-fit periodogram only (the search still uses Lomb-Scargle)")
    ap.add_argument("--pl-max", type=float, default=3.0, help="largest power-law index on the grid")
    ap.add_argument("--ah-max", type=float, default=3.0, help="largest high-frequency slope of the bending shapes")
    a = ap.parse_args()
    global PL_CELLS, BPL_CELLS, CELLS, N_PL
    PL_CELLS, BPL_CELLS = make_grid(a.pl_max, a.ah_max)
    CELLS = PL_CELLS + BPL_CELLS
    N_PL = len(PL_CELLS)

    n = int(round(a.years * YEAR / a.dt))
    Ttot = n * a.dt
    freqs = np.arange(3.0 / Ttot, 1.0 / (0.5 * YEAR), 1.0 / (5.0 * Ttot))
    G["cfg"] = dict(n=n, dt=a.dt, stretch=a.stretch, taper=a.taper)
    G["ls"] = build_ls(np.arange(n) * a.dt, freqs)
    nproc = a.nproc or cpu_count()
    ss = iter(np.random.SeedSequence(a.seed).spawn(8 * nproc + 50))
    print(f"{n} bins of {a.dt:g} d, {freqs.size} trial periods, {len(CELLS)} shapes, "
          f"bank {a.bank}, ncal {a.ncal}, K {a.K}, {nproc} processes", flush=True)
    t0 = time.time()
    parts = [p for p in np.array_split(np.arange(len(CELLS)), 4 * nproc) if p.size]
    with Pool(nproc) as pool:
        res = pool.map(w_bank, [([CELLS[i] for i in p], a.bank, next(ss)) for p in parts])
    flat = [x for r in res for x in r]
    G["MU"] = np.array([x[0] for x in flat])
    G["T"] = np.array([x[1] for x in flat])
    G["S"] = np.array([x[2] for x in flat])
    print(f"bank ready after {time.time() - t0:.0f} s", flush=True)
    with Pool(nproc) as pool:
        res = pool.map(w_calib, [(list(p), a.ncal, next(ss)) for p in parts])
    cal_pl, cal_bpl = [None] * N_PL, [None] * len(CELLS)
    for r in res:
        for ci, x_pl, x_bpl in r:
            cal_bpl[ci] = x_bpl
            if ci < N_PL:
                cal_pl[ci] = x_pl
    G["CAL_PL"], G["CAL_BPL"] = cal_pl, cal_bpl
    print(f"calibration ready after {time.time() - t0:.0f} s", flush=True)

    jobs = [(nm, a.K, next(ss), a.deltas) for nm in a.truths]
    with Pool(min(nproc, len(jobs))) as pool:
        out = pool.map(w_truth, jobs, chunksize=1)
    print(f"done after {time.time() - t0:.0f} s\n", flush=True)

    methods = []
    for _, _, r, _, _ in out:
        methods += [m for m in r if m not in methods and not m.startswith("_")]
    with open(f"{a.out}_far.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["truth", "K"] + [f"{m}_{s}" for m in methods for s in ("2sig_%", "3sig_%", "3sig_err_%")])
        for nm, K, r, _, _ in out:
            line = [nm, K]
            for m in methods:
                if m in r:
                    line += [f"{rate(r[m], P2SIG)[0]:.2f}", f"{rate(r[m], P3SIG)[0]:.3f}",
                             f"{rate(r[m], P3SIG)[1]:.3f}"]
                else:
                    line += ["", "", ""]
            w.writerow(line)
    print(f"FALSE-ALARM RATES in % at 3 sigma (nominal 0.27), 2 sigma in brackets (nominal 4.55)")
    for nm, K, r, _, _ in out:
        print(f"\n{nm} (K = {K})")
        for m in methods:
            if m in r:
                r3, e3 = rate(r[m], P3SIG)
                print(f"  {m:<16}{r3:7.3f} +- {e3:.3f}   ({rate(r[m], P2SIG)[0]:5.2f})")

    with open(f"{a.out}_byindex.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["truth", "fitted_index", "n", "pl_fit_3sig_%", "pl_cal_3sig_%", "pl_cal_or_3sig_%",
                    "pl_fit_2sig_%", "pl_cal_2sig_%"])
        print("\nBY FITTED POWER-LAW INDEX (3 sigma rate in %)")
        for nm, K, r, idx_fit, _ in out:
            if "pl_cal_or" not in r:
                continue
            print(f"\n{nm}: Spearman(fitted index, plug-in p) = {spearman(idx_fit, r['pl_fit']):+.3f}")
            print(f"  {'index':>6}{'n':>6}{'pl_fit':>8}{'pl_cal':>8}{'pl_cal_or':>10}")
            for v in np.unique(idx_fit):
                m = idx_fit == v
                if m.sum() < 50:
                    continue
                vals = [rate(r[k][m], P3SIG)[0] for k in ("pl_fit", "pl_cal", "pl_cal_or")]
                print(f"  {v:>6.1f}{int(m.sum()):>6}{vals[0]:>8.2f}{vals[1]:>8.2f}{vals[2]:>10.2f}")
                w.writerow([nm, v, int(m.sum())] + [f"{x:.3f}" for x in vals]
                           + [f"{rate(r[k][m], P2SIG)[0]:.2f}" for k in ("pl_fit", "pl_cal")])

    with open(f"{a.out}_dlnl.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["truth", "frac_dlnl_gt0", "frac_dlnl_gt2", "q95", "q99"])
        print("\nDelta lnL = best bending - best power law")
        for nm, K, r, _, dl in out:
            q95, q99 = np.percentile(dl, [95, 99])
            print(f"  {nm:<6} P(dlnL>0) {np.mean(dl > 0):.3f}  P(dlnL>2) {np.mean(dl > 2):.3f}  "
                  f"95% {q95:.2f}  99% {q99:.2f}")
            w.writerow([nm, f"{np.mean(dl > 0):.4f}", f"{np.mean(dl > 2):.4f}", f"{q95:.3f}", f"{q99:.3f}"])
    print("\nFITS AT THE STEEP EDGE OF THE GRID (high-frequency slope = grid maximum)")
    for nm, K, r, idx_fit, _ in out:
        e = r["_edge"]
        top = max(c[1] for c in CELLS)
        line = f"  {nm:<6} bending fit at edge {100 * e.mean():5.1f}%  PL fit at edge {100 * np.mean(idx_fit >= top - 1e-9):5.1f}%"
        for m in ("bpl_cal", "bpl_avg_d8"):
            if e.any() and (~e).any():
                line += f"   {m} 3sig edge {rate(r[m][e], P3SIG)[0]:.2f} / rest {rate(r[m][~e], P3SIG)[0]:.2f}"
        print(line)
    print(f"\nwrote {a.out}_far.csv, {a.out}_byindex.csv, {a.out}_dlnl.csv")


if __name__ == "__main__":
    main()
