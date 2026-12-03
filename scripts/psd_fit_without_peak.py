#!/usr/bin/env python3
"""
psd_fit_without_peak.py

Diagnostic: is the preference for a bending PSD driven by the candidate
periodic peak itself? Fits the same 151-shape grid as analyse_lat_qpo.py
(same simulator: real gaps and measurement noise) twice: with all
Fourier frequencies, and with the frequencies within +/- --halfwidth of
the candidate frequency removed from the Whittle likelihood.

Reports the best power law, the best overall shape, and how much better
the best bending shape fits than the best power law, in both cases.

Requires: numpy.

Example:
  python psd_fit_without_peak.py lc.csv --period 2.12 --quantity flux
"""

import argparse
import csv

import numpy as np

YEAR = 365.25
PL_CELLS = [(round(b, 2), round(b, 2), 1.0) for b in np.arange(0.0, 3.01, 0.1)]
BPL_CELLS = [(al, ah, pb)
             for al in (0.0, 0.5, 1.0, 1.5)
             for ah in (1.5, 2.0, 2.5, 3.0) if ah - al >= 0.5
             for pb in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)]
CELLS = PL_CELLS + BPL_CELLS
N_PL = len(PL_CELLS)


def cell_name(c):
    return f"PL {c[1]:g}" if c[0] == c[1] else f"BPL {c[0]:g}->{c[1]:g}, bend {c[2]:g} yr"


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--period", type=float, required=True)
    ap.add_argument("--quantity", choices=["flux", "logflux"], default="flux")
    ap.add_argument("--halfwidth", type=float, default=0.25,
                    help="excluded band, as a fraction of the candidate frequency")
    ap.add_argument("--mfit", type=int, default=3000)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv)))
    fk = [k for k in rows[0] if k.startswith("Photon Flux [")][0]
    ek = [k for k in rows[0] if k.startswith("Photon Flux Error")][0]
    t = np.array([float(r["MET"]) for r in rows]) / 86400.0
    fl = np.array([float(r[fk]) for r in rows])
    er = np.array([float(r[ek]) for r in rows])
    q, qe = (fl, er) if a.quantity == "flux" else (np.log(fl), er / fl)
    dt = float(np.median(np.diff(t)))
    idx = np.round((t - t[0]) / dt).astype(int)
    n = idx.max() + 1
    present = np.zeros(n, dtype=bool)
    present[idx] = True
    wfrac = float(np.mean(qe ** 2) / q.var())
    err_std = qe / q.std()
    full = np.arange(n)
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    fgrid = np.fft.rfftfreq(n, d=dt)[1:hi]
    f0 = 1.0 / (a.period * YEAR)
    keep = np.abs(fgrid - f0) > a.halfwidth * f0
    rng = np.random.default_rng(a.seed)

    def periodogram(X):
        X = np.array([np.interp(full, idx, x) for x in X]) if idx.size < n else X
        X = X - X.mean(axis=1, keepdims=True)
        return (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:hi]

    L = int(a.stretch * n)
    L += L % 2
    ff = np.fft.rfftfreq(L, d=dt)[1:]
    start = (L - n) // 2
    S = []
    for c in CELLS:
        amp = np.sqrt(0.5 * psd_shape(*c)(ff))
        spec = np.zeros((a.mfit, ff.size + 1), dtype=complex)
        spec[:, 1:] = rng.standard_normal((a.mfit, ff.size)) * amp + 1j * rng.standard_normal((a.mfit, ff.size)) * amp
        spec[:, -1] = spec[:, -1].real
        red = standardise(standardise(np.fft.irfft(spec, n=L, axis=1)[:, start:start + n])[:, present])
        X = standardise(np.sqrt(1 - wfrac) * red + rng.standard_normal(red.shape) * err_std)
        S.append(periodogram(X).mean(axis=0))
    S = np.array(S)

    I = periodogram(((q - q.mean()) / q.std())[None, :])[0]
    print(f"{a.csv} ({a.quantity}); candidate {a.period} yr; excluded band removes "
          f"{(~keep).sum()} of {keep.size} Fourier frequencies "
          f"(periods {1 / (f0 * (1 + a.halfwidth)) / YEAR:.2f}-{1 / (f0 * (1 - a.halfwidth)) / YEAR:.2f} yr)")
    for lab, m in (("all frequencies", np.ones_like(keep)), ("peak band removed", keep)):
        Ss, Is = S[:, m], I[m]
        A = (Is / Ss).mean(axis=1)
        logL = -np.log(Ss).sum(axis=1) - m.sum() * np.log(A)
        c_pl, c_all = int(logL[:N_PL].argmax()), int(logL.argmax())
        print(f"  {lab:18s}: best power law {cell_name(CELLS[c_pl]):8s} | best overall "
              f"{cell_name(CELLS[c_all]):28s} | bend better by dlogL = {logL[c_all] - logL[c_pl]:.1f}")


if __name__ == "__main__":
    main()
