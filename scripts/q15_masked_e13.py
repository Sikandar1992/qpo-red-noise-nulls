#!/usr/bin/env python3
"""
q15_masked_e13.py

Referee M8: q09 repeated (a) with E13 light curves (lognormal flux of width
sigma_lnF and a white-noise share, as PG 1553+113 fixed-index flux) instead of
Gaussian ones, and (b) with the bending shapes the full PG 1553+113 fit
prefers (BPL 0.5->2 bend 3 yr, BPL 0->1.5 bend 10 yr) added. The fitting bank
is built with the same generator. Use --generator tk to reproduce q09.

Original q09 description (Zahoor's major comment 4):

The paper fits the PG 1553+113 periodogram with the Fourier frequencies
between 1.70 and 2.83 yr removed and finds that a power law is then
preferred (3 of 4 light-curve versions). The comment: removing those
frequencies also removes most of the points that constrain a bend at
2-3 yr, so a power law may be preferred after masking even when the true
spectrum bends there.

This script gives that argument a null distribution. Pure noise (no
signal) is simulated with the PG 1553+113 sampling (222 bins of 30 d),
from bending shapes with bends at 2-3 yr and, for reference, from power
laws. Each light curve is fitted with the 151-shape grid by the Whittle
likelihood twice: with all Fourier frequencies, and with the same band
removed. Reported per noise model:
  P(PL | masked)      best shape is a power law after masking
  P(PL | full)        best shape is a power law without masking
  P(dlnL_full <= x)   Delta lnL (best bending - best power law) without
                      masking at or below x (x = 1.0 and 3.5, the range
                      found for PG 1553+113)
  P(both)             masked best is a power law AND dlnL_full <= 3.5,
                      i.e. the PG 1553+113 pattern
If P(both) is high for bending noise, the masked fit cannot tell a bend
from a power law, and the argument for preferring a power-law null fails.

Usage:
  python q15_masked_e13.py --generator e13 --out q15_e13
  options: --n 222 --dt 30 --mask 1.70 2.83 --K 4000 --bank 3000 --nproc N
Runtime: tk about 2 min, e13 about 20-40 min on 2 cores. Output: <out>.csv
Requires: numpy
"""

import argparse
import csv
import time
from multiprocessing import Pool, cpu_count

import numpy as np

YEAR = 365.25
PL_CELLS = [(round(b, 2), round(b, 2), 1.0) for b in np.arange(0.0, 3.01, 0.1)]
BPL_CELLS = [(al, ah, pb) for al in (0.0, 0.5, 1.0, 1.5) for ah in (1.5, 2.0, 2.5, 3.0)
             if ah - al >= 0.5 for pb in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)]
CELLS = PL_CELLS + BPL_CELLS
N_PL = len(PL_CELLS)
TRUTHS = [(0.0, 2.0, 2.0), (0.0, 2.0, 3.0), (0.5, 2.0, 2.0), (0.5, 2.5, 3.0),
          (1.0, 2.0, 2.0), (1.0, 2.5, 3.0), (1.0, 1.0, 1.0), (1.5, 1.5, 1.0),
          (0.5, 2.0, 3.0), (0.0, 1.5, 10.0), (1.1, 1.1, 1.0)]
G = {}


def name(t):
    return f"PL {t[1]:g}" if t[0] == t[1] else f"BPL {t[0]:g}->{t[1]:g}, bend {t[2]:g} yr"


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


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
        spec[:, 1:] = rng.standard_normal((k, f.size)) * amp + 1j * rng.standard_normal((k, f.size)) * amp
        spec[:, -1] = spec[:, -1].real
        out[done:done + k] = np.fft.irfft(spec, n=L, axis=1)[:, start:start + n]
        done += k
    out -= out.mean(axis=1, keepdims=True)
    out /= out.std(axis=1, keepdims=True)
    if c["generator"] == "e13":
        for i0 in range(0, m, chunk):
            out[i0:i0 + chunk] = e13(rng, out[i0:i0 + chunk], c["emp_iter"], c["sig_ln"])
        out -= out.mean(axis=1, keepdims=True)
        out /= out.std(axis=1, keepdims=True)
        w = c["white"]
        out = np.sqrt(1.0 - w) * out + np.sqrt(w) * rng.standard_normal(out.shape)
        out -= out.mean(axis=1, keepdims=True)
        out /= out.std(axis=1, keepdims=True)
    return out


def e13(rng, red_full, n_iter, sig_ln):
    """Emmanoulopoulos et al. (2013): lognormal values with the PSD of red_full."""
    k, n = red_full.shape
    target = np.abs(np.fft.rfft(red_full, axis=1))
    v_sorted = np.sort(np.exp(sig_ln * rng.standard_normal((k, n))), axis=1)
    s = np.take_along_axis(v_sorted, np.argsort(rng.random((k, n)), axis=1), axis=1)
    ranks_old = None
    for it in range(n_iter):
        X = np.fft.rfft(s, axis=1)
        y = np.fft.irfft(target * np.exp(1j * np.angle(X)), n=n, axis=1)
        ranks = np.argsort(np.argsort(y, axis=1), axis=1)
        s = np.take_along_axis(v_sorted, ranks, axis=1)
        if ranks_old is not None and np.all(ranks == ranks_old):
            break
        ranks_old = ranks
    return s


def periodogram(X):
    n = X.shape[1]
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    return (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:hi]


def whittle(I, S, keep):
    Ik, Sk = I[:, keep], S[:, keep]
    A = Ik @ (1.0 / Sk).T / keep.sum()
    return -np.log(Sk).sum(axis=1)[None, :] - keep.sum() * np.log(A)


def w_bank(job):
    cells, mb, seed = job
    rng = np.random.default_rng(seed)
    return [periodogram(tk_simulate(rng, psd_shape(*c), mb)).mean(axis=0) for c in cells]


def w_truth(job):
    tr, K, seed = job
    rng = np.random.default_rng(seed)
    I = periodogram(tk_simulate(rng, psd_shape(*tr), K))
    S, keep_all, keep_m = G["S"], G["keep_all"], G["keep_mask"]
    out = {}
    for lab, keep in (("full", keep_all), ("masked", keep_m)):
        L = whittle(I, S, keep)
        out[lab] = (L.argmax(axis=1) < N_PL, L.max(axis=1) - L[:, :N_PL].max(axis=1))
    return tr, K, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=222)
    ap.add_argument("--dt", type=float, default=30.0)
    ap.add_argument("--mask", type=float, nargs=2, default=[1.70, 2.83], help="yr")
    ap.add_argument("--K", type=int, default=4000)
    ap.add_argument("--bank", type=int, default=3000)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--out", default="q15_e13")
    ap.add_argument("--generator", choices=["tk", "e13"], default="e13")
    ap.add_argument("--sig-ln", type=float, default=0.277, help="PG 1553+113 fixed-index flux")
    ap.add_argument("--white", type=float, default=0.154, help="PG 1553+113 fixed-index flux")
    ap.add_argument("--emp-iter", type=int, default=200)
    a = ap.parse_args()
    G["cfg"] = dict(n=a.n, dt=a.dt, stretch=a.stretch, generator=a.generator, sig_ln=a.sig_ln,
                    white=a.white, emp_iter=a.emp_iter)
    f = np.fft.rfftfreq(a.n, d=a.dt)[1:]
    hi = a.n // 2 if a.n % 2 == 0 else a.n // 2 + 1
    f = f[:hi - 1]
    per = 1.0 / f / YEAR
    G["keep_all"] = np.ones(f.size, bool)
    G["keep_mask"] = ~((per >= a.mask[0]) & (per <= a.mask[1]))
    print(f"generator {a.generator}" + (f", sigma_lnF {a.sig_ln}, white share {a.white}" if a.generator == "e13" else ""))
    print(f"{a.n} bins of {a.dt:g} d; {f.size} Fourier frequencies; masked periods "
          f"{', '.join(f'{p:.2f}' for p in per[~G['keep_mask']])} yr", flush=True)
    nproc = a.nproc or cpu_count()
    ss = iter(np.random.SeedSequence(a.seed).spawn(4 * nproc + 50))
    t0 = time.time()
    parts = [p for p in np.array_split(np.arange(len(CELLS)), 4 * nproc) if p.size]
    with Pool(nproc) as pool:
        res = pool.map(w_bank, [([CELLS[i] for i in p], a.bank, next(ss)) for p in parts])
    G["S"] = np.array([x for r in res for x in r])
    with Pool(nproc) as pool:
        out = pool.map(w_truth, [(t, a.K, next(ss)) for t in TRUTHS])
    print(f"done after {time.time() - t0:.0f} s\n")
    hdr = ["noise", "K", "P_PL_masked", "P_PL_full", "P_dlnl_full_le1", "P_dlnl_full_le3.5",
           "P_both", "median_dlnl_full", "median_dlnl_masked"]
    print(f"{'noise':<26}{'PL|mask':>8}{'PL|full':>8}{'dl<=1':>7}{'dl<=3.5':>8}{'both':>7}"
          f"{'med dl full':>12}{'med dl mask':>12}")
    rows = []
    for tr, K, o in out:
        plm, dlm = o["masked"]
        plf, dlf = o["full"]
        both = plm & (dlf <= 3.5)
        r = [name(tr), K, plm.mean(), plf.mean(), np.mean(dlf <= 1.0), np.mean(dlf <= 3.5),
             both.mean(), np.median(dlf), np.median(dlm)]
        rows.append(r)
        print(f"{r[0]:<26}{r[2]:>8.3f}{r[3]:>8.3f}{r[4]:>7.3f}{r[5]:>8.3f}{r[6]:>7.3f}{r[7]:>12.2f}{r[8]:>12.2f}")
    with open(f"{a.out}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        for r in rows:
            w.writerow([r[0], r[1]] + [f"{x:.4f}" for x in r[2:]])
    print(f"\nwrote {a.out}.csv")


if __name__ == "__main__":
    main()
