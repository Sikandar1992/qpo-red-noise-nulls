#!/usr/bin/env python3
"""
validate_emp.py

Checks of the Emmanoulopoulos et al. (2013, E13) generator used in
qpo_null_final_emp.py and analyse_lat_qpo_emp.py, in the style of
validate_components.py (same light-curve length, bins and search band).
Each check prints PASS or FAIL with the number it is based on.

  1. Spectrum: within the searched band (periods 0.5 yr to length/3) the
     mean periodogram of E13 light curves is compared with that of
     Timmer & Koenig light curves with the same input PSD. Required to
     agree within 10 per cent for sigma(ln F) = 0.5 and spectra no
     steeper than index 1 at the searched periods (PL 1 and the 0->2
     bends at 1 and 3 yr); the other cases (index 2, sigma 1) are
     reported as INFO, because E13 is known to flatten steep spectra
     when the flux distribution is strongly skewed.
  2. Flux distribution: the values of every E13 light curve are a
     log-normal sample (Kolmogorov-Smirnov test of ln values against a
     normal of the input width, pooled over light curves).
  3. Convergence: at least 99 per cent of light curves reach a fixed
     ranking within 200 iterations.
  4. Significance: with E13 noise as the true null, the global p-values
     of the search statistic are uniform (Kolmogorov-Smirnov test).
  5. Gaussian nulls on E13 data: global p-values of E13 light curves
     tested against a Timmer & Koenig null of the same PSD; reported, not
     required to pass (this is the question the E13 rows of Table 1 ask).

The comparison with the independent DELCgen implementation (Connolly
2016) is done on real light curves by check_delcgen.py.

Requires: numpy, scipy.
"""

import numpy as np
from scipy import stats

YEAR = 365.25
DT = 28.0
N = 235
STRETCH = 8
rng = np.random.default_rng(11)


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def tk_simulate(psd, m):
    L = STRETCH * N
    L += L % 2
    f = np.fft.rfftfreq(L, d=DT)[1:]
    amp = np.sqrt(0.5 * psd(f))
    spec = np.zeros((m, f.size + 1), dtype=complex)
    re = rng.standard_normal((m, f.size)) * amp
    im = rng.standard_normal((m, f.size)) * amp
    im[:, -1] = 0.0
    spec[:, 1:] = re + 1j * im
    start = (L - N) // 2
    return standardise(np.fft.irfft(spec, n=L, axis=1)[:, start:start + N])


def emmanoulopoulos(red, sig_ln, n_iter=200):
    """Same algorithm as in qpo_null_final_emp.py; also returns the raw
    log-normal values and the number of iterations used."""
    k, n = red.shape
    target = np.abs(np.fft.rfft(red, axis=1))
    v = np.exp(sig_ln * rng.standard_normal((k, n)))
    v_sorted = np.sort(v, axis=1)
    s = np.take_along_axis(v, np.argsort(rng.random((k, n)), axis=1), axis=1)
    ranks_old = None
    active = np.ones(k, dtype=bool)
    used = np.zeros(k, dtype=int)
    for it in range(n_iter):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        X = np.fft.rfft(s[idx], axis=1)
        y = np.fft.irfft(target[idx] * np.exp(1j * np.angle(X)), n=n, axis=1)
        ranks = np.argsort(np.argsort(y, axis=1), axis=1)
        s[idx] = np.take_along_axis(v_sorted[idx], ranks, axis=1)
        used[idx] = it + 1
        if ranks_old is not None:
            same = np.all(ranks == ranks_old[idx], axis=1)
            active[idx[same]] = False
        if ranks_old is None:
            ranks_old = np.zeros((k, n), dtype=ranks.dtype)
        ranks_old[idx] = ranks
    return standardise(s), s, used, ~active


def build_ls(t, freqs):
    w = 2.0 * np.pi * freqs[:, None]
    tau = np.arctan2(np.sin(2 * w * t).sum(axis=1),
                     np.cos(2 * w * t).sum(axis=1)) / (2.0 * w[:, 0])
    arg = w * (t[None, :] - tau[:, None])
    C, S = np.cos(arg), np.sin(arg)
    return C, S, (C ** 2).sum(axis=1), (S ** 2).sum(axis=1)


def ls_power(X, ls):
    C, S, CC, SS = ls
    return 0.5 * ((X @ C.T) ** 2 / CC + (X @ S.T) ** 2 / SS)


def fft_periodogram(X):
    hi = N // 2 if N % 2 == 0 else N // 2 + 1
    return (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:hi]


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


results = []
t = np.arange(N) * DT
T = N * DT
freqs = np.arange(3.0 / T, 1.0 / (0.5 * YEAR), 1.0 / (5 * T))
ls = build_ls(t, freqs)
f_fft = np.fft.rfftfreq(N, d=DT)[1:(N // 2 if N % 2 == 0 else N // 2 + 1)]
band = (f_fft >= 3.0 / T) & (f_fft <= 1.0 / (0.5 * YEAR))
SHAPES = [(1.0, 1.0, 1.0), (2.0, 2.0, 1.0), (0.0, 2.0, 1.0), (0.0, 2.0, 3.0)]

# 1. spectrum kept in the searched band
for shape in SHAPES:
    for sig in (0.5, 1.0):
        red = tk_simulate(psd_shape(*shape), 4000)
        e, _, _, _ = emmanoulopoulos(red.copy(), sig)
        r = fft_periodogram(e).mean(axis=0) / fft_periodogram(tk_simulate(psd_shape(*shape), 4000)).mean(axis=0)
        dev_band = np.abs(np.log(r[band])).max()
        dev_all = np.abs(np.log(r)).max()
        detail = (f"mean periodogram E13/TK in searched band {np.exp(np.log(r[band]).min()):.2f}-"
                  f"{np.exp(np.log(r[band]).max()):.2f}; largest change at any frequency "
                  f"{100 * (np.exp(dev_all) - 1):.0f} %")
        if sig == 0.5 and shape != (2.0, 2.0, 1.0):
            results.append(report(f"spectrum kept, shape {shape}, sigma {sig}", dev_band < np.log(1.10), detail))
        else:
            print(f"[INFO] spectrum, shape {shape}, sigma {sig}: {detail}")

# 2. flux distribution and 3. convergence
for sig in (0.5, 1.0):
    red = tk_simulate(psd_shape(0.0, 2.0, 1.0), 2000)
    _, raw, used, conv = emmanoulopoulos(red, sig)
    lnv = np.log(raw[:200]).ravel()
    ks = stats.kstest(lnv - lnv.mean(), stats.norm(0, sig).cdf)
    results.append(report(f"log-normal values, sigma {sig}", ks.pvalue > 0.01,
                          f"KS p = {ks.pvalue:.2f}; std of ln F = {lnv.std():.3f} (input {sig})"))
    results.append(report(f"convergence, sigma {sig}", conv.mean() >= 0.99,
                          f"{100 * conv.mean():.1f} % converged; median {np.median(used):.0f}, "
                          f"99th percentile {np.percentile(used, 99):.0f} iterations"))

# 4. uniform p under the true E13 null, 5. Gaussian null on E13 data
for shape in [(1.0, 1.0, 1.0), (0.0, 2.0, 1.0)]:
    sig = 0.7
    Pn = ls_power(emmanoulopoulos(tk_simulate(psd_shape(*shape), 20000), sig)[0], ls)
    mu = Pn.mean(axis=0)
    Tn = np.sort((Pn / mu).max(axis=1))
    Xo = emmanoulopoulos(tk_simulate(psd_shape(*shape), 5000), sig)[0]
    Po = ls_power(Xo, ls)
    p = (Tn.size - np.searchsorted(Tn, (Po / mu).max(axis=1), side="left") + 1.0) / (Tn.size + 1.0)
    ks = stats.kstest(p, "uniform")
    results.append(report(f"global p uniform, true E13 null {shape}, sigma {sig}", ks.pvalue > 0.01,
                          f"KS p = {ks.pvalue:.2f}; below 0.0455: {100 * (p < 0.0455).mean():.2f} %"))
    Pg = ls_power(tk_simulate(psd_shape(*shape), 20000), ls)
    mug = Pg.mean(axis=0)
    Tg = np.sort((Pg / mug).max(axis=1))
    pg = (Tg.size - np.searchsorted(Tg, (Po / mug).max(axis=1), side="left") + 1.0) / (Tg.size + 1.0)
    print(f"[INFO] E13 data ({shape}, sigma {sig}) against a Gaussian null of the same PSD: "
          f"below 0.0455: {100 * (pg < 0.0455).mean():.2f} %, below 0.0027: {100 * (pg < 0.0027).mean():.2f} % "
          f"(nominal 4.55 and 0.27; 5000 light curves)")

print(f"\n{sum(results)} of {len(results)} checks passed")
