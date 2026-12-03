#!/usr/bin/env python3
"""
validate_components.py

Independent checks of the building blocks used in qpo_null_final.py.
Each check prints PASS or FAIL with the number it is based on.

  1. Simulator: the mean periodogram of simulated light curves follows
     the input PSD (power law and bending power law).
  2. Lomb-Scargle: the hand-written vectorised periodogram agrees with
     astropy's LombScargle.
  3. Normalisation: white noise gives mean Lomb-Scargle power of 1.
  4. Significance: with the true noise model as null, the global
     p-values are uniform (Kolmogorov-Smirnov test).
  5. PSD fit: the Whittle grid fit recovers the input shape.
  6. Injection: a pure sinusoid is recovered at the injected period.

Requires: numpy, scipy, astropy.
"""

import numpy as np
from astropy.timeseries import LombScargle
from scipy import stats

YEAR = 365.25
DT = 28.0
N = 235
rng = np.random.default_rng(7)


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def tk_simulate(psd, n, dt, m, stretch, std=True):
    L = int(stretch * n)
    L += L % 2
    f = np.fft.rfftfreq(L, d=dt)[1:]
    amp = np.sqrt(0.5 * psd(f))
    spec = np.zeros((m, f.size + 1), dtype=complex)
    re = rng.standard_normal((m, f.size)) * amp
    im = rng.standard_normal((m, f.size)) * amp
    im[:, -1] = 0.0
    spec[:, 1:] = re + 1j * im
    start = (L - n) // 2
    x = np.fft.irfft(spec, n=L, axis=1)[:, start:start + n]
    return standardise(x) if std else x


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
    n = X.shape[1]
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    return (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:hi]


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return ok


results = []
t = np.arange(N) * DT
T = N * DT
freqs = np.arange(3.0 / T, 1.0 / (0.5 * YEAR), 1.0 / (5 * T))
ls = build_ls(t, freqs)

# 1. simulator follows the input PSD (no cutting, no standardising)
n_long = 2048
f_long = np.fft.rfftfreq(n_long, d=DT)[1:n_long // 2]
for shape in [(1.5, 1.5, 1.0), (0.0, 2.0, 1.0), (1.0, 3.0, 2.0)]:
    x = tk_simulate(psd_shape(*shape), n_long, DT, 4000, stretch=1, std=False)
    mean_I = fft_periodogram(x).mean(axis=0)
    model = psd_shape(*shape)(f_long)
    ratio = np.log(mean_I / model)
    dev = np.abs(ratio - ratio.mean()).max()
    results.append(report(f"simulator PSD shape {shape}", dev < 0.12,
                          f"largest deviation of mean periodogram from input = {100 * dev:.1f} % "
                          f"(expected scatter about {100 / np.sqrt(4000) * 3:.0f} %)"))

# 2. Lomb-Scargle against astropy
X = tk_simulate(psd_shape(1.0, 1.0, 1.0), N, DT, 20, stretch=8)
ours = ls_power(X, ls)
theirs = np.array([LombScargle(t, x, fit_mean=False, center_data=False,
                               normalization="psd").power(freqs, method="slow") for x in X])
rel = np.abs(ours / theirs - 1).max()
results.append(report("Lomb-Scargle vs astropy", rel < 1e-8, f"largest relative difference = {rel:.1e}"))

# 3. white-noise normalisation
Pw = ls_power(standardise(rng.standard_normal((20000, N))), ls)
results.append(report("white-noise mean power", abs(Pw.mean() - 1) < 0.01,
                      f"mean power = {Pw.mean():.4f} (expected 1)"))

# 4. global p-values uniform under the true null
for shape in [(1.0, 1.0, 1.0), (0.0, 2.0, 1.0)]:
    Pn = ls_power(tk_simulate(psd_shape(*shape), N, DT, 20000, stretch=8), ls)
    mu = Pn.mean(axis=0)
    Tn = np.sort((Pn / mu).max(axis=1))
    Po = ls_power(tk_simulate(psd_shape(*shape), N, DT, 5000, stretch=8), ls)
    p = (Tn.size - np.searchsorted(Tn, (Po / mu).max(axis=1), side="left") + 1.0) / (Tn.size + 1.0)
    ks = stats.kstest(p, "uniform")
    results.append(report(f"global p uniform, true null {shape}", ks.pvalue > 0.01,
                          f"KS p = {ks.pvalue:.2f}; fraction below 0.0455 = "
                          f"{100 * (p < 0.0455).mean():.2f} % (nominal 4.55)"))

# 5. Whittle grid fit recovers the input shape
PL_CELLS = [(round(b, 2), round(b, 2), 1.0) for b in np.arange(0.0, 3.01, 0.1)]
BPL_CELLS = [(al, ah, pb) for al in (0.0, 0.5, 1.0, 1.5) for ah in (1.5, 2.0, 2.5, 3.0)
             if ah - al >= 0.5 for pb in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)]
CELLS = PL_CELLS + BPL_CELLS
S = np.array([fft_periodogram(tk_simulate(psd_shape(*c), N, DT, 1500, stretch=8)).mean(axis=0)
              for c in CELLS])


def fit(X):
    I = fft_periodogram(X)
    A = I @ (1.0 / S).T / I.shape[1]
    return -np.log(S).sum(axis=1)[None, :] - I.shape[1] * np.log(A)


logL = fit(tk_simulate(psd_shape(1.0, 1.0, 1.0), N, DT, 3000, stretch=8))
beta = np.array([PL_CELLS[i][1] for i in logL[:, :len(PL_CELLS)].argmax(axis=1)])
results.append(report("fit recovers power-law index 1.0", abs(np.median(beta) - 1.0) <= 0.1,
                      f"median fitted index = {np.median(beta):.2f}, scatter = {beta.std():.2f}"))
logL = fit(tk_simulate(psd_shape(0.0, 2.0, 1.0), N, DT, 3000, stretch=8))
best = logL.argmax(axis=1)
bent = best >= len(PL_CELLS)
pbs = np.array([CELLS[i][2] for i in best[bent]])
results.append(report("fit recovers a 0->2 bend at 1 yr",
                      bent.mean() > 0.95 and 0.5 <= np.median(pbs) <= 2.0,
                      f"bending shape chosen in {100 * bent.mean():.1f} %; median bend period = "
                      f"{np.median(pbs):.2f} yr; 16-84 % range {np.percentile(pbs, 16):.2f}-"
                      f"{np.percentile(pbs, 84):.2f} yr"))

# 6. injected sinusoid is recovered at the right period
for per in (1.2, 2.2):
    x = standardise(np.sin(2 * np.pi * t / (per * YEAR) + 0.3)[None, :])
    found = 1.0 / freqs[ls_power(x, ls).argmax()] / YEAR
    results.append(report(f"sinusoid of {per} yr", abs(found - per) / per < 0.03,
                          f"recovered period = {found:.3f} yr"))

print(f"\n{sum(results)} of {len(results)} checks passed")
