#!/usr/bin/env python3
"""
q12_expected_r.py

Revision run for the QPO paper (Zahoor's major comment 10): what
correlation r would the out-of-sample test of PKS 0521-36 have given if a
published period were real?

For each claim (period P, cutoff MJD):
  1. Fit A cos(2 pi t / P - phi) + c to the standardised bins before the
     cutoff (as the test does). A is the amplitude a real signal would need
     to explain the pre-cutoff data; it is an upper estimate, since red
     noise alone always gives some amplitude.
  2. Signal-real simulations: red noise (power law of the best-fitting
     index, Timmer & Koenig, 8x longer and cut, same sampling) scaled to the
     residual rms, plus measurement noise with the observed white share,
     plus the sinusoid with amplitude A and phase phi. Each simulated light
     curve is put through the same test: phase refitted before the cutoff,
     Pearson r with the later bins.
  3. Noise-only simulations: the same without the sinusoid.
Reported: observed r, median and 16-84 per cent range of r if the signal is
real, P(r <= r_obs | signal real) and P(r >= r_obs | noise only).
A test can only say a period "fails" if P(r <= r_obs | signal real) is small.

Usage: python q12_expected_r.py PKS0521.csv [--quantity logflux] [--index 0.85] [--K 4000]
Runtime: under a minute. Output: q12_<quantity>.csv
Requires: numpy

Revised 29 Nov 2026: training/test split now as the pipeline (straddling bin
excluded), so r_obs matches Table 8.
"""

import argparse
import csv

import numpy as np

YEAR = 365.25
CLAIMS = [("1.1 yr (Zhang 2021)", 1.1 * YEAR, 59304.0), ("268 d", 268.0, 60187.0),
          ("295 d", 295.0, 60187.0), ("806 d", 806.0, 60187.0)]


def read(path):
    rows = list(csv.DictReader(open(path)))
    fk = [k for k in rows[0] if k.startswith("Photon Flux [")][0]
    ek = [k for k in rows[0] if k.startswith("Photon Flux Error")][0]
    t, f, e = [], [], []
    for r in rows:
        try:
            ee, ff = float(r[ek]), float(r[fk])
        except ValueError:
            continue
        t.append(float(r["MET"]) / 86400.0 + 51910.0)
        f.append(ff)
        e.append(ee)
    return np.array(t), np.array(f), np.array(e)


def fit_phase(t, x, P):
    w = 2 * np.pi / P
    M = np.column_stack([np.cos(w * t), np.sin(w * t), np.ones_like(t)])
    c, *_ = np.linalg.lstsq(M, x, rcond=None)
    return np.hypot(c[0], c[1]), np.arctan2(c[1], c[0]), c


def split(t, cut):
    """As the pipeline: training bins end before the cutoff, test bins start
    after it; a bin that straddles the cutoff is used in neither."""
    dt = float(np.median(np.diff(t)))
    return t + dt <= cut + 1e-6, t >= cut


def test_r(t, x, P, cut):
    pre, post = split(t, cut)
    _, _, c = fit_phase(t[pre], x[pre], P)
    w = 2 * np.pi / P
    pred = c[0] * np.cos(w * t[post]) + c[1] * np.sin(w * t[post])
    return np.corrcoef(pred, x[post])[0, 1]


def red_noise(rng, n_grid, dt, beta, m, stretch=8):
    L = stretch * n_grid
    f = np.fft.rfftfreq(L, d=dt)[1:]
    amp = np.sqrt(0.5 * f ** (-beta))
    spec = np.zeros((m, f.size + 1), complex)
    spec[:, 1:] = rng.standard_normal((m, f.size)) * amp + 1j * rng.standard_normal((m, f.size)) * amp
    x = np.fft.irfft(spec, n=L, axis=1)
    s = (L - n_grid) // 2
    x = x[:, s:s + n_grid]
    x -= x.mean(1, keepdims=True)
    return x / x.std(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--quantity", choices=["flux", "logflux"], default="logflux")
    ap.add_argument("--index", type=float, default=0.85, help="best power-law index of the source")
    ap.add_argument("--K", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261129)
    a = ap.parse_args()
    t, f, e = read(a.csv)
    q, qe = (f, e) if a.quantity == "flux" else (np.log(f), e / f)
    dt = float(np.median(np.diff(t)))
    gi = np.round((t - t[0]) / dt).astype(int)
    n_grid = gi.max() + 1
    mu, sd = q.mean(), q.std()
    x = (q - mu) / sd
    es = qe / sd
    wfrac = float(np.mean(es ** 2))
    rng = np.random.default_rng(a.seed)
    rows = []
    print(f"{a.quantity}: {t.size} bins, white share {wfrac:.3f}, noise PL {a.index}\n")
    print(f"{'claim':<22}{'A/rms':>7}{'r obs':>7}{'r if real: median [16,84]':>30}"
          f"{'P(r<=obs|real)':>16}{'P(r>=obs|noise)':>17}")
    for name, P, cut in CLAIMS:
        pre, _ = split(t, cut)
        A, phi, c = fit_phase(t[pre], x[pre], P)
        resid = x[pre] - (c[0] * np.cos(2 * np.pi * t[pre] / P) + c[1] * np.sin(2 * np.pi * t[pre] / P) + c[2])
        s_res = resid.std()
        r_obs = test_r(t, x, P, cut)
        sig = A * np.cos(2 * np.pi * t / P - phi)
        R = red_noise(rng, n_grid, dt, a.index, 2 * a.K)[:, gi]
        R = R / R.std(1, keepdims=True)
        red_scale = np.sqrt(max(s_res ** 2 - wfrac, 1e-6))
        noise = red_scale * R + rng.standard_normal(R.shape) * es
        rr_sig = np.array([test_r(t, noise[k] + sig, P, cut) for k in range(a.K)])
        rr_0 = np.array([test_r(t, noise[a.K + k], P, cut) for k in range(a.K)])
        med, lo, hi = np.median(rr_sig), *np.percentile(rr_sig, [16, 84])
        p_real, p_noise = np.mean(rr_sig <= r_obs), np.mean(rr_0 >= r_obs)
        print(f"{name:<22}{A / s_res:>7.2f}{r_obs:>7.2f}{med:>14.2f} [{lo:.2f}, {hi:.2f}]"
              f"{p_real:>16.3f}{p_noise:>17.3f}")
        rows.append([name, f"{A / s_res:.3f}", f"{r_obs:.3f}", f"{med:.3f}", f"{lo:.3f}", f"{hi:.3f}",
                     f"{p_real:.4f}", f"{p_noise:.4f}"])
    with open(f"q12_{a.quantity}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["claim", "A_over_rms", "r_obs", "r_real_median", "r_real_16", "r_real_84",
                    "P_r_le_obs_if_real", "P_r_ge_obs_if_noise"])
        w.writerows(rows)
    print(f"\nwrote q12_{a.quantity}.csv")


if __name__ == "__main__":
    main()
