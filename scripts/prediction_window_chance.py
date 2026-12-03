#!/usr/bin/env python3
"""
prediction_window_chance.py

How often does a light curve with NO periodicity pass the predicted-maximum
check of Penil et al. (2026, MNRAS 550, stag1141, Section 8.1)?

Their rule (Section 8.1): for each predicted maximum t_pred, take a window
[t_pred - W, t_pred + W] with W = 0.20 T; the prediction is evaluable if the
window holds at least 2 measurements; the observed peak t_obs is "the maximum
flux within the window"; the prediction is compatible if
|t_obs - t_pred| <= max(60 d, 0.20 T).

Two readings are simulated:

  literal : t_obs = maximum inside the +-0.20 T window. Then
            |t_obs - t_pred| <= 0.20 T always, so every evaluable prediction
            passes. Included as a check (expected pass rate 1.0).
  cycle   : t_obs = maximum over the cycle that contains the prediction,
            [t_pred - T/2, t_pred + T/2]; pass if it lies within the
            tolerance. This is our inference of what produced their
            Table A7; the paper does not state it.

Light curves: 18 yr of 30-d bins, red noise (Timmer & Koenig 1995) with no
periodic signal, optionally with white measurement noise. Predictions fall in
the last 6 yr (the data added after the original 12-yr analyses), spaced by T,
with a random phase.

Outputs: per-prediction pass rate, the chance that all predictions of a
PG 1553+113-like case pass (3 predictions, T = 2.2 yr), and the binomial
probability of 19 or fewer passes out of 59 at the simulated pass rate.

Requires: numpy, scipy.

Example:
  python prediction_window_chance.py --nsim 20000
"""

import argparse

import numpy as np
from scipy.stats import binom

YEAR = 365.25


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def tk_simulate(rng, psd, n, dt, m, stretch=8):
    L = int(stretch * n)
    L += L % 2
    f = np.fft.rfftfreq(L, d=dt)[1:]
    amp = np.sqrt(0.5 * psd(f))
    spec = np.zeros((m, f.size + 1), dtype=complex)
    spec[:, 1:] = rng.standard_normal((m, f.size)) * amp + 1j * rng.standard_normal((m, f.size)) * amp
    spec[:, -1] = spec[:, -1].real
    start = (L - n) // 2
    x = np.fft.irfft(spec, n=L, axis=1)[:, start:start + n]
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def run(rng, psd, T_yr, nsim, white, years=18.0, test_years=6.0, dt=30.0):
    n = int(round(years * YEAR / dt))
    t = (np.arange(n) + 0.5) * dt
    T = T_yr * YEAR
    tol = max(60.0, 0.20 * T)
    W = 0.20 * T
    t_start = (years - test_years) * YEAR
    t_end = n * dt
    X = tk_simulate(rng, psd, n, dt, nsim)
    if white > 0:
        X = np.sqrt(1 - white) * X + np.sqrt(white) * rng.standard_normal(X.shape)

    n_eval = n_pass_cycle = n_pass_lit = 0
    all_pass = []
    for i in range(nsim):
        t0 = t_start + rng.uniform(0, T)
        preds = np.arange(t0, t_end, T)
        ok_all = True
        n_here = 0
        for tp in preds:
            win = np.abs(t - tp) <= W
            if win.sum() < 2:
                continue
            n_here += 1
            n_eval += 1
            # literal reading
            j = np.where(win)[0][np.argmax(X[i, win])]
            n_pass_lit += abs(t[j] - tp) <= tol
            # cycle reading
            cyc = np.abs(t - tp) <= T / 2
            j = np.where(cyc)[0][np.argmax(X[i, cyc])]
            p = abs(t[j] - tp) <= tol
            n_pass_cycle += p
            ok_all &= bool(p)
        if n_here:
            all_pass.append((n_here, ok_all))
    return n_eval, n_pass_lit / n_eval, n_pass_cycle / n_eval, all_pass


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nsim", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261117)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    noises = [("PL 1.0", (1.0, 1.0, 1.0), 0.0), ("PL 1.3", (1.3, 1.3, 1.0), 0.0),
              ("PL 1.3 + 15% white noise", (1.3, 1.3, 1.0), 0.15), ("PL 2.0", (2.0, 2.0, 1.0), 0.0),
              ("BPL 0->2, bend 1 yr", (0.0, 2.0, 1.0), 0.0)]
    periods = [1.5, 2.2, 3.0]
    print(f"{'noise':28s} {'T [yr]':>6s} {'literal':>8s} {'cycle':>7s} {'n preds':>8s}")
    rates = {}
    for name, shape, white in noises:
        for T in periods:
            ne, lit, cyc, allp = run(rng, psd_shape(*shape), T, a.nsim, white)
            rates[(name, T)] = (cyc, allp)
            print(f"{name:28s} {T:6.1f} {lit:8.3f} {cyc:7.3f} {ne:8d}")

    print("\nPG 1553+113-like case (T = 2.2 yr): chance that ALL predictions in the 6-yr test pass")
    for name, _, _ in noises:
        cyc, allp = rates[(name, 2.2)]
        three = [ok for k, ok in allp if k == 3]
        print(f"  {name:28s} per prediction {cyc:.3f}; all 3 pass in {np.mean(three):.3f} "
              f"of {len(three)} light curves with 3 evaluable predictions")

    print("\nPopulation: 19 or fewer passes out of 59 predictions, binomial at the simulated rate")
    for name, _, _ in noises:
        for T in periods:
            p = rates[(name, T)][0]
            print(f"  {name:28s} T={T:.1f}: expected {59 * p:5.1f} passes; "
                  f"P(X<=19) = {binom.cdf(19, 59, p):.3f}, P(X>=19) = {binom.sf(18, 59, p):.3f}")


if __name__ == "__main__":
    main()
