#!/usr/bin/env python3
"""
predictive_period_test.py

Out-of-sample test of a published period in a Fermi-LAT Light Curve
Repository CSV. Nothing is searched, so there is no look-elsewhere
effect and no PSD fit can absorb the signal into the null.

  1. Period P is fixed to the published value (--period).
  2. Training data: bins that end before the publication's data cutoff
     (--cutoff_mjd). A sinusoid of period P is fitted to them; this
     fixes the phase.
  3. Test data: bins that start after the cutoff. Statistic r = Pearson
     correlation between the test data and the predicted sinusoid.
     r > 0 means the source kept the predicted rhythm.
  4. Null: red noise with measurement noise and the real gaps, from
     each of 151 PSD shapes (31 power laws, 120 bending power laws).
     Every simulated light curve goes through steps 2 and 3. The bin
     straddling the cutoff is used in neither segment.
  5. Reported p-values: best power law, best bending shape, likelihood
     average over the shapes the full-data fit allows (log-likelihood
     within --delta of the best), the largest p in that set, and the
     largest p over all 151 shapes (the most cautious possible).

Sigma is the one-sided Gaussian equivalent (the test is one-sided).

Requires: numpy, scipy, matplotlib.

Example:
  python predictive_period_test.py lc.csv --period 2.18 --cutoff_mjd 57222.65
"""

import argparse
import csv
import json
import time
from multiprocessing import Pool, cpu_count

import numpy as np
from scipy.stats import norm

YEAR = 365.25
MJD_MET0 = 51910.0  # MET 0 = 2001-01-01 00:00 UTC = MJD 51910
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


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def read_lcr(path):
    rows = list(csv.DictReader(open(path)))
    fk = [k for k in rows[0] if k.startswith("Photon Flux [")][0]
    ek = [k for k in rows[0] if k.startswith("Photon Flux Error")][0]
    met, fl, er = [], [], []
    for r in rows:
        try:
            fl.append(float(r[fk]))
            er.append(float(r[ek]))
        except ValueError:
            raise SystemExit(f"Upper limit at {r['Date(UTC)']}: not handled.")
        met.append(float(r["MET"]))
    return np.array(met) / 86400.0, np.array(fl), np.array(er)


def simulate(rng, psd, m, chunk=4000):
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
        red = standardise(standardise(np.fft.irfft(spec, n=L, axis=1)[:, start:start + n])[:, c["present"]])
        out[done:done + k] = standardise(np.sqrt(1.0 - c["wfrac"]) * red
                                         + rng.standard_normal(red.shape) * c["err_std"])
        done += k
    return out


def fft_periodogram(X):
    c = G["cfg"]
    full = np.arange(c["n_grid"])
    if c["idx"].size < full.size:
        X = np.array([np.interp(full, c["idx"], x) for x in X])
    X = X - X.mean(axis=1, keepdims=True)
    n = full.size
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    return (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:hi]


def statistic(X):
    """Phase from training bins, correlation with the prediction on test bins."""
    c = G["cfg"]
    coef = X[:, c["train"]] @ c["A_pinv"].T  # least squares, all rows at once
    phi = np.arctan2(coef[:, 1], coef[:, 0])
    pred = np.cos(c["w"] * c["t_test"][None, :] - phi[:, None])
    y = X[:, c["test"]]
    y = y - y.mean(axis=1, keepdims=True)
    pred = pred - pred.mean(axis=1, keepdims=True)
    return (y * pred).sum(axis=1) / np.sqrt((y ** 2).sum(axis=1) * (pred ** 2).sum(axis=1))


def w_cells(job):
    cells, m_fit, m_null, seed = job
    rng = np.random.default_rng(seed)
    S, R = [], []
    for cell in cells:
        psd = psd_shape(*cell)
        S.append(fft_periodogram(simulate(rng, psd, m_fit)).mean(axis=0))
        R.append(np.sort(statistic(simulate(rng, psd, m_null))))
    return np.array(S), np.array(R)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--period", type=float, required=True, help="published period [yr]")
    ap.add_argument("--cutoff_mjd", type=float, required=True, help="end of the publication's data")
    ap.add_argument("--quantity", choices=["flux", "logflux"], default="flux")
    ap.add_argument("--mfit", type=int, default=2000)
    ap.add_argument("--mnull", type=int, default=20000)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--delta", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=20261118)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--label", type=str, default="")
    ap.add_argument("--out", type=str, default="predictive")
    a = ap.parse_args()

    t_day, flux, err = read_lcr(a.csv)
    dt = float(np.median(np.diff(t_day)))
    idx = np.round((t_day - t_day[0]) / dt).astype(int)
    n_grid = idx.max() + 1
    present = np.zeros(n_grid, dtype=bool)
    present[idx] = True
    q, qe = (flux, err) if a.quantity == "flux" else (np.log(flux), err / flux)
    sd = q.std()
    cut = a.cutoff_mjd - MJD_MET0       # cutoff in MET days
    train = t_day + dt <= cut + 1e-6    # bin ends before the cutoff
    test = t_day >= cut                 # bin starts after the cutoff
    tc = t_day + dt / 2.0               # bin centres
    w = 2 * np.pi / (a.period * YEAR)
    A = np.column_stack([np.cos(w * tc[train]), np.sin(w * tc[train]), np.ones(train.sum())])
    G["cfg"] = dict(n_grid=n_grid, dt=dt, stretch=a.stretch, present=present, idx=idx,
                    wfrac=float(np.mean(qe ** 2) / q.var()), err_std=qe / sd,
                    train=train, test=test, t_test=tc[test], w=w,
                    A_train=A, A_pinv=np.linalg.pinv(A))
    nproc = a.nproc or cpu_count()
    ss = np.random.SeedSequence(a.seed).spawn(4 * nproc)
    print(f"{a.label or a.csv}: {a.quantity}; period {a.period} yr; training {train.sum()} bins "
          f"(to MJD {a.cutoff_mjd}), test {test.sum()} bins "
          f"({test.sum() * dt / YEAR:.1f} yr, {test.sum() * dt / YEAR / a.period:.1f} cycles); "
          f"{(~train & ~test).sum()} straddling bin(s) unused", flush=True)

    t0 = time.time()
    parts = [p for p in np.array_split(np.arange(len(CELLS)), 4 * nproc) if p.size]
    with Pool(nproc) as pool:
        res = pool.map(w_cells, [([CELLS[i] for i in p], a.mfit, a.mnull, s)
                                 for p, s in zip(parts, ss)])
    S = np.concatenate([r[0] for r in res])
    R = np.concatenate([r[1] for r in res])
    print(f"simulations done in {time.time() - t0:.0f} s", flush=True)

    x = ((q - q.mean()) / sd)[None, :]
    r_obs = float(statistic(x)[0])
    G_I = fft_periodogram(x)
    Am = G_I @ (1.0 / S).T / G_I.shape[1]
    logL = (-np.log(S).sum(axis=1)[None, :] - G_I.shape[1] * np.log(Am))[0]
    pc = np.array([a.mnull - np.searchsorted(Rc, r_obs, side="left") for Rc in R])
    pc = (pc + 1.0) / (a.mnull + 1.0)
    d = logL.max() - logL
    keep = d < a.delta
    wgt = np.exp(-d[keep])
    c_pl = int(logL[:N_PL].argmax())
    c_best = int(logL.argmax())
    res = {
        f"best power law ({cell_name(CELLS[c_pl])})": pc[c_pl],
        f"best overall ({cell_name(CELLS[c_best])})": pc[c_best],
        f"likelihood average over {keep.sum()} allowed shapes": float((wgt * pc[keep]).sum() / wgt.sum()),
        "largest p among allowed shapes": float(pc[keep].max()),
        f"largest p over all 151 shapes ({cell_name(CELLS[int(pc.argmax())])})": float(pc.max()),
    }
    # phase and predicted maxima from the training fit
    cf = x[:, train] @ G["cfg"]["A_pinv"].T
    phi = float(np.arctan2(cf[0, 1], cf[0, 0]))
    t_max0 = phi / w                                       # MET days of a maximum
    k0 = np.ceil((cut - t_max0) / (a.period * YEAR))
    maxima_mjd = [t_max0 + (k0 + i) * a.period * YEAR + MJD_MET0 for i in range(6)]
    maxima_yr = [2000.0 + (m - 51544.5) / YEAR for m in maxima_mjd]
    print(f"\ncorrelation of post-claim data with the predicted cycle: r = {r_obs:.3f}")
    print("predicted maxima after the cutoff (from training phase): "
          + ", ".join(f"{y:.2f}" for y in maxima_yr if y < 2000 + (t_day[-1] + dt + MJD_MET0 - 51544.5) / YEAR))
    print(f"\n{'null':66s} {'p':>9s} {'sigma (1-sided)':>16s}")
    out = {"label": a.label, "quantity": a.quantity, "period": a.period, "cutoff_mjd": a.cutoff_mjd,
           "n_train": int(train.sum()), "n_test": int(test.sum()), "r_obs": r_obs,
           "predicted_maxima_year": maxima_yr, "p_floor": 1.0 / (a.mnull + 1), "results": {}}
    for k, p in res.items():
        s = float(norm.isf(p))
        print(f"{k:66s} {p:9.2e} {s:16.2f}")
        out["results"][k] = {"p": float(p), "sigma_one_sided": s}
    json.dump(out, open(f"{a.out}.json", "w"), indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    yrs = 2000.0 + (tc + MJD_MET0 - 51544.5) / YEAR
    ax = axes[0]
    xs = x[0]
    for sel, col, lab in ((train, "#1f77b4", "before the claim (sets the phase)"),
                          (test, "#d62728", "after the claim (test)")):
        ax.errorbar(yrs[sel], xs[sel], yerr=G["cfg"]["err_std"][sel], fmt="o", ms=3, color=col,
                    lw=0.7, label=lab)
    tt = np.linspace(tc[0], tc[-1], 2000)
    amp = np.hypot(cf[0, 0], cf[0, 1])
    ax.plot(2000.0 + (tt + MJD_MET0 - 51544.5) / YEAR, cf[0, 2] + amp * np.cos(w * tt - phi),
            color="k", lw=1, label=f"{a.period} yr cycle fitted to pre-claim data")
    ax.axvline(2000.0 + (a.cutoff_mjd - 51544.5) / YEAR, color="0.4", ls="--", lw=1)
    ax.set_ylabel(f"standardised {'flux' if a.quantity == 'flux' else 'ln flux'}")
    ax.set_xlabel("Year")
   # ax.set_title(a.label, fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    #ax.grid(alpha=0.25)
    ax = axes[1]
    for c, col in ((c_pl, "#d62728"), (c_best, "#2ca02c"), (int(pc.argmax()), "0.4")):
        ax.hist(R[c], bins=60, histtype="step", density=True, color=col,
                label=f"null: {cell_name(CELLS[c])}")
    ax.axvline(r_obs, color="k", lw=1.5, label=f"observed r = {r_obs:.2f}")
    ax.set_xlabel("Correlation between post-claim data and predicted cycle")
    ax.set_ylabel("Density")
    ax.legend(fontsize=8)
    #ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{a.out}.png", dpi=160)
    print(f"wrote {a.out}.json, {a.out}.png")


if __name__ == "__main__":
    main()
