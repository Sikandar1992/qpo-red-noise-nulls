#!/usr/bin/env python3
"""
check_delcgen.py

Cross-check of the vectorised Emmanoulopoulos generator in
analyse_lat_qpo_emp.py against an independent implementation, the
corrected Python 3 DELCgen (Connolly 2016).

For one source:
  1. Read the LCR CSV that q02 wrote (upper-limit bins become gaps).
  2. Take the best-fit PSD shape from the existing analyse_lat_qpo JSON
     (--json, default qpo_batch_monthly_flux/runs/<name>.json), so the
     null shape is the same as in 'bpl_fit'.
  3. Simulate n light curves with DELCgen.Simulate_DE_Lightcurve on the
     FULL even grid (no gaps), bending power law with that shape and a
     log-normal flux distribution with the intrinsic width
     sigma_ln^2 = var(ln F) - mean((dF/F)^2).
  4. As in analyse_lat_qpo*.py: standardise, scale to sqrt(1 - w), add
     per-bin Gaussian measurement noise from the reported errors,
     remove the gap bins, standardise.
  5. Statistic T = max over trial periods (0.5 yr to length/3) of
     Lomb-Scargle power / mean simulated power. p = fraction of
     simulations with T >= T_obs (global, uncalibrated: compare with
     'bpl_fit' of the analyse scripts).

Prints p(DELCgen) with its binomial error next to the bpl_fit p of the
Gaussian run (--json) and, if given, of the E13 run (--json-emp).

--gen chooses the generator for step 3 (same steps 1, 2, 4, 5):
  delcgen  DELCgen.Simulate_DE_Lightcurve (default)
  emp      the vectorised E13 generator of analyse_lat_qpo_emp.py (copied
           here), Timmer & Koenig on a grid `stretch` times longer
  tk       plain Timmer & Koenig (Gaussian), as analyse_lat_qpo.py
so all three can be compared at the same shape with the same number of
simulations.

Usage:
  python check_delcgen.py qpo_batch_monthly_flux/csv/J1555.7+1111.csv \
      --json qpo_batch_monthly_flux/runs/J1555.7+1111.json \
      --json-emp emp_test_J1555.7+1111.json --nsim 5000 --nproc 8

Requires: numpy, scipy, DELCgen.py (Python 3 version) in this folder.
"""

import argparse
import csv
import json
import os
import re
import time
from multiprocessing import Pool

import numpy as np
import scipy.stats as st

YEAR = 365.25
G = {}


def read_lcr(path):
    rows = list(csv.DictReader(open(path)))
    fk = [k for k in rows[0] if k.startswith("Photon Flux [")][0]
    ek = [k for k in rows[0] if k.startswith("Photon Flux Error")][0]
    met, fl, er = [], [], []
    for r in rows:
        try:
            e = float(r[ek]); f = float(r[fk])
        except ValueError:
            continue                      # upper limit -> gap
        met.append(float(r["MET"])); fl.append(f); er.append(e)
    return np.array(met) / 86400.0, np.array(fl), np.array(er)


def parse_shape(name):
    """'PL 1.3' or 'BPL 0.5->2.5, bend 1 yr' -> (a_low, a_high, bend_yr)."""
    m = re.match(r"PL ([\d.]+)$", name.strip())
    if m:
        a = float(m.group(1))
        return a, a, 1.0
    m = re.match(r"BPL ([\d.]+)->([\d.]+), bend ([\d.]+) yr", name.strip())
    if not m:
        raise SystemExit(f"cannot parse PSD shape '{name}'")
    return float(m.group(1)), float(m.group(2)), float(m.group(3))


def build_ls(t, freqs):
    w = 2.0 * np.pi * freqs[:, None]
    tau = np.arctan2(np.sin(2 * w * t).sum(axis=1), np.cos(2 * w * t).sum(axis=1)) / (2.0 * w[:, 0])
    arg = w * (t[None, :] - tau[:, None])
    C, S = np.cos(arg), np.sin(arg)
    return C, S, (C ** 2).sum(axis=1), (S ** 2).sum(axis=1)


def ls_power(X):
    C, S, CC, SS = G["ls"]
    return 0.5 * ((X @ C.T) ** 2 / CC + (X @ S.T) ** 2 / SS)


def standardise(x):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / x.std(axis=-1, keepdims=True)


def tk_block(rng, k):
    c = G["cfg"]
    n, dt, stretch = c["present"].size, c["dt"], c["stretch"]
    L = int(stretch * n); L += L % 2
    f = np.fft.rfftfreq(L, d=dt)[1:]
    a_low, a_high, pb = c["shape"]
    if a_low == a_high:
        psd = f ** (-a_high)
    else:
        fb = 1.0 / (pb * YEAR)
        psd = f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))
    amp = np.sqrt(0.5 * psd)
    spec = np.zeros((k, f.size + 1), dtype=complex)
    spec[:, 1:] = rng.standard_normal((k, f.size)) * amp + 1j * rng.standard_normal((k, f.size)) * amp
    spec[:, -1] = spec[:, -1].real
    start = (L - n) // 2
    return standardise(np.fft.irfft(spec, n=L, axis=1)[:, start:start + n])


def e13_block(rng, red_full, n_iter=200):
    """Same algorithm as emmanoulopoulos() in analyse_lat_qpo_emp.py."""
    c = G["cfg"]
    k, n = red_full.shape
    target = np.abs(np.fft.rfft(red_full, axis=1))
    v = np.exp(c["sig_ln"] * rng.standard_normal((k, n)))
    v_sorted = np.sort(v, axis=1)
    s = np.take_along_axis(v, np.argsort(rng.random((k, n)), axis=1), axis=1)
    ranks_old = None
    active = np.ones(k, dtype=bool)
    for it in range(n_iter):
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        X = np.fft.rfft(s[idx], axis=1)
        y = np.fft.irfft(target[idx] * np.exp(1j * np.angle(X)), n=n, axis=1)
        ranks = np.argsort(np.argsort(y, axis=1), axis=1)
        s[idx] = np.take_along_axis(v_sorted[idx], ranks, axis=1)
        if ranks_old is not None:
            same = np.all(ranks == ranks_old[idx], axis=1)
            active[idx[same]] = False
        if ranks_old is None:
            ranks_old = np.zeros((k, n), dtype=ranks.dtype)
        ranks_old[idx] = ranks
    return s


def worker_vec(seeds):
    c = G["cfg"]
    rng = np.random.default_rng(int(seeds[0]))
    k = len(seeds)
    red = tk_block(rng, k)
    z = standardise(e13_block(rng, red)) if c["gen"] == "emp" else red
    x = np.sqrt(1.0 - c["wfrac"]) * z + rng.standard_normal(z.shape) * c["err_std_full"][None, :]
    return standardise(x[:, c["present"]])


def worker(seeds):
    import warnings
    warnings.filterwarnings("ignore")
    import matplotlib
    matplotlib.use("Agg")
    import DELCgen as D
    c = G["cfg"]
    lc = D.Lightcurve(c["t_full"], c["f_full"], c["dt"], errors=c["e_full"])
    out = np.empty((len(seeds), c["present"].sum()))
    for i, sd in enumerate(seeds):
        sim = D.Simulate_DE_Lightcurve(D.BendingPL, c["psd"], st.lognorm, (c["sig_ln"], 0, 1.0),
                                       lightcurve=lc, randomSeed=int(sd), RedNoiseL=c["rnl"])
        z = standardise(np.asarray(sim.flux, float))
        rng = np.random.default_rng(int(sd) + 7919)
        x = np.sqrt(1.0 - c["wfrac"]) * z + rng.standard_normal(z.size) * c["err_std_full"]
        out[i] = standardise(x[c["present"]])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--json", default="", help="analyse_lat_qpo JSON (default: qpo_batch_monthly_flux/runs/<name>.json)")
    ap.add_argument("--json-emp", default="", help="analyse_lat_qpo_emp JSON, for comparison")
    ap.add_argument("--nsim", type=int, default=5000)
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--rednoise", type=int, default=100, help="DELCgen RedNoiseL")
    ap.add_argument("--pmin", type=float, default=0.5)
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--oversample", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--gen", choices=["delcgen", "emp", "tk"], default="delcgen")
    ap.add_argument("--stretch", type=int, default=8, help="TK lengthening for --gen emp/tk")
    a = ap.parse_args()

    name = os.path.splitext(os.path.basename(a.csv))[0]
    jfile = a.json or os.path.join("qpo_batch_monthly_flux", "runs", name + ".json")
    js = json.load(open(jfile))
    a_low, a_high, pb = parse_shape(js["best_overall"])

    t_day, flux, err = read_lcr(a.csv)
    dt = float(np.median(np.diff(t_day)))
    idx = np.round((t_day - t_day[0]) / dt).astype(int)
    n = idx.max() + 1
    present = np.zeros(n, bool)
    present[idx] = True
    full = np.arange(n)
    f_full = np.interp(full, idx, flux)        # only used by DELCgen for mean / max
    e_full = np.interp(full, idx, err)
    sd = flux.std()
    wfrac = float(np.mean(err ** 2) / flux.var())
    var_ln = float(np.log(flux).var() - np.mean((err / flux) ** 2))
    if var_ln <= 0 or wfrac >= 1:
        raise SystemExit("no measurable intrinsic variability")
    sig_ln = np.sqrt(var_ln)
    Ttot = n * dt
    freqs = np.arange(a.cycles / Ttot, 1.0 / (a.pmin * YEAR), 1.0 / (a.oversample * Ttot))
    t = idx * dt
    G["ls"] = build_ls(t, freqs)
    # BendingPL(v, A, v_bend, a_low, a_high, c): v in 1/day
    psd = (1.0, 1.0 / (pb * YEAR), a_low, a_high, 0.0)
    G["cfg"] = dict(t_full=full * dt, f_full=f_full, e_full=e_full, dt=dt, present=present,
                    psd=psd, sig_ln=sig_ln, wfrac=wfrac, err_std_full=e_full / sd, rnl=a.rednoise,
                    gen=a.gen, stretch=a.stretch, shape=(a_low, a_high, pb))

    print(f"{name}: {present.sum()} of {n} bins, {n - present.sum()} gaps; shape {js['best_overall']}; "
          f"sigma(ln F) = {sig_ln:.3f}; white fraction {100 * wfrac:.1f} %; {a.nsim} simulations with {a.gen}",
          flush=True)
    t0 = time.time()
    seeds = a.seed + np.arange(a.nsim)
    parts = [p for p in np.array_split(seeds, 8 * a.nproc) if p.size]
    with Pool(a.nproc) as pool:
        X = np.concatenate(pool.map(worker if a.gen == "delcgen" else worker_vec, parts))
    print(f"simulated in {time.time() - t0:.0f} s", flush=True)

    P = ls_power(X)
    mu = P.mean(axis=0)
    Tsim = (P / mu).max(axis=1)
    x = standardise(flux)[None, :]
    Pobs = ls_power(x)[0]
    Zobs = Pobs / mu
    j = int(Zobs.argmax())
    Tobs = Zobs[j]
    k = int((Tsim >= Tobs).sum())
    p = (k + 1.0) / (a.nsim + 1.0)
    perr = np.sqrt(p * (1 - p) / a.nsim)

    print(f"\nPeak period {1.0 / freqs[j] / YEAR:.2f} yr")
    print(f"{'generator':38s} {'bpl_fit p':>10s}")
    print(f"{a.gen + ' (this run)':38s} {p:10.2e}  +- {perr:.1e}  ({k} of {a.nsim} exceed)")
    print(f"{'Gaussian, analyse_lat_qpo.py':38s} {js['results']['bpl_fit']['p']:10.2e}")
    if a.json_emp and os.path.exists(a.json_emp):
        je = json.load(open(a.json_emp))
        same = je["best_overall"] == js["best_overall"]
        print(f"{'E13 vectorised, analyse_lat_qpo_emp.py':38s} {je['results']['bpl_fit']['p']:10.2e}"
              + ("" if same else f"  (its best shape: {je['best_overall']})"))


if __name__ == "__main__":
    main()
