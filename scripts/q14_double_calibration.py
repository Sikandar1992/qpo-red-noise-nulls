#!/usr/bin/env python3
"""
q14_double_calibration.py

Referee M3: a second-level calibration of the observed PG 1553+113 p-value
with a rule fixed in advance, and the free-index version of Table 5.

1. Builds the pipeline's null bank and first-level calibration for the
   template light curve (as q10).
2. Runs the pipeline on the real light curve: observed PL-fit and BPL-avg p,
   and the Whittle log-likelihood of every grid shape.
3. For every grid shape within Delta lnL < DELTA of the best fit to the data,
   simulates K noise light curves with that shape (template sampling, errors,
   white-noise share, sigma_lnF) and runs the full pipeline on them.
   p2(shape) = fraction with p <= observed p.
4. Pre-defined combination, the same rule as BPL-avg one level up:
   p2_avg = sum_c w_c p2(c) / sum_c w_c, w_c = exp(-(lnL_max - lnL_c)) from the
   data fit; also the most conservative p2_sup = max_c p2(c), and p2 at the
   Table 5 shapes (simulated in addition if outside the allowed set).

Output: q14_<label>_cells.csv (one row per shape), q14_<label>_summary.json
Usage:  python q14_double_calibration.py LC.csv --label fixed_flux [--quantity logflux]
Runtime: about 15-25 min per light curve on 2 cores (bank 20000, ncal 8000,
         K 4000 per allowed shape).
Requires: numpy, scipy
"""

import argparse
import csv
import json
import time
from multiprocessing import Pool, cpu_count

import numpy as np


YEAR = 365.25
P2SIG, P3SIG = 0.0455, 0.0027
PL_CELLS = [(round(b, 2), round(b, 2), 1.0) for b in np.arange(0.0, 3.01, 0.1)]
BPL_CELLS = [(al, ah, pb) for al in (0.0, 0.5, 1.0, 1.5) for ah in (1.5, 2.0, 2.5, 3.0)
             if ah - al >= 0.5 for pb in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)]
CELLS = PL_CELLS + BPL_CELLS
N_PL = len(PL_CELLS)
TRUTHS = [(1.0, 1.0, 1.0), (1.5, 1.5, 1.0), (2.0, 2.0, 1.0), (0.0, 2.0, 1.0),
          (0.0, 2.0, 3.0), (0.5, 2.0, 3.0), (0.3, 2.2, 1.7),
          (1.4, 1.4, 1.0), (0.0, 1.5, 10.0), (1.2, 1.2, 1.0)]   # 7-9: PG 1553+113 fits
METHODS = ["oracle", "pl_fit", "bpl_fit", "pl_cal", "bpl_cal", "bpl_avg", "bpl_sup"]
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


def read_lcr(path, ul_mode):
    rows = list(csv.DictReader(open(path)))
    fk = [k for k in rows[0] if k.startswith("Photon Flux [")][0]
    ek = [k for k in rows[0] if k.startswith("Photon Flux Error")][0]
    met, fl, er = [], [], []
    n_ul = 0
    for r in rows:
        try:
            e, f = float(r[ek]), float(r[fk])
        except ValueError:
            if ul_mode == "gap":
                n_ul += 1
                continue
            raise SystemExit(f"upper limit at {r['Date(UTC)']}: use --upper-limits gap")
        met.append(float(r["MET"]))
        fl.append(f)
        er.append(e)
    return np.array(met) / 86400.0, np.array(fl), np.array(er), n_ul


def emmanoulopoulos(rng, red_full, n_iter, sig_ln):
    k, n = red_full.shape
    target = np.abs(np.fft.rfft(red_full, axis=1))
    z = rng.standard_normal((k, n))
    v = np.exp(sig_ln * z) if G["cfg"].get("pdf", "lognormal") == "lognormal" else z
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


def simulate(rng, psd, m, chunk=2000):
    """As the pipeline: E13 red noise on the full grid, gaps removed,
    scaled to sqrt(1 - w), per-bin measurement noise added, standardised."""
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
        red_full = standardise(np.fft.irfft(spec, n=L, axis=1)[:, start:start + n])
        red = standardise(emmanoulopoulos(rng, red_full, c["emp_iter"], c["sig_ln"])[:, c["present"]])
        x = np.sqrt(1.0 - c["wfrac"]) * red + rng.standard_normal(red.shape) * c["err_std"]
        out[done:done + k] = standardise(x)
        done += k
    return out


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
    """Gap-filled (linear interpolation) periodogram, as the pipeline."""
    c = G["cfg"]
    Xf = X @ c["interp"] if c["interp"] is not None else X
    Xf = Xf - Xf.mean(axis=1, keepdims=True)
    n = c["n_grid"]
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    return (np.abs(np.fft.rfft(Xf, axis=1)) ** 2)[:, 1:hi]


def interp_matrix(idx, n_grid):
    """Matrix M (n_present x n_grid) with x @ M = np.interp(arange(n_grid), idx, x)."""
    M = np.zeros((idx.size, n_grid))
    for g in range(n_grid):
        if g <= idx[0]:
            M[0, g] = 1.0
        elif g >= idx[-1]:
            M[-1, g] = 1.0
        else:
            j = np.searchsorted(idx, g)
            if idx[j] == g:
                M[j, g] = 1.0
            else:
                w = (g - idx[j - 1]) / (idx[j] - idx[j - 1])
                M[j - 1, g], M[j, g] = 1 - w, w
    return M


def whittle(I):
    S = G["S"]
    A = I @ (1.0 / S).T / I.shape[1]
    return -np.log(S).sum(axis=1)[None, :] - I.shape[1] * np.log(A)


def plug_in(Pobs, cell):
    mb = G["T"].shape[1]
    p = np.empty(Pobs.shape[0])
    for c in np.unique(cell):
        idx = np.where(cell == c)[0]
        T = (Pobs[idx] / G["MU"][c]).max(axis=1)
        p[idx] = (mb - np.searchsorted(G["T"][c], T, side="left") + 1.0) / (mb + 1.0)
    return p


def cal_p(table, p):
    return (np.searchsorted(table, p, side="right") + 1.0) / (table.size + 1.0)


def w_bank(job):
    cells, mb, seed = job
    rng = np.random.default_rng(seed)
    out = []
    for cell in cells:
        X = simulate(rng, psd_shape(*cell), mb)
        P = ls_power(X)
        mu = P.mean(axis=0)
        out.append((mu, np.sort((P / mu).max(axis=1)), fft_periodogram(X).mean(axis=0)))
    return out


def w_calib(job):
    idxs, ncal, seed = job
    rng = np.random.default_rng(seed)
    res = []
    for ci in idxs:
        X = simulate(rng, psd_shape(*CELLS[ci]), ncal)
        Pobs = ls_power(X)
        logL = whittle(fft_periodogram(X))
        p_b = np.sort(plug_in(Pobs, logL.argmax(axis=1)))
        p_p = np.sort(plug_in(Pobs, logL[:, :N_PL].argmax(axis=1))) if ci < N_PL else None
        res.append((ci, p_p, p_b))
    return res


def w_truth(job):
    tr, K, seed, delta = job
    rng = np.random.default_rng(seed)
    X = simulate(rng, psd_shape(*tr), K)
    Pobs = ls_power(X)
    logL = whittle(fft_periodogram(X))
    c_pl, c_bpl = logL[:, :N_PL].argmax(axis=1), logL.argmax(axis=1)
    p_pl, p_bpl = plug_in(Pobs, c_pl), plug_in(Pobs, c_bpl)
    CAL_PL, CAL_BPL = G["CAL_PL"], G["CAL_BPL"]
    r = dict(pl_fit=p_pl, bpl_fit=p_bpl,
             pl_cal=np.array([cal_p(CAL_PL[c], p) for c, p in zip(c_pl, p_pl)]),
             bpl_cal=np.array([cal_p(CAL_BPL[c], p) for c, p in zip(c_bpl, p_bpl)]))
    pa, ps = np.empty(K), np.empty(K)
    for i in range(K):
        d = logL[i].max() - logL[i]
        keep = np.where(d < delta)[0]
        pc = np.array([cal_p(CAL_BPL[c], p_bpl[i]) for c in keep])
        w = np.exp(-d[keep])
        pa[i], ps[i] = (w * pc).sum() / w.sum(), pc.max()
    r["bpl_avg"], r["bpl_sup"] = pa, ps
    # oracle: plug-in p-value at the true shape (nan for off-grid truths)
    r["oracle"] = (plug_in(Pobs, np.full(K, CELLS.index(tr))) if tr in CELLS
                   else np.full(K, np.nan))
    dl = logL.max(axis=1) - logL[:, :N_PL].max(axis=1)
    return tr, K, r, float(np.mean(c_bpl >= N_PL)), dl



TABLE5 = [(1.0, 1.0, 1.0), (1.2, 1.2, 1.0), (1.4, 1.4, 1.0), (1.5, 1.5, 1.0),
          (0.5, 2.0, 3.0), (0.0, 1.5, 10.0)]


def pipeline_p(X):
    """PL-fit and BPL-avg p of the pipeline for light curves X (rows)."""
    Pobs = ls_power(X)
    logL = whittle(fft_periodogram(X))
    c_pl, c_bpl = logL[:, :N_PL].argmax(axis=1), logL.argmax(axis=1)
    p_pl, p_bpl = plug_in(Pobs, c_pl), plug_in(Pobs, c_bpl)
    K = X.shape[0]
    pa = np.empty(K)
    for i in range(K):
        d = logL[i].max() - logL[i]
        keep = np.where(d < G["delta"])[0]
        pc = np.array([cal_p(G["CAL_BPL"][c], p_bpl[i]) for c in keep])
        w = np.exp(-d[keep])
        pa[i] = (w * pc).sum() / w.sum()
    return p_pl, pa, logL


def w_cell(job):
    ci, K, seed = job
    rng = np.random.default_rng(seed)
    X = simulate(rng, psd_shape(*CELLS[ci]), K)
    p_pl, pa, _ = pipeline_p(X)
    return ci, p_pl, pa


def sig(p):
    from scipy.stats import norm
    p = min(max(p, 1e-12), 1.0)
    return float(norm.isf(p / 2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--label", required=True)
    ap.add_argument("--upper-limits", choices=["stop", "gap"], default="stop")
    ap.add_argument("--K", type=int, default=4000)
    ap.add_argument("--bank", type=int, default=20000)
    ap.add_argument("--ncal", type=int, default=8000)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--delta", type=float, default=8.0)
    ap.add_argument("--emp-iter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--quantity", choices=["flux", "logflux"], default="flux")
    ap.add_argument("--p-paper", type=float, nargs=2, default=None,
                    help="observed PL-fit and BPL-avg p from the paper (50000 bank), also calibrated")
    a = ap.parse_args()

    t_day, flux, err, n_ul = read_lcr(a.csv, a.upper_limits)
    dt = float(np.median(np.diff(t_day)))
    idx = np.round((t_day - t_day[0]) / dt).astype(int)
    n_grid = idx.max() + 1
    present = np.zeros(n_grid, bool)
    present[idx] = True
    q, qe = (flux, err) if a.quantity == "flux" else (np.log(flux), err / flux)
    sd = q.std()
    wfrac = float(np.mean(qe ** 2) / q.var())
    sig_ln = float(np.sqrt(np.log(flux).var() - np.mean((err / flux) ** 2)))
    freqs = np.arange(3.0 / (n_grid * dt), 1.0 / (0.5 * YEAR), 1.0 / (5.0 * n_grid * dt))
    G["cfg"] = dict(n_grid=n_grid, dt=dt, stretch=a.stretch, present=present, wfrac=wfrac,
                    err_std=qe / sd, sig_ln=sig_ln, emp_iter=a.emp_iter,
                    pdf="lognormal" if a.quantity == "flux" else "normal",
                    interp=interp_matrix(idx, n_grid) if idx.size < n_grid else None)
    G["ls"] = build_ls(idx * dt, freqs)
    G["delta"] = a.delta
    nproc = a.nproc or cpu_count()
    ss = iter(np.random.SeedSequence(a.seed).spawn(4 * len(CELLS) + 8 * nproc + 50))
    print(f"{a.label}: {present.sum()} of {n_grid} bins, white fraction {wfrac:.3f}, sigma(ln F) {sig_ln:.3f}, "
          f"bank {a.bank}, ncal {a.ncal}, K {a.K} per shape", flush=True)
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

    # observed light curve, as the pipeline
    x = (q - q.mean()) / q.std()
    p_pl_obs, pa_obs, logL_obs = pipeline_p(x[None, :])
    p_pl_obs, pa_obs, logL_obs = float(p_pl_obs[0]), float(pa_obs[0]), logL_obs[0]
    d_obs = logL_obs.max() - logL_obs
    allowed = np.where(d_obs < a.delta)[0]
    best = int(np.argmax(logL_obs))
    print(f"observed: PL-fit p {p_pl_obs:.2e} ({sig(p_pl_obs):.2f} sig), BPL-avg p {pa_obs:.2e} "
          f"({sig(pa_obs):.2f} sig); best {cell_name(CELLS[best])}, dlnL over PL "
          f"{logL_obs.max() - logL_obs[:N_PL].max():.2f}; {allowed.size} shapes within dlnL < {a.delta:g}", flush=True)

    sims = sorted(set(allowed.tolist()) | {CELLS.index(c) for c in TABLE5})
    with Pool(nproc) as pool:
        out = pool.map(w_cell, [(ci, a.K, next(ss)) for ci in sims], chunksize=1)
    print(f"noise light curves done after {time.time() - t0:.0f} s", flush=True)

    targets = {"own": (p_pl_obs, pa_obs)}
    if a.p_paper:
        targets["paper"] = tuple(a.p_paper)
    rows = []
    for ci, p_pl, pa in out:
        row = dict(shape=cell_name(CELLS[ci]), dlnL_data=round(float(d_obs[ci]), 3),
                   allowed=bool(ci in allowed), K=int(pa.size))
        for tg, (opl, oav) in targets.items():
            row[f"p2_avg_{tg}"] = float((np.sum(pa <= oav) + 1) / (pa.size + 1))
            row[f"p2_plfit_{tg}"] = float((np.sum(p_pl <= opl) + 1) / (p_pl.size + 1))
            row[f"n_avg_{tg}"] = int(np.sum(pa <= oav))
            row[f"n_plfit_{tg}"] = int(np.sum(p_pl <= opl))
        rows.append(row)
    with open(f"q14_{a.label}_cells.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summ = dict(label=a.label, white=wfrac, sigma_ln=sig_ln, best=cell_name(CELLS[best]),
                dlnL_bend=float(logL_obs.max() - logL_obs[:N_PL].max()), n_allowed=int(allowed.size),
                p_obs_plfit=p_pl_obs, p_obs_avg=pa_obs)
    al = [r for r in rows if r["allowed"]]
    wts = np.array([np.exp(-r["dlnL_data"]) for r in al])
    for tg in targets:
        for m in ("avg", "plfit"):
            p2 = np.array([r[f"p2_{m}_{tg}"] for r in al])
            summ[f"{m}_{tg}_weighted_p"] = float((wts * p2).sum() / wts.sum())
            summ[f"{m}_{tg}_weighted_sig"] = sig(summ[f"{m}_{tg}_weighted_p"])
            summ[f"{m}_{tg}_sup_sig"] = sig(float(p2.max()))
            summ[f"{m}_{tg}_inf_sig"] = sig(float(p2.min()))
        for c in TABLE5:
            r = next(r for r in rows if r["shape"] == cell_name(c))
            summ[f"table5_{tg}_{cell_name(c)}"] = [sig(r[f"p2_avg_{tg}"]), sig(r[f"p2_plfit_{tg}"]),
                                                   r[f"n_avg_{tg}"], r[f"n_plfit_{tg}"]]
    json.dump(summ, open(f"q14_{a.label}_summary.json", "w"), indent=1)
    for k, v in summ.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
