#!/usr/bin/env python3
"""
q13_ablation.py

Ablations of the q10 full-pipeline false-alarm test (referee M2): which
ingredient of the real-data pipeline causes the excess under power-law noise.
Options added to q10: --errors {perbin,equal}, --generator {e13,tk},
--fill-gaps (no missing bins), --white (as q10).
Output: q13_<label>_far.csv, q13_<label>_p.npz.

Original q10 description:

Revision run for the QPO paper (Zahoor's major comment 1): false-alarm
rates of the real-data pipeline itself, not of the idealised simulation
of Section 3.

The real-data pipeline (analyse_lat_qpo_emp.py, E13 light curves) adds to
Section 3: the real time grid (30-d bins), its missing bins, upper limits
as missing bins, per-bin Gaussian measurement noise from the reported
errors, an E13 log-normal flux distribution with the measured width, and
linear interpolation across gaps for the PSD fit. This script copies all
of that from a template light curve (PG 1553+113 or PKS 0521-36), builds
the pipeline's null bank and calibration exactly as the pipeline does for
that light curve, and then runs the identical analysis on K pure-noise
light curves drawn from known noise models with the same sampling, gaps,
errors, white-noise share and flux distribution. The fraction with
p < 0.0027 (0.0455) is the pipeline's 3 sigma (2 sigma) false-alarm rate.

Columns: oracle = plug-in p-value at the true shape (reference; off-grid
truths have none), then the six procedures of the pipeline.

Approximation (stated in the paper): the null of the pipeline uses the
sigma(ln F), white-noise share and errors measured on the data; here they
are those of the template for every test light curve, so the estimation
noise of these three numbers is not included. Flux-dependent censoring is
not included either (comment 2, separate script).

Noise models (truths): PL 1, PL 1.5, PL 2, BPL 0->2 bend 1 yr, BPL 0->2
bend 3 yr, BPL 0.5->2 bend 3 yr, off-grid BPL 0.3->2.2 bend 1.7 yr.

Usage:
  python q10_pipeline_far.py TEMPLATE.csv --label pg1553 [--upper-limits gap]
  options: --K 4000 --bank 4000 --ncal 8000 --nproc N --seed
Output: q10_<label>_far.csv, q10_<label>_p.npz (all p-values, for
        the false-alarm probability of an observed p)
Runtime: about 15-25 min per template on 2 cores at the defaults.
Requires: numpy, scipy
"""

import argparse
import csv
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
        if c["generator"] == "e13":
            red = standardise(emmanoulopoulos(rng, red_full, c["emp_iter"], c["sig_ln"])[:, c["present"]])
        else:
            red = standardise(red_full[:, c["present"]])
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--label", required=True)
    ap.add_argument("--upper-limits", choices=["stop", "gap"], default="stop")
    ap.add_argument("--K", type=int, default=4000)
    ap.add_argument("--bank", type=int, default=4000)
    ap.add_argument("--ncal", type=int, default=8000)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--delta", type=float, default=8.0)
    ap.add_argument("--emp-iter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--quantity", choices=["flux", "logflux"], default="flux",
                    help="as the pipeline: logflux analyses ln F with a Gaussian E13 distribution")
    ap.add_argument("--truths", type=int, nargs="+", default=None,
                    help="indices into the list of noise models (default: all)")
    ap.add_argument("--white", type=float, default=None,
                    help="override the white-noise share (diagnostic)")
    ap.add_argument("--errors", choices=["perbin", "equal"], default="perbin")
    ap.add_argument("--generator", choices=["e13", "tk"], default="e13")
    ap.add_argument("--fill-gaps", action="store_true", help="no missing bins")
    a = ap.parse_args()

    t_day, flux, err, n_ul = read_lcr(a.csv, a.upper_limits)
    dt = float(np.median(np.diff(t_day)))
    idx = np.round((t_day - t_day[0]) / dt).astype(int)
    if a.fill_gaps:
        n_full = idx.max() + 1
        g = np.arange(n_full)
        flux, err = np.interp(g, idx, flux), np.interp(g, idx, err)
        t_day, idx = t_day[0] + g * dt, g
    n_grid = idx.max() + 1
    present = np.zeros(n_grid, bool)
    present[idx] = True
    q, qe = (flux, err) if a.quantity == "flux" else (np.log(flux), err / flux)
    sd = q.std()
    wfrac = float(np.mean(qe ** 2) / q.var())
    sig_ln = float(np.sqrt(np.log(flux).var() - np.mean((err / flux) ** 2)))
    if a.errors == "equal":
        qe = np.full_like(qe, np.sqrt(np.mean(qe ** 2)))
    if a.white is not None:
        qe = qe * np.sqrt(a.white / wfrac)
        wfrac = a.white
    freqs = np.arange(3.0 / (n_grid * dt), 1.0 / (0.5 * YEAR), 1.0 / (5.0 * n_grid * dt))
    G["cfg"] = dict(n_grid=n_grid, dt=dt, stretch=a.stretch, present=present, wfrac=wfrac,
                    err_std=qe / sd, sig_ln=sig_ln, emp_iter=a.emp_iter,
                    pdf="lognormal" if a.quantity == "flux" else "normal", generator=a.generator,
                    interp=interp_matrix(idx, n_grid) if idx.size < n_grid else None)
    G["ls"] = build_ls(idx * dt, freqs)
    nproc = a.nproc or cpu_count()
    ss = iter(np.random.SeedSequence(a.seed).spawn(8 * nproc + 50))
    print(f"{a.label}: {present.sum()} of {n_grid} bins of {dt:g} d, {n_grid - present.sum()} missing "
          f"({n_ul} upper limits as gaps); white fraction {wfrac:.3f}; sigma(ln F) {sig_ln:.3f}; "
          f"{freqs.size} trial periods; errors {a.errors}, generator {a.generator}; bank {a.bank}, ncal {a.ncal}, K {a.K}, {nproc} processes", flush=True)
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
    global TRUTHS
    if a.truths:
        TRUTHS = [TRUTHS[i] for i in a.truths]
    jobs = []
    for tr in TRUTHS:
        for part in range(nproc):
            jobs.append((tr, a.K // nproc, next(ss), a.delta))
    with Pool(nproc) as pool:
        out = pool.map(w_truth, jobs, chunksize=1)
    print(f"done after {time.time() - t0:.0f} s\n", flush=True)

    merged = {}
    for tr, K, r, fb, dl in out:
        m = merged.setdefault(tr, dict(K=0, r={k: [] for k in METHODS}, fb=[], dl=[]))
        m["K"] += K
        for k in METHODS:
            m["r"][k].append(r[k])
        m["fb"].append(fb * K)
        m["dl"].append(dl)
    rows = []
    print(f"FALSE-ALARM RATE in %, 3 sigma (nominal 0.27); 2 sigma in brackets (nominal 4.55)")
    print(f"{'noise':<28}" + "".join(f"{k:>15}" for k in METHODS) + f"{'P(dlnL>2.2)':>13}")
    for tr in TRUTHS:
        m = merged[tr]
        K = m["K"]
        row = dict(noise=cell_name(tr), K=K, frac_bend=sum(m["fb"]) / K)
        line = f"{cell_name(tr):<28}"
        for k in METHODS:
            p = np.concatenate(m["r"][k])
            p = np.where(np.isnan(p), 1.0, p)
            r3, r2 = 100 * np.mean(p < P3SIG), 100 * np.mean(p < P2SIG)
            e3 = 100 * np.sqrt(max((p < P3SIG).sum(), 1)) / K
            row[f"{k}_3sig_%"], row[f"{k}_3sig_err_%"], row[f"{k}_2sig_%"] = round(r3, 3), round(e3, 3), round(r2, 2)
            line += f"{r3:7.2f} ({r2:5.1f})"
        dl = np.concatenate(m["dl"])
        row["P_dlnl_gt_2.2"] = float(np.mean(dl > 2.2))
        print(line + f"{np.mean(dl > 2.2):>13.3f}")
        rows.append(row)
    np.savez(f"q13_{a.label}_p.npz", **{f"{cell_name(tr)}|{k}": np.concatenate(merged[tr]["r"][k])
                                         for tr in TRUTHS for k in METHODS})
    with open(f"q13_{a.label}_far.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote q13_{a.label}_far.csv")


if __name__ == "__main__":
    main()
