#!/usr/bin/env python3
"""
q11_censoring_far.py

Revision run for the QPO paper (Zahoor's major comment 2): upper limits.

In the real data the missing (upper-limit) bins are the faint ones. The
pipeline treats them as missing bins and its null copies the gaps of the
data, i.e. bins go missing at fixed times whatever the simulated flux.
Does this flux-dependent censoring change the false-alarm rate?

Test light curves (physical units):
  F      E13 log-normal light curve, width sigma(ln F) and mean of the
         template, PSD of the noise model
  sigma  error-flux relation of the template: ln sigma = A + B ln F, plus
         the scatter tau of the template
  F_obs  F + sigma N(0,1)
  censoring, two modes with the same number of missing bins (--ul-frac):
    random  bins removed at random times
    flux    the bins with the lowest F_obs / sigma removed (a detection
            threshold, as in Appendix F)
Each test light curve is then analysed with the pipeline exactly as a real
one: its own gaps, its own errors and white-noise share, null bank and
calibration built for that light curve. To make this affordable the E13
red-noise parts of the null are simulated once on the full grid and
reused; only the gaps, the measurement noise and the standardisation are
redone per light curve. sigma(ln F) of the null is the template value.
Calibration tables are built only for the shapes within --delta of the
best fit (the only ones BPL-avg and BPL-sup use) and for the best power
law.

If the flux mode gives a higher rate than the random mode, the copy-gaps
null is biased by censoring and the threshold model must enter the null.

Usage (laptop, overnight):
  python q11_censoring_far.py TEMPLATE.csv --label pks0521 --upper-limits gap --ul-frac 0.10
  options: --K 300 (per noise model and mode) --bank 1000 --ncal 2000 --nproc N
           --truths PL1 B3   (PL1 = PL 1, PL2, B1 = BPL 0->2 bend 1 yr, B3 = bend 3 yr)
Runtime: about 5-10 s per test light curve per core; K 300 x 2 modes x 2
truths = 1200 light curves, about 2 h on 8 cores. Results are saved after
every light curve (resume: rerun the same command).
Output: q11_<label>_lc.csv (one row per test light curve),
        q11_<label>_far.csv (rates)
Requires: numpy
"""

import argparse
import csv
import os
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
TRUTHS = {"PL1": (1.0, 1.0, 1.0), "PL2": (2.0, 2.0, 1.0), "B1": (0.0, 2.0, 1.0), "B3": (0.0, 2.0, 3.0)}
METHODS = ["pl_fit", "bpl_fit", "pl_cal", "bpl_cal", "bpl_avg", "bpl_sup"]
G = {}


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=-1, keepdims=True)
    return x / x.std(axis=-1, keepdims=True)


def read_lcr(path, ul_mode):
    rows = list(csv.DictReader(open(path)))
    fk = [k for k in rows[0] if k.startswith("Photon Flux [")][0]
    ek = [k for k in rows[0] if k.startswith("Photon Flux Error")][0]
    met, fl, er = [], [], []
    for r in rows:
        try:
            e, f = float(r[ek]), float(r[fk])
        except ValueError:
            if ul_mode == "gap":
                continue
            raise SystemExit("upper limit in the template: use --upper-limits gap")
        met.append(float(r["MET"]))
        fl.append(f)
        er.append(e)
    return np.array(met) / 86400.0, np.array(fl), np.array(er)


def emmanoulopoulos(rng, red_full, n_iter, sig_ln, raw=False):
    k, n = red_full.shape
    target = np.abs(np.fft.rfft(red_full, axis=1))
    v = np.exp(sig_ln * rng.standard_normal((k, n)))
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


def e13_full(rng, psd, m, chunk=1000):
    """E13 log-normal values on the full grid (not standardised), m x n_grid."""
    c = G["cfg"]
    n, dt, stretch = c["n_grid"], c["dt"], c["stretch"]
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
        red_full = standardise(np.fft.irfft(spec, n=L, axis=1)[:, start:start + n])
        out[done:done + k] = emmanoulopoulos(rng, red_full, c["emp_iter"], c["sig_ln"])
        done += k
    return out


def interp_matrix(idx, n_grid):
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


def build_ls(t, freqs):
    w = 2.0 * np.pi * freqs[:, None]
    tau = np.arctan2(np.sin(2 * w * t).sum(axis=1), np.cos(2 * w * t).sum(axis=1)) / (2.0 * w[:, 0])
    arg = w * (t[None, :] - tau[:, None])
    C, S = np.cos(arg), np.sin(arg)
    return C, S, (C ** 2).sum(axis=1), (S ** 2).sum(axis=1)


class Pipeline:
    """The real-data pipeline for one light curve (its gaps and errors)."""

    def __init__(self, idx, err_std, wfrac):
        c = G["cfg"]
        self.idx, self.err_std, self.wfrac = idx, err_std, wfrac
        self.ls = build_ls(idx * c["dt"], c["freqs"])
        self.M = interp_matrix(idx, c["n_grid"]) if idx.size < c["n_grid"] else None
        self.n = c["n_grid"]

    def null_lc(self, red_full_vals, rng):
        red = standardise(red_full_vals[:, self.idx])
        x = np.sqrt(1.0 - self.wfrac) * red + rng.standard_normal(red.shape) * self.err_std
        return standardise(x)

    def ls_power(self, X):
        C, S, CC, SS = self.ls
        return 0.5 * ((X @ C.T) ** 2 / CC + (X @ S.T) ** 2 / SS)

    def periodogram(self, X):
        Xf = X @ self.M if self.M is not None else X
        Xf = Xf - Xf.mean(axis=1, keepdims=True)
        hi = self.n // 2 if self.n % 2 == 0 else self.n // 2 + 1
        return (np.abs(np.fft.rfft(Xf, axis=1)) ** 2)[:, 1:hi]

    def whittle(self, I):
        A = I @ (1.0 / self.S).T / I.shape[1]
        return -np.log(self.S).sum(axis=1)[None, :] - I.shape[1] * np.log(A)

    def plug_in(self, P, cell):
        mb = self.T.shape[1]
        p = np.empty(P.shape[0])
        for c in np.unique(cell):
            ii = np.where(cell == c)[0]
            T = (P[ii] / self.MU[c]).max(axis=1)
            p[ii] = (mb - np.searchsorted(self.T[c], T, side="left") + 1.0) / (mb + 1.0)
        return p

    def analyse(self, x, rng, delta):
        BANK, CALR = G["BANK"], G["CALR"]
        MU, T, S = [], [], []
        for ci in range(len(CELLS)):
            X = self.null_lc(BANK[ci], rng)
            P = self.ls_power(X)
            mu = P.mean(axis=0)
            MU.append(mu)
            T.append(np.sort((P / mu).max(axis=1)))
            S.append(self.periodogram(X).mean(axis=0))
        self.MU, self.T, self.S = np.array(MU), np.array(T), np.array(S)
        Pobs = self.ls_power(x[None, :])
        logL = self.whittle(self.periodogram(x[None, :]))[0]
        c_pl, c_bpl = int(logL[:N_PL].argmax()), int(logL.argmax())
        p_pl = self.plug_in(Pobs, np.array([c_pl]))[0]
        p_bpl = self.plug_in(Pobs, np.array([c_bpl]))[0]
        d = logL.max() - logL
        keep = np.where(d < delta)[0]
        need = sorted(set(keep.tolist()) | {c_pl, c_bpl})
        cal_b, cal_p = {}, {}
        for ci in need:
            X = self.null_lc(CALR[ci], rng)
            Pc = self.ls_power(X)
            L = self.whittle(self.periodogram(X))
            cal_b[ci] = np.sort(self.plug_in(Pc, L.argmax(axis=1)))
            if ci < N_PL:
                cal_p[ci] = np.sort(self.plug_in(Pc, L[:, :N_PL].argmax(axis=1)))

        def cp(tab, p):
            return (np.searchsorted(tab, p, side="right") + 1.0) / (tab.size + 1.0)

        pc = np.array([cp(cal_b[c], p_bpl) for c in keep])
        w = np.exp(-d[keep])
        return dict(pl_fit=p_pl, bpl_fit=p_bpl, pl_cal=cp(cal_p[c_pl], p_pl),
                    bpl_cal=cp(cal_b[c_bpl], p_bpl), bpl_avg=float((w * pc).sum() / w.sum()),
                    bpl_sup=float(pc.max()), dlnl=float(logL[c_bpl] - logL[c_pl]))


def make_test(rng, truth, mode):
    c = G["cfg"]
    v = e13_full(rng, psd_shape(*truth), 1)[0]
    F = c["mean_flux"] * v / v.mean()
    lsig = c["A"] + c["B"] * (np.log(F) - c["c0"]) + c["tau"] * rng.standard_normal(F.size)
    sig = np.exp(lsig)
    Fo = F + sig * rng.standard_normal(F.size)
    n_cut = int(round(c["ul_frac"] * F.size))
    if mode == "flux":
        drop = np.argsort(Fo / sig)[:n_cut]
    else:
        drop = rng.choice(F.size, n_cut, replace=False)
    keep = np.ones(F.size, bool)
    keep[drop] = False
    idx = np.where(keep)[0]
    q, e = Fo[idx], sig[idx]
    sd = q.std()
    return idx, (q - q.mean()) / sd, e / sd, float(np.mean(e ** 2) / q.var())


def w_job(job):
    tag, truth, mode, i, seed, delta = job
    rng = np.random.default_rng(seed)
    idx, x, es, wf = make_test(rng, truth, mode)
    res = Pipeline(idx, es, min(wf, 0.95)).analyse(x, rng, delta)
    res.update(truth=tag, mode=mode, i=i, n_missing=int(G["cfg"]["n_grid"] - idx.size), white=wf)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--label", required=True)
    ap.add_argument("--upper-limits", choices=["stop", "gap"], default="stop")
    ap.add_argument("--ul-frac", type=float, default=0.10)
    ap.add_argument("--K", type=int, default=300)
    ap.add_argument("--bank", type=int, default=1000)
    ap.add_argument("--ncal", type=int, default=2000)
    ap.add_argument("--truths", nargs="+", default=["PL1", "B3"])
    ap.add_argument("--delta", type=float, default=8.0)
    ap.add_argument("--stretch", type=int, default=8)
    ap.add_argument("--emp-iter", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--nproc", type=int, default=0)
    a = ap.parse_args()

    t_day, flux, err = read_lcr(a.csv, a.upper_limits)
    dt = float(np.median(np.diff(t_day)))
    idx0 = np.round((t_day - t_day[0]) / dt).astype(int)
    n_grid = idx0.max() + 1
    sig_ln = float(np.sqrt(np.log(flux).var() - np.mean((err / flux) ** 2)))
    lf, le = np.log(flux), np.log(err)
    c0 = float(np.median(lf))
    B, A = np.polyfit(lf - c0, le, 1)
    tau = float(np.std(le - (A + B * (lf - c0))))
    freqs = np.arange(3.0 / (n_grid * dt), 1.0 / (0.5 * YEAR), 1.0 / (5.0 * n_grid * dt))
    G["cfg"] = dict(n_grid=n_grid, dt=dt, stretch=a.stretch, sig_ln=sig_ln, emp_iter=a.emp_iter,
                    freqs=freqs, mean_flux=float(flux.mean()), A=float(A), B=float(B), c0=c0,
                    tau=tau, ul_frac=a.ul_frac)
    print(f"{a.label}: grid {n_grid} x {dt:g} d; sigma(ln F) {sig_ln:.3f}; error relation "
          f"ln sigma = {A:.2f} + {B:.2f} (ln F - {c0:.2f}), scatter {tau:.2f}; "
          f"missing fraction {a.ul_frac}", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    G["BANK"] = np.array([e13_full(rng, psd_shape(*c), a.bank).astype(np.float32) for c in CELLS])
    G["CALR"] = np.array([e13_full(rng, psd_shape(*c), a.ncal).astype(np.float32) for c in CELLS])
    print(f"E13 null parts ready after {time.time() - t0:.0f} s "
          f"({(G['BANK'].nbytes + G['CALR'].nbytes) / 1e9:.2f} GB)", flush=True)

    out_lc = f"q11_{a.label}_lc.csv"
    done = set()
    if os.path.exists(out_lc):
        for r in csv.DictReader(open(out_lc)):
            done.add((r["truth"], r["mode"], int(r["i"])))
    ss = np.random.SeedSequence(a.seed + 1)
    seeds = ss.generate_state(len(a.truths) * 2 * a.K)
    jobs, k = [], 0
    for tag in a.truths:
        for mode in ("random", "flux"):
            for i in range(a.K):
                if (tag, mode, i) not in done:
                    jobs.append((tag, TRUTHS[tag], mode, i, int(seeds[k]), a.delta))
                k += 1
    # interleave modes so partial results are comparable
    jobs.sort(key=lambda j: (j[3], j[0], j[2]))
    print(f"{len(jobs)} light curves to analyse ({len(done)} already done)", flush=True)
    keys = ["truth", "mode", "i", "n_missing", "white", "dlnl"] + METHODS
    new = not os.path.exists(out_lc)
    fh = open(out_lc, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
    if new:
        w.writeheader()
    nproc = a.nproc or cpu_count()
    t1 = time.time()
    with Pool(nproc) as pool:
        for n, res in enumerate(pool.imap_unordered(w_job, jobs), 1):
            w.writerow(res)
            fh.flush()
            if n % 10 == 0 or n == len(jobs):
                el = time.time() - t1
                print(f"  {n}/{len(jobs)}  {el / 60:.1f} min, about {el / n * (len(jobs) - n) / 60:.0f} min left",
                      flush=True)
    fh.close()

    rows = list(csv.DictReader(open(out_lc)))
    summ = []
    print(f"\nFALSE-ALARM RATE in %, 3 sigma (2 sigma in brackets)")
    print(f"{'truth':<6}{'mode':<8}{'K':>5}" + "".join(f"{m:>15}" for m in METHODS))
    for tag in a.truths:
        for mode in ("random", "flux"):
            sel = [r for r in rows if r["truth"] == tag and r["mode"] == mode]
            if not sel:
                continue
            line = f"{tag:<6}{mode:<8}{len(sel):>5}"
            row = dict(truth=tag, mode=mode, K=len(sel))
            for m in METHODS:
                p = np.array([float(r[m]) for r in sel])
                r3, r2 = 100 * np.mean(p < P3SIG), 100 * np.mean(p < P2SIG)
                row[f"{m}_3sig_%"], row[f"{m}_2sig_%"] = round(r3, 2), round(r2, 2)
                line += f"{r3:7.2f} ({r2:5.1f})"
            print(line)
            summ.append(row)
    with open(f"q11_{a.label}_far.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    print(f"\nwrote {out_lc} and q11_{a.label}_far.csv")


if __name__ == "__main__":
    main()
