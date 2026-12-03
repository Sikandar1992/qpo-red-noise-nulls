#!/usr/bin/env python3
"""
qpo_null_final_emp.py

qpo_null_final.py with Emmanoulopoulos et al. (2013, MNRAS 433, 907)
light curves added. Everything else (grid, statistic, nine procedures,
calibration, tables, plots) is unchanged, so rows are directly
comparable with qpo_null_final.py.

New options
  --emp-truths S [S ...]  replace the noise models by Emmanoulopoulos
                          (E13) light curves with a log-normal flux
                          distribution of width sigma(ln F) = S, built
                          from the power spectrum of each shape in
                          EMP_SHAPES. E13 imposes the flux distribution
                          exactly and the spectrum approximately: for
                          index-1 and bending shapes with sigma 0.5 the
                          mean periodogram in the searched band changes
                          by under 10 per cent, but steep spectra
                          (index 2) are flattened, by about 40 per cent
                          at sigma 0.5 and a factor 2 at sigma 1
                          (validate_emp.py). The 'oracle' null uses the
                          same generator, so it stays exact.
  --null-gen tk|emp       generator for the null bank and calibration:
                          tk  = Timmer & Koenig (Gaussian), as before
                          emp = E13 with width --null-sig
  --null-sig S            sigma(ln F) of the E13 nulls
  --emp-iter N            maximum E13 iterations (default 200)

E13 step (vectorised over many light curves): Timmer & Koenig series on a
grid `stretch` times longer, middle part kept; its Fourier amplitudes are
the target. A log-normal sample of n values is drawn and put in random
order; then repeatedly: give the series the target amplitudes with its own
phases, transform back, replace the values in rank order by the sample;
stop when the ranks no longer change.

Typical use (four runs, two widths x two null generators):
  python qpo_null_final_emp.py --emp-truths 0.5 --null-gen tk  --no-power --no-marg --out emp05_tk
  python qpo_null_final_emp.py --emp-truths 0.5 --null-gen emp --null-sig 0.5 --no-power --no-marg --out emp05_emp
  python qpo_null_final_emp.py --emp-truths 1.0 --null-gen tk  --no-power --no-marg --out emp10_tk
  python qpo_null_final_emp.py --emp-truths 1.0 --null-gen emp --null-sig 1.0 --no-power --no-marg --out emp10_emp

Original description follows.

qpo_null_final.py

Final experiment: which red-noise null gives honest QPO significances
for binned Fermi-LAT-like light curves, and what does it cost in
sensitivity?

PART 1 (false alarms). Pure-noise light curves from a range of true
PSDs (power laws, bending power laws, lognormal fluxes, added white
noise). The fraction with a trials-corrected "3 sigma" period is the
false-alarm rate; nominal is 0.27 %.

PART 2 (power). A sinusoid of known period and amplitude (in units of
the noise rms) is added. A detection is p < 0.0027 with the recovered
period within 15 % of the injected one.

Null procedures compared (statistic: T = max_j P_j / mu_j over the
trial periods, P = Lomb-Scargle power, mu = null mean power):

  pl_reg   power law, index from log-periodogram regression, best fit
  pl_fit   power law, Whittle fit against simulated periodograms,
           best fit
  pl_cal   pl_fit with the p-value calibrated for the fit step
  bpl_fit  bending power law (power laws included), Whittle fit,
           best fit
  bpl_marg bending power law, null averaged over the fit posterior
  bpl_cal  bpl_fit with the p-value calibrated for the fit step,
           using the best-fitting shape only
  bpl_avg  the same calibration, averaged over all shapes the fit
           allows, weighted by likelihood
  bpl_sup  the same calibration, taking the least favourable shape in
           the confidence set of the fit (Berger & Boos 1994)
  oracle   null simulated from the true noise process (reference)

Calibration (double parametric bootstrap): simulate noise from the
best-fitting shape, run the identical fit-then-test on every simulated
light curve, and ask how often their best-fit p-value is as small as
the observed one. Because the PSD shapes live on a grid, this is
precomputed once per grid cell.

Sigma levels (two-sided Gaussian): 2 sigma p = 0.0455, 3 sigma p = 0.0027

Outputs: <out>_far.csv, <out>_far.png, <out>_power.csv, <out>_power.png

Requires: numpy, matplotlib. About 1.5 GB of memory at the defaults.

Examples:
  python qpo_null_final.py --out final
  python qpo_null_final.py --years 12 --no-power --no-marg --out final_12yr
"""

import argparse
import csv
import time
from multiprocessing import Pool, cpu_count

import numpy as np

YEAR = 365.25
P2SIG = 0.0455
P3SIG = 0.0027


def noise(a_low, a_high, pb=1.0, logn=0.0, wn=0.0, label=None, emp=0.0):
    if label is None:
        label = (f"PL {a_high:g}" if a_low == a_high
                 else f"BPL {a_low:g}->{a_high:g}, bend {pb:g} yr")
        if logn:
            label += ", lognormal"
        if wn:
            label += f", +{int(100 * wn)}% white noise"
        if emp:
            label += f", E13 lognormal {emp:g}"
    return dict(a_low=a_low, a_high=a_high, pb=pb, logn=logn, wn=wn, emp=emp, name=label)


# spectra used for the E13 rows (--emp-truths)
EMP_SHAPES = [(1.0, 1.0, 1.0), (2.0, 2.0, 1.0), (0.0, 2.0, 1.0), (0.0, 2.0, 3.0)]


FAR_TRUTHS = [
    noise(1.0, 1.0), noise(1.5, 1.5), noise(2.0, 2.0),
    noise(1.0, 2.0, 1.0), noise(0.5, 2.0, 1.0), noise(0.0, 2.0, 1.0),
    noise(0.0, 2.0, 3.0), noise(0.0, 2.0, 10.0), noise(0.0, 2.0, 0.3),
    noise(0.3, 2.2, 1.7),
    noise(0.0, 2.0, 1.0, logn=0.7),
    noise(1.5, 1.5, wn=0.3),
]
POWER_TRUTHS = [noise(1.0, 1.0), noise(0.0, 2.0, 1.0), noise(0.0, 2.0, 3.0)]
POWER_PERIODS = [1.2, 2.2]              # yr
POWER_AMPS = [0.2, 0.35, 0.5, 0.7, 1.0]  # sinusoid amplitude / noise rms

PL_CELLS = [(round(b, 2), round(b, 2), 1.0) for b in np.arange(0.0, 3.01, 0.1)]
BPL_CELLS = [(al, ah, pb)
             for al in (0.0, 0.5, 1.0, 1.5)
             for ah in (1.5, 2.0, 2.5, 3.0) if ah - al >= 0.5
             for pb in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0)]
CELLS = PL_CELLS + BPL_CELLS
N_PL = len(PL_CELLS)

METHODS = ["pl_reg", "pl_fit", "pl_cal", "bpl_fit", "bpl_marg", "bpl_cal", "bpl_avg",
           "bpl_sup", "oracle"]
LABELS = {"pl_reg": "power law, regression fit", "pl_fit": "power law, best fit",
          "pl_cal": "power law, calibrated at best fit", "bpl_fit": "bending PL, best fit",
          "bpl_marg": "bending PL, marginalised", "bpl_cal": "bending PL, calibrated at best fit",
          "bpl_avg": "bending PL, calibrated, averaged",
          "bpl_sup": "bending PL, calibrated, confidence set",
          "oracle": "true noise known (reference)"}

# shared with forked workers
G = {}


def psd_shape(a_low, a_high, pb):
    if a_low == a_high:
        return lambda f: f ** (-a_high)
    fb = 1.0 / (pb * YEAR)
    return lambda f: f ** (-a_low) / (1.0 + (f / fb) ** (a_high - a_low))


def standardise(x):
    x = x - x.mean(axis=1, keepdims=True)
    return x / x.std(axis=1, keepdims=True)


def tk_simulate(rng, psd, n, dt, m, stretch, chunk=2000):
    """Timmer & Koenig (1995) light curves, m x n, standardised. Each is
    simulated `stretch` times longer and cut, so leakage is included."""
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
        re = rng.standard_normal((k, f.size)) * amp
        im = rng.standard_normal((k, f.size)) * amp
        im[:, -1] = 0.0
        spec[:, 1:] = re + 1j * im
        out[done:done + k] = np.fft.irfft(spec, n=L, axis=1)[:, start:start + n]
        done += k
    return standardise(out)


def emmanoulopoulos(rng, red, sig_ln, n_iter):
    """E13 amplitude adjustment of a block of light curves (m x n).
    Returns light curves whose values are a log-normal sample of width
    sig_ln and whose Fourier amplitudes approximate those of `red`."""
    k, n = red.shape
    target = np.abs(np.fft.rfft(red, axis=1))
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
    G.setdefault("emp_stats", [0, 0])
    G["emp_stats"][0] += k
    G["emp_stats"][1] += int(active.sum())
    return standardise(s)


def null_simulate(rng, psd, m):
    """Null light curves for the bank and calibration: TK or E13."""
    c = G["cfg"]
    x = tk_simulate(rng, psd, c["n"], c["dt"], m, c["stretch"])
    if c["null_gen"] == "emp":
        out = np.empty_like(x)
        for s in range(0, m, 2000):
            out[s:s + 2000] = emmanoulopoulos(rng, x[s:s + 2000], c["null_sig"], c["emp_iter"])
        return out
    return x


def make_noise(rng, tr, m):
    c = G["cfg"]
    x = tk_simulate(rng, psd_shape(tr["a_low"], tr["a_high"], tr["pb"]),
                    c["n"], c["dt"], m, c["stretch"])
    if tr.get("emp", 0) > 0:
        out = np.empty_like(x)
        for s in range(0, m, 2000):
            out[s:s + 2000] = emmanoulopoulos(rng, x[s:s + 2000], tr["emp"], c["emp_iter"])
        return out
    if tr["wn"] > 0:
        x = standardise(np.sqrt(1 - tr["wn"]) * x
                        + np.sqrt(tr["wn"]) * rng.standard_normal(x.shape))
    if tr["logn"] > 0:
        x = standardise(np.exp(tr["logn"] * x))
    return x


def build_ls(t, freqs):
    w = 2.0 * np.pi * freqs[:, None]
    tau = np.arctan2(np.sin(2 * w * t).sum(axis=1),
                     np.cos(2 * w * t).sum(axis=1)) / (2.0 * w[:, 0])
    arg = w * (t[None, :] - tau[:, None])
    C, S = np.cos(arg), np.sin(arg)
    return C, S, (C ** 2).sum(axis=1), (S ** 2).sum(axis=1)


def ls_power(X):
    C, S, CC, SS = G["ls"]
    return 0.5 * ((X @ C.T) ** 2 / CC + (X @ S.T) ** 2 / SS)


def fft_periodogram(X):
    n = X.shape[1]
    hi = n // 2 if n % 2 == 0 else n // 2 + 1
    return (np.abs(np.fft.rfft(X, axis=1)) ** 2)[:, 1:hi]


def regression_cell(I):
    """Power-law index from log-periodogram regression, as a PL cell."""
    c = G["cfg"]
    lf = np.log10(np.fft.rfftfreq(c["n"], d=c["dt"])[1:I.shape[1] + 1])
    lfc = lf - lf.mean()
    lI = np.log10(I)
    slope = (lI - lI.mean(axis=1, keepdims=True)) @ lfc / (lfc ** 2).sum()
    return np.clip(np.round(-slope / 0.1), 0, N_PL - 1).astype(int)


def whittle(I):
    S = G["S"]
    A = I @ (1.0 / S).T / I.shape[1]
    return -np.log(S).sum(axis=1)[None, :] - I.shape[1] * np.log(A)


def plug_in(Pobs, cell):
    """Best-fit p-value and period of the most significant peak."""
    mb = G["T"].shape[1]
    p = np.empty(Pobs.shape[0])
    per = np.empty(Pobs.shape[0])
    for c in np.unique(cell):
        idx = np.where(cell == c)[0]
        Z = Pobs[idx] / G["MU"][c]
        j = Z.argmax(axis=1)
        T = Z[np.arange(idx.size), j]
        p[idx] = (mb - np.searchsorted(G["T"][c], T, side="left") + 1.0) / (mb + 1.0)
        per[idx] = 1.0 / G["cfg"]["freqs"][j] / YEAR
    return p, per


def calibrate(cal, cell, p):
    out = np.empty(p.size)
    ncal = cal.shape[1]
    for c in np.unique(cell):
        idx = np.where(cell == c)[0]
        out[idx] = (np.searchsorted(cal[c], p[idx], side="right") + 1.0) / (ncal + 1.0)
    return out


def calibrate_set(cal, logL, p, delta):
    """Two calibrations that use every shape the fit cannot exclude.

    avg: likelihood-weighted mean of the per-cell calibrated p-values.
    sup: largest calibrated p-value among cells whose log-likelihood is
         within `delta` of the best (confidence-set p-value in the
         spirit of Berger & Boos 1994). Valid for any true shape on
         the grid that lies in the confidence set.
    """
    ncal = cal.shape[1]
    ncell = cal.shape[0]
    p_avg = np.empty(p.size)
    p_sup = np.empty(p.size)
    for i in range(p.size):
        ll = logL[i, :ncell]
        d = ll.max() - ll
        keep = np.where(d < delta)[0]
        pc = np.array([(np.searchsorted(cal[c], p[i], side="right") + 1.0) / (ncal + 1.0)
                       for c in keep])
        w = np.exp(-d[keep])
        p_avg[i] = (w * pc).sum() / w.sum()
        p_sup[i] = pc.max()
    return p_avg, p_sup


def marginalised(Pobs, logL):
    BANK, MU = G["BANK"], G["MU"]
    mb = BANK.shape[1]
    wmin = G["cfg"]["wmin"]
    p = np.empty(Pobs.shape[0])
    per = np.empty(Pobs.shape[0])
    for i in range(Pobs.shape[0]):
        w = np.exp(logL[i] - logL[i].max())
        keep = np.where(w > wmin * w.sum())[0]
        wk = w[keep] / w[keep].sum()
        mu = (wk[:, None] * MU[keep]).sum(axis=0)
        Z = Pobs[i] / mu
        j = Z.argmax()
        muf = mu.astype(np.float32)
        acc = 0.0
        for wc, cc in zip(wk, keep):
            acc += wc * (((BANK[cc] / muf).max(axis=1) >= Z[j]).sum() + 1.0) / (mb + 1.0)
        p[i] = acc
        per[i] = 1.0 / G["cfg"]["freqs"][j] / YEAR
    return p, per


def analyse(X, with_marg, with_cal=True):
    """All fitted-null procedures for a batch of light curves."""
    Pobs = ls_power(X)
    I = fft_periodogram(X)
    logL = whittle(I)
    c_pl = logL[:, :N_PL].argmax(axis=1)
    c_bpl = logL.argmax(axis=1)
    res = {}
    res["pl_reg"] = plug_in(Pobs, regression_cell(I))
    res["pl_fit"] = plug_in(Pobs, c_pl)
    res["bpl_fit"] = plug_in(Pobs, c_bpl)
    if with_cal:
        res["pl_cal"] = (calibrate(G["CAL_PL"], c_pl, res["pl_fit"][0]), res["pl_fit"][1])
        res["bpl_cal"] = (calibrate(G["CAL_BPL"], c_bpl, res["bpl_fit"][0]), res["bpl_fit"][1])
        p_avg, p_sup = calibrate_set(G["CAL_BPL"], logL, res["bpl_fit"][0], G["cfg"]["delta"])
        res["bpl_avg"] = (p_avg, res["bpl_fit"][1])
        res["bpl_sup"] = (p_sup, res["bpl_fit"][1])
    if with_marg:
        res["bpl_marg"] = marginalised(Pobs, logL)
    return res, Pobs, c_bpl


# ------------------------------------------------------- pool workers
def w_bank(job):
    cells, mb, seed = job
    rng = np.random.default_rng(seed)
    c = G["cfg"]
    bank, mus, Ts, Ss = [], [], [], []
    for cell in cells:
        X = null_simulate(rng, psd_shape(*cell), mb)
        P = ls_power(X)
        mu = P.mean(axis=0)
        bank.append(P.astype(np.float32))
        mus.append(mu)
        Ts.append(np.sort((P / mu).max(axis=1)))
        Ss.append(fft_periodogram(X).mean(axis=0))
    return np.array(bank), np.array(mus), np.array(Ts), np.array(Ss)


def w_calib(job):
    """Null distribution of the best-fit p-value for noise drawn from
    each grid cell (the second level of the double bootstrap)."""
    idxs, ncal, seed = job
    rng = np.random.default_rng(seed)
    c = G["cfg"]
    out_pl, out_bpl = [], []
    for ci in idxs:
        X = null_simulate(rng, psd_shape(*CELLS[ci]), ncal)
        res, _, _ = analyse(X, with_marg=False, with_cal=False)
        out_bpl.append(np.sort(res["bpl_fit"][0]))
        out_pl.append(np.sort(res["pl_fit"][0]) if ci < N_PL else None)
    return idxs, out_pl, out_bpl


def w_scenario(job):
    tr, signals, K, seed = job
    rng = np.random.default_rng(seed)
    c = G["cfg"]
    t = np.arange(c["n"]) * c["dt"]
    # oracle null: the true noise process, no signal
    Po = ls_power(make_noise(rng, tr, c["M"]))
    mu_o = Po.mean(axis=0)
    T_o = np.sort((Po / mu_o).max(axis=1))
    del Po
    rows = []
    for sig in signals:
        X = make_noise(rng, tr, K)
        if sig is not None:
            per_in, amp = sig
            ph = rng.uniform(0, 2 * np.pi, size=(K, 1))
            X = standardise(X + amp * np.sin(2 * np.pi * t[None, :] / (per_in * YEAR) + ph))
        res, Pobs, c_bpl = analyse(X, with_marg=c["marg"])
        Z = Pobs / mu_o
        j = Z.argmax(axis=1)
        T = Z[np.arange(K), j]
        res["oracle"] = ((c["M"] - np.searchsorted(T_o, T, side="left") + 1.0) / (c["M"] + 1.0),
                         1.0 / c["freqs"][j] / YEAR)
        row = dict(name=tr["name"], sig=sig, K=K, frac_bend=float((c_bpl >= N_PL).mean()))
        for k, (p, per) in res.items():
            if sig is None:
                row[k] = (int((p < P2SIG).sum()), int((p < P3SIG).sum()))
            else:
                ok = np.abs(per - sig[0]) / sig[0] < 0.15
                row[k] = (int(((p < P2SIG) & ok).sum()), int(((p < P3SIG) & ok).sum()))
        rows.append(row)
    return rows


def pct(k, n):
    return 100.0 * k / n, 100.0 * np.sqrt(max(k, 1)) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=float, default=18.0)
    ap.add_argument("--dt", type=float, default=28.0)
    ap.add_argument("--K", type=int, default=6000, help="noise light curves per true PSD")
    ap.add_argument("--Kpow", type=int, default=2000, help="light curves per injected signal")
    ap.add_argument("--M", type=int, default=20000, help="oracle simulations")
    ap.add_argument("--bank", type=int, default=3000, help="simulations per grid cell")
    ap.add_argument("--ncal", type=int, default=6000, help="calibration simulations per cell")
    ap.add_argument("--stretch", type=int, default=8, help="simulated length / used length")
    ap.add_argument("--wmin", type=float, default=1e-3)
    ap.add_argument("--delta", type=float, default=8.0,
                    help="log-likelihood depth of the confidence set of PSD shapes")
    ap.add_argument("--pmin", type=float, default=0.5)
    ap.add_argument("--cycles", type=float, default=3.0)
    ap.add_argument("--oversample", type=float, default=5.0)
    ap.add_argument("--no-power", action="store_true")
    ap.add_argument("--no-marg", action="store_true")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--nproc", type=int, default=0)
    ap.add_argument("--out", type=str, default="final")
    ap.add_argument("--emp-truths", type=float, nargs="+", default=None,
                    help="sigma(ln F) of E13 noise models; replaces the default noise models")
    ap.add_argument("--null-gen", choices=["tk", "emp"], default="tk")
    ap.add_argument("--null-sig", type=float, default=0.5)
    ap.add_argument("--emp-iter", type=int, default=200)
    a = ap.parse_args()
    global FAR_TRUTHS, POWER_TRUTHS
    if a.emp_truths:
        FAR_TRUTHS = [noise(*s, emp=sg) for sg in a.emp_truths for s in EMP_SHAPES]
        POWER_TRUTHS = [noise(*s, emp=sg) for sg in a.emp_truths for s in EMP_SHAPES
                        if s in ((1.0, 1.0, 1.0), (0.0, 2.0, 1.0))]

    n = int(round(a.years * YEAR / a.dt))
    Ttot = n * a.dt
    freqs = np.arange(a.cycles / Ttot, 1.0 / (a.pmin * YEAR), 1.0 / (a.oversample * Ttot))
    G["cfg"] = dict(n=n, dt=a.dt, M=a.M, freqs=freqs, stretch=a.stretch, wmin=a.wmin,
                    marg=not a.no_marg, delta=a.delta, null_gen=a.null_gen,
                    null_sig=a.null_sig, emp_iter=a.emp_iter)
    G["ls"] = build_ls(np.arange(n) * a.dt, freqs)
    nproc = a.nproc or cpu_count()
    ss = iter(np.random.SeedSequence(a.seed).spawn(4 * nproc + 200))
    print(f"{n} bins of {a.dt:g} d ({Ttot / YEAR:.1f} yr); {freqs.size} trial periods "
          f"{a.pmin:g}-{Ttot / YEAR / a.cycles:.1f} yr; {len(CELLS)} null shapes; "
          f"stretch {a.stretch}; null generator {a.null_gen}"
          + (f" (sigma ln F {a.null_sig:g})" if a.null_gen == "emp" else "")
          + (f"; E13 noise models, sigma ln F {a.emp_truths}" if a.emp_truths else ""), flush=True)
    t0 = time.time()

    parts = [p for p in np.array_split(np.arange(len(CELLS)), 4 * nproc) if p.size]
    with Pool(nproc) as pool:
        res = pool.map(w_bank, [([CELLS[i] for i in p], a.bank, next(ss)) for p in parts])
    G["BANK"] = np.concatenate([r[0] for r in res])
    G["MU"] = np.concatenate([r[1] for r in res])
    G["T"] = np.concatenate([r[2] for r in res])
    G["S"] = np.concatenate([r[3] for r in res])
    del res
    print(f"bank ready after {time.time() - t0:.0f} s", flush=True)

    with Pool(nproc) as pool:
        res = pool.map(w_calib, [(list(p), a.ncal, next(ss)) for p in parts])
    cal_pl = [None] * N_PL
    cal_bpl = [None] * len(CELLS)
    for idxs, o_pl, o_bpl in res:
        for ci, x_pl, x_bpl in zip(idxs, o_pl, o_bpl):
            cal_bpl[ci] = x_bpl
            if ci < N_PL:
                cal_pl[ci] = x_pl
    G["CAL_PL"] = np.array(cal_pl)
    G["CAL_BPL"] = np.array(cal_bpl)
    print(f"calibration ready after {time.time() - t0:.0f} s", flush=True)

    jobs = [(tr, [None], a.K, next(ss)) for tr in FAR_TRUTHS]
    if not a.no_power:
        jobs += [(tr, [(per, amp) for amp in POWER_AMPS], a.Kpow, next(ss))
                 for tr in POWER_TRUTHS for per in POWER_PERIODS]
    with Pool(nproc) as pool:
        out = pool.map(w_scenario, jobs, chunksize=1)
    rows = [r for rs in out for r in rs]
    far = [r for r in rows if r["sig"] is None]
    powr = [r for r in rows if r["sig"] is not None]
    methods = [m for m in METHODS if m in rows[0]]
    print(f"done in {time.time() - t0:.0f} s on {nproc} process(es)\n")

    # ----------------------------------------------------------- tables
    with open(f"{a.out}_far.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true_noise", "n_lc", "frac_bending_chosen"]
                   + [f"{m}_{s}" for m in methods for s in ("2sig_%", "3sig_%", "3sig_err_%")])
        for r in far:
            line = [r["name"], r["K"], f"{r['frac_bend']:.3f}"]
            for m in methods:
                line += [f"{pct(r[m][0], r['K'])[0]:.2f}", f"{pct(r[m][1], r['K'])[0]:.3f}",
                         f"{pct(r[m][1], r['K'])[1]:.3f}"]
            w.writerow(line)
    print(f"FALSE-ALARM RATE, trials-corrected '3 sigma', in % (nominal {100 * P3SIG:.2f}); "
          f"2 sigma in brackets (nominal {100 * P2SIG:.2f})")
    print(f"{'true noise':42s}" + "".join(f"{m:>14s}" for m in methods))
    for r in far:
        print(f"{r['name']:42s}" + "".join(
            f"{pct(r[m][1], r['K'])[0]:6.2f} ({pct(r[m][0], r['K'])[0]:4.1f})" for m in methods))

    if powr:
        with open(f"{a.out}_power.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["true_noise", "period_yr", "amplitude", "n_lc"]
                       + [f"{m}_{s}" for m in methods for s in ("2sig_%", "3sig_%")])
            for r in powr:
                w.writerow([r["name"], r["sig"][0], r["sig"][1], r["K"]]
                           + [f"{pct(r[m][i], r['K'])[0]:.2f}" for m in methods for i in (0, 1)])
        print("\nDETECTION RATE at '3 sigma' with the right period, in %")
        print(f"{'true noise':22s} {'P[yr]':>5s} {'amp':>5s}" + "".join(f"{m:>10s}" for m in methods))
        for r in powr:
            print(f"{r['name']:22s} {r['sig'][0]:5.1f} {r['sig'][1]:5.2f}"
                  + "".join(f"{pct(r[m][1], r['K'])[0]:10.1f}" for m in methods))

    # ------------------------------------------------------------ plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sty = {"pl_reg": ("s", "#d62728", "none"), "pl_fit": ("o", "#d62728", "#d62728"),
           "pl_cal": ("^", "#ff7f0e", "#ff7f0e"), "bpl_fit": ("D", "#2ca02c", "none"),
           "bpl_marg": ("v", "#17becf", "#17becf"), "bpl_cal": ("D", "#2ca02c", "#2ca02c"),
           "bpl_avg": ("P", "#9467bd", "#9467bd"), "bpl_sup": ("*", "#1f77b4", "#1f77b4"),
           "oracle": ("x", "0.3", "0.3")}
    y = np.arange(len(far))[::-1]
    fig, ax = plt.subplots(figsize=(9.5, 7.4))
    for m in methods:
        mk, col, face = sty[m]
        v = np.array([pct(r[m][1], r["K"]) for r in far])
        ax.errorbar(np.maximum(v[:, 0], 100.0 / a.K / 2), y, xerr=v[:, 1], fmt=mk, color=col,
                    mfc=face, label=LABELS[m], ms=7, capsize=2, ls="none")
    ax.axvline(100 * P3SIG, color="k", ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels([r["name"] for r in far], fontsize=8)
    ax.set_xlabel("Noise light curves with a trials-corrected '3$\\sigma$' period [%]  "
                  "(dashed: nominal 0.27)")
    #ax.set_title(f"False-alarm rate: {a.years:g} yr of {a.dt:g}-day bins, no periodic signal")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=3, frameon=False)
   # ax.grid(axis="x", which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{a.out}_far.png", dpi=160)

    if powr:
        fig, axes = plt.subplots(len(POWER_PERIODS), len(POWER_TRUTHS), figsize=(12.5, 7),
                                 sharex=True, sharey=True)
        for ci, tr in enumerate(POWER_TRUTHS):
            for ri, per in enumerate(POWER_PERIODS):
                ax = axes[ri, ci]
                sel = [r for r in powr if r["name"] == tr["name"] and r["sig"][0] == per]
                for m in methods:
                    mk, col, face = sty[m]
                    ax.plot([r["sig"][1] for r in sel],
                            [pct(r[m][1], r["K"])[0] for r in sel], marker=mk, color=col,
                            mfc=face, label=LABELS[m], lw=1, ms=6)
               # ax.set_title(f"noise: {tr['name']};  period {per} yr", fontsize=9)
               # ax.grid(alpha=0.25)
        for ax in axes[-1]:
            ax.set_xlabel("Sinusoid amplitude / noise rms")
        for ax in axes[:, 0]:
            ax.set_ylabel("Detected at '3$\\sigma$' [%]")
        axes[0, 0].legend(fontsize=7, loc="upper left")
        fig.tight_layout()
        fig.savefig(f"{a.out}_power.png", dpi=160)
    print(f"\nwrote {a.out}_far.csv/.png" + (f", {a.out}_power.csv/.png" if powr else ""))


if __name__ == "__main__":
    main()
