import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from seqqkd import (EPS_PE, FEC, PA_OVH, U_mu_mix, azuma_chain, bin_chain, design_fixed, fixed_chain, geometric_looks, h2, kato_chain,
                    key_length, L_mu_bin, L_mu_mix, mix_chain, per_unique, serf_bound)
import seqqkd_decoy as dk

PX = 0.1
SX = PX ** 2
SZ = (1 - PX) ** 2
RATIO = SZ / SX
E1 = E2 = EPS_PE / 2


def bounds_at(n, q):
    n = np.atleast_1d(np.asarray(n, float))
    sT, nX, nK = n * SX * q, n * SX, n * SZ
    des = design_fixed(q, 1e7, SX, SZ, EPS_PE)
    B = {
        "mix": mix_chain(sT, n, RATIO, E1, E2),
        "fixed": fixed_chain(sT, n, RATIO, E1, E2, des),
        "kato": np.array([kato_chain(np.array([a]), b, RATIO, E1, E2, q, SX, SZ)[0] for a, b in zip(sT, n)]),
        "bin": np.array([bin_chain(np.array([a]), b, RATIO, E1, E2)[0] for a, b in zip(sT, n)]),
        "azuma": azuma_chain(sT, n, RATIO, E1, E2),
        "serf": serf_bound(sT, nX, nK, EPS_PE),
    }
    out = {}
    for k, v in B.items():
        v = np.nan_to_num(np.asarray(v, float), nan=np.inf)
        out[k] = np.nan_to_num(key_length(nK, np.minimum(v, nK), q), nan=0.0)
    return out


def first_positive(method, q):
    lo, hi = 3.0, 9.5
    if bounds_at(10 ** hi, q)[method][0] <= 0:
        return np.nan
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if bounds_at(10 ** mid, q)[method][0] > 0:
            hi = mid
        else:
            lo = mid
    return 10 ** hi


def run_tightness(out):
    ns = np.unique(np.round(np.logspace(4, 9, 51)))
    rows, thr = [], []
    for q in (0.01, 0.03, 0.05):
        keys = bounds_at(ns, q)
        for m, v in keys.items():
            rows += [{"qber": q, "method": m, "n": int(n), "key_bits": float(k)} for n, k in zip(ns, v)]
        for m in ("bin", "mix", "kato", "serf", "fixed", "azuma"):
            thr.append({"qber": q, "method": m, "n_first_positive": first_positive(m, q)})
    pd.DataFrame(rows).to_csv(out / "tightness_grid.csv", index=False)
    pd.DataFrame(thr).to_csv(out / "positive_key_threshold.csv", index=False)


def run_coverage(out, trials):
    looks = np.unique(np.round(1e3 * 1.02 ** np.arange(0, 466)).astype(np.int64))
    looks = looks[looks <= 10_000_000]
    J = len(looks)
    eps = 0.01
    e1 = e2 = eps / 2
    des = design_fixed(0.03, 1e5, SX, SZ, eps)
    names = ["mix", "fixed", "bin", "kato", "serf"]
    rows = []
    for si, scen in enumerate(["iid", "drift", "adaptive", "quota"]):
        rng = np.random.default_rng(100 + si)
        F = {m: np.zeros((trials, J), bool) for m in names}
        nX = np.zeros(trials)
        sT = np.zeros(trials)
        nK = np.zeros(trials)
        LK = np.zeros(trials)
        tau = np.full(trials, -1)
        prev = 0
        for j, n in enumerate(looks):
            dn = int(n - prev)
            prev = n
            if scen == "iid":
                q = np.full(trials, 0.03)
            elif scen == "drift":
                q = np.full(trials, 0.01 + 0.05 * j / (J - 1))
            elif scen == "adaptive":
                run = np.where(nX > 0, sT / np.maximum(nX, 1), 0.0)
                f = np.where(run < 0.03, 0.2, 0.0)
                q = (1 - f) * 0.02 + f * 0.25
            else:
                f = np.where(nX >= 300, 0.4, 0.0)
                q = (1 - f) * 0.02 + f * 0.25
            t = rng.binomial(dn, SX, size=trials)
            k = rng.binomial(dn - t, SZ / (1 - SX))
            sT += rng.binomial(t, q)
            nX += t
            LK += rng.binomial(k, q)
            nK += k
            fn = float(n)
            Bs = {
                "mix": per_unique(lambda u: mix_chain(u, fn, RATIO, e1, e2), sT),
                "fixed": fixed_chain(sT, fn, RATIO, e1, e2, des),
                "bin": per_unique(lambda u: bin_chain(u, fn, RATIO, e1, e2), sT),
                "kato": per_unique(lambda u: kato_chain(u, fn, RATIO, e1, e2, 0.03, SX, SZ), sT),
                "serf": serf_bound(sT, nX, nK, eps),
            }
            for m in names:
                F[m][:, j] = LK > Bs[m]
            if scen == "quota":
                hit = (tau < 0) & (nX >= 300) & (nK >= 30000)
                tau = np.where(hit, j, tau)
        for m, M in F.items():
            for nl, fail in ((1, M[:, -1]), (11, M[:, ::46].any(1)), (466, M.any(1))):
                rows.append({"scenario": scen, "method": m, "looks": nl, "fail_prob": float(fail.mean()), "trials": trials})
            if scen == "quota":
                ok = tau >= 0
                rows.append({"scenario": scen, "method": m, "looks": "at_quota_stop", "fail_prob": float(M[np.arange(trials)[ok], tau[ok]].mean()), "trials": trials})
    pd.DataFrame(rows).to_csv(out / "coverage_failure.csv", index=False)


def det_key(method, n, q, qd=None):
    n = np.atleast_1d(np.asarray(n, float))
    sT, nK = n * SX * q, n * SZ
    if method == "mix":
        B = np.array([mix_chain(np.array([s]), nn, RATIO, E1, E2)[0] for s, nn in zip(sT, n)])
    else:
        B = np.array([kato_chain(np.array([s]), nn, RATIO, E1, E2, qd, SX, SZ)[0] for s, nn in zip(sT, n)])
    return key_length(nK, B, q)


def n_needed(method, q, ell, qd=None, lo=1e4, hi=1e10):
    a, b = np.log(lo), np.log(hi)
    if det_key(method, hi, q, qd)[0] < ell:
        return np.inf
    for _ in range(60):
        m = 0.5 * (a + b)
        if det_key(method, np.exp(m), q, qd)[0] >= ell:
            b = m
        else:
            a = m
    return float(np.exp(b))


def seq_run(q, trials, seed, looks, ell):
    rng = np.random.default_rng(seed)
    sT = np.zeros(trials)
    nK = np.zeros(trials)
    tau = np.full(trials, np.nan)
    active = np.ones(trials, bool)
    prev = 0
    for n in looks:
        dn = int(n - prev)
        prev = n
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        t = rng.binomial(dn, SX, size=idx.size)
        k = rng.binomial(dn - t, SZ / (1 - SX))
        sT[idx] += rng.binomial(t, q)
        nK[idx] += k
        B = per_unique(lambda u: mix_chain(u, float(n), RATIO, E1, E2), sT[idx])
        hit = key_length(nK[idx], B, q) >= ell
        tau[idx[hit]] = n
        active[idx[hit]] = False
    return tau


def block_run(q, qd, Nd, trials, seed, ell, nmax):
    rng = np.random.default_rng(seed)
    acc = np.zeros(trials)
    nb = np.zeros(trials, int)
    done = np.zeros(trials, bool)
    for _ in range(int(nmax // Nd)):
        idx = np.where(~done)[0]
        if idx.size == 0:
            break
        t = rng.binomial(int(Nd), SX, size=idx.size)
        k = rng.binomial(int(Nd) - t, SZ / (1 - SX))
        s = rng.binomial(t, q)
        B = per_unique(lambda u: kato_chain(u, float(int(Nd)), RATIO, E1, E2, qd, SX, SZ), s)
        acc[idx] += key_length(k, B, q)
        nb[idx] += 1
        done[idx[acc[idx] >= ell]] = True
    return np.where(done, nb * int(Nd), np.nan)


def n95(q, n0, seed, ell, draws):
    rng = np.random.default_rng(seed)

    def p5(N):
        N = int(N)
        t = rng.binomial(N, SX, size=draws)
        k = rng.binomial(N - t, SZ / (1 - SX))
        s = rng.binomial(t, q)
        B = per_unique(lambda u: kato_chain(u, float(N), RATIO, E1, E2, q, SX, SZ), s)
        return np.percentile(key_length(k, B, q), 5)

    a, b = np.log(n0), np.log(n0 * 1.5)
    while p5(np.exp(b)) < ell:
        b += 0.2
    for _ in range(22):
        m = 0.5 * (a + b)
        if p5(np.exp(m)) >= ell:
            b = m
        else:
            a = m
    return float(np.exp(b))


def summarize(v):
    m = float(np.nanmean(v))
    se = float(np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum())) if np.isfinite(v).sum() > 1 else 0.0
    return m, m - 1.96 * se, m + 1.96 * se


def run_target(out, trials, draws):
    ell, nmax = 1e6, 2e8
    looks = geometric_looks(1e4, nmax, 1.02)
    Nd = {qd: n_needed("kato", qd, ell, qd) for qd in (0.02, 0.05)}
    rows = []
    for i, q in enumerate([0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]):
        rec = {"q": q, "n_det_mix": n_needed("mix", q, ell), "n_oracle_kato": n_needed("kato", q, ell, q)}
        rec["N95_oracle"] = n95(q, rec["n_oracle_kato"], 700 + i, ell, draws)
        runs = {
            "seq": seq_run(q, trials, 1000 + i, looks, ell),
            "blk2": block_run(q, 0.02, Nd[0.02], trials, 2000 + 10 * i + 2, ell, nmax),
            "blk5": block_run(q, 0.05, Nd[0.05], trials, 2000 + 10 * i + 5, ell, nmax),
            "oracle": block_run(q, q, rec["n_oracle_kato"], trials, 3000 + i, ell, nmax),
            "oracle95": block_run(q, q, rec["N95_oracle"], trials, 4000 + i, ell, nmax),
        }
        for k, v in runs.items():
            rec[f"{k}_mean"], rec[f"{k}_lo"], rec[f"{k}_hi"] = summarize(v)
            rec[f"{k}_p95"] = float(np.nanpercentile(v, 95))
            rec[f"{k}_success"] = float(np.isfinite(v).mean())
        rows.append(rec)
    pd.DataFrame(rows).to_csv(out / "target_key_rounds.csv", index=False)


def run_abort(out, trials, fa_trials):
    ell, nmax, alpha = 1e6, 1e8, 1e-6
    looks = geometric_looks(1e3, nmax, 1.02)
    a, b = 0.02, 0.2
    for _ in range(50):
        m = 0.5 * (a + b)
        if det_key("mix", nmax, m)[0] >= ell:
            a = m
        else:
            b = m
    qcrit = a
    rows = []
    for i, f in enumerate([0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0]):
        rng = np.random.default_rng(500 + i)
        q = (1 - f) * 0.02 + 0.25 * f
        sT = np.zeros(trials)
        nK = np.zeros(trials)
        ta = np.full(trials, np.nan)
        tk = np.full(trials, np.nan)
        active = np.ones(trials, bool)
        prev = 0
        for n in looks:
            dn = int(n - prev)
            prev = n
            idx = np.where(active)[0]
            if idx.size == 0:
                break
            t = rng.binomial(dn, SX, size=idx.size)
            k = rng.binomial(dn - t, SZ / (1 - SX))
            sT[idx] += rng.binomial(t, q)
            nK[idx] += k
            lo = per_unique(lambda u: L_mu_mix(u, float(n), alpha), sT[idx])
            ab = lo / (n * SX) > qcrit
            ta[idx[ab]] = n
            rest = idx[~ab]
            if rest.size:
                B = per_unique(lambda u: mix_chain(u, float(n), RATIO, E1, E2), sT[rest])
                hit = key_length(nK[rest], B, q) >= ell
                tk[rest[hit]] = n
                active[rest[hit]] = False
            active[idx[ab]] = False
        dec = np.where(np.isfinite(ta), ta, tk)
        mean, lo95, hi95 = summarize(dec)
        rows.append({"f": f, "q": q, "p_abort": float(np.isfinite(ta).mean()), "p_key": float(np.isfinite(tk).mean()), "p_undecided": float(active.mean()),
                     "mean_decision": mean, "lo": lo95, "hi": hi95, "p05": float(np.nanpercentile(dec, 5)), "p95": float(np.nanpercentile(dec, 95))})
    pd.DataFrame(rows).to_csv(out / "early_abort_decisions.csv", index=False)
    rng = np.random.default_rng(77)
    lk = geometric_looks(1e3, 1e7, 1.02)
    sT = np.zeros(fa_trials)
    fm = np.zeros(fa_trials, bool)
    fb = np.zeros(fa_trials, bool)
    fl = np.zeros(fa_trials, bool)
    prev = 0
    for j, n in enumerate(lk):
        dn = int(n - prev)
        prev = n
        sT += rng.binomial(rng.binomial(dn, SX, size=fa_trials), 0.02)
        lm = per_unique(lambda u: L_mu_mix(u, float(n), 0.01), sT)
        lb = per_unique(lambda u: L_mu_bin(u, np.full_like(u, float(n)), 0.01), sT)
        fm |= lm / (n * SX) > 0.0205
        fb |= lb / (n * SX) > 0.0205
        if j == len(lk) - 1:
            fl = lb / (n * SX) > 0.0205
    fa = {"qcrit": qcrit, "trials": fa_trials, "anytime_mix": float(fm.mean()), "naive_cp_all_looks": float(fb.mean()), "cp_last_look": float(fl.mean())}
    (out / "false_abort.json").write_text(json.dumps(fa, indent=1))


def seq_public_leak(q, trials, seed, looks, ell, eps_ec=1e-3):
    rng = np.random.default_rng(seed)
    sT = np.zeros(trials)
    nK = np.zeros(trials)
    zE = np.zeros(trials)
    tau = np.full(trials, np.nan)
    ec_ok = np.zeros(trials, bool)
    qu_stop = np.full(trials, np.nan)
    active = np.ones(trials, bool)
    prev = 0
    for n in looks:
        dn = int(n - prev)
        prev = n
        idx = np.where(active)[0]
        if idx.size == 0:
            break
        t = rng.binomial(dn, SX, size=idx.size)
        k = rng.binomial(dn - t, SZ / (1 - SX))
        sT[idx] += rng.binomial(t, q)
        nK[idx] += k
        zE[idx] += rng.binomial(k, q)
        B = per_unique(lambda u: mix_chain(u, float(n), RATIO, E1, E2), sT[idx])
        qU = np.minimum(per_unique(lambda u: U_mu_mix(u, float(n), eps_ec), sT[idx]) / (n * SX), 0.5)
        nk = nK[idx]
        e = np.where(nk > 0, B / np.maximum(nk, 1.0), 0.5)
        lk = np.maximum(nk * (1 - h2(e)) - FEC * nk * h2(qU) - PA_OVH, 0.0)
        hit = lk >= ell
        hi = idx[hit]
        tau[hi] = n
        ec_ok[hi] = zE[hi] / np.maximum(nK[hi], 1.0) <= qU[hit]
        qu_stop[hi] = qU[hit]
        active[hi] = False
    return tau, ec_ok, qu_stop


def iterative_sifting(trials, seed, mX=3000, mK=300000, f_after=1.0, block=200, eps=0.01):
    rng = np.random.default_rng(seed)
    nX = np.zeros(trials, np.int64)
    nK = np.zeros(trials, np.int64)
    n = np.zeros(trials, np.int64)
    T_all = np.zeros(trials, np.int64)
    T_first = np.zeros(trials, np.int64)
    E = np.zeros(trials, np.int64)
    done = np.zeros(trials, bool)
    while not done.all():
        idx = np.where(~done)[0]
        met = nX[idx] >= mX
        q = np.where(met, (1 - f_after) * 0.02 + f_after * 0.25, 0.02)
        t = rng.binomial(block, SX, size=idx.size)
        k = rng.binomial(block - t, SZ / (1 - SX))
        te = rng.binomial(t, q)
        ke = rng.binomial(k, q)
        take = np.minimum(np.clip(mX - nX[idx], 0, None), t)
        ef = np.zeros(idx.size, np.int64)
        sel = take > 0
        if sel.any():
            ef[sel] = rng.hypergeometric(te[sel], t[sel] - te[sel], take[sel])
        T_first[idx] += ef
        T_all[idx] += te
        nX[idx] += t
        nK[idx] += k
        E[idx] += ke
        n[idx] += block
        done[idx] = (nX[idx] >= mX) & (nK[idx] >= mK)
    e1 = e2 = eps / 2
    B_serf_first = serf_bound(T_first.astype(float), np.full(trials, float(mX)), nK.astype(float), eps)
    B_mix_all = np.array([mix_chain(np.array([float(a)]), float(b), RATIO, e1, e2)[0] for a, b in zip(T_all, n)])
    B_mix_first = np.array([mix_chain(np.array([float(a)]), float(b), RATIO, e1, e2)[0] for a, b in zip(T_first, n)])
    B_serf_all = serf_bound(T_all.astype(float), nX.astype(float), nK.astype(float), eps)
    return {"f_after": f_after, "fail_serfling_first_mX": float((E >= B_serf_first).mean()), "fail_serfling_all_tests": float((E >= B_serf_all).mean()),
            "fail_mixture_all_tests": float((E >= B_mix_all).mean()), "fail_mixture_first_mX": float((E >= B_mix_first).mean()),
            "mean_rounds": float(n.mean()), "mean_key_rounds": float(nK.mean()), "mean_test_rounds": float(nX.mean()),
            "qber_first_mX": float((T_first / mX).mean()), "qber_all_tests": float((T_all / nX).mean()), "phase_error_rate": float((E / nK).mean()),
            "serf_first_bound_rate": float((B_serf_first / nK).mean()), "mix_all_bound_rate": float((B_mix_all / nK).mean())}


def coverage_tight(trials, seed, eps, looks, q0=0.03):
    rng = np.random.default_rng(seed)
    e1 = e2 = eps / 2
    J = len(looks)
    sT = np.zeros(trials)
    LK = np.zeros(trials)
    fa = {m: np.zeros(trials, bool) for m in ("mix", "bin")}
    f11 = {m: np.zeros(trials, bool) for m in ("mix", "bin")}
    flast = {}
    prev = 0
    for j, n in enumerate(looks):
        dn = int(n - prev)
        prev = n
        t = rng.binomial(dn, SX, size=trials)
        k = rng.binomial(dn - t, SZ / (1 - SX))
        sT += rng.binomial(t, q0)
        LK += rng.binomial(k, q0)
        fn = float(n)
        Bm = per_unique(lambda u: mix_chain(u, fn, RATIO, e1, e2), sT)
        Bb = per_unique(lambda u: bin_chain(u, fn, RATIO, e1, e2), sT)
        for m, Bx in (("mix", Bm), ("bin", Bb)):
            bad = LK > Bx
            fa[m] |= bad
            if j % 46 == 0:
                f11[m] |= bad
            if j == J - 1:
                flast[m] = bad
    return [{"method": m, "eps": eps, "trials": trials, "fail_any_466": float(fa[m].mean()), "fail_any_11": float(f11[m].mean()),
             "fail_last": float(flast[m].mean()), "failures_466": int(fa[m].sum())} for m in fa]


def target_aware(trials, seed, looks, eps=0.01, ell=1e5, trigger=0.7, f_att=0.3):
    rng = np.random.default_rng(seed)
    e1 = e2 = eps / 2
    sT = np.zeros(trials)
    nK = np.zeros(trials)
    LK = np.zeros(trials)
    attack = np.zeros(trials, bool)
    stopped = np.zeros(trials, bool)
    fail_stop = {m: np.zeros(trials, bool) for m in ("mix", "bin")}
    fail_any = {m: np.zeros(trials, bool) for m in ("mix", "bin")}
    tau = np.full(trials, np.nan)
    prev = 0
    for n in looks:
        dn = int(n - prev)
        prev = n
        q = np.where(attack, (1 - f_att) * 0.02 + f_att * 0.25, 0.02)
        t = rng.binomial(dn, SX, size=trials)
        k = rng.binomial(dn - t, SZ / (1 - SX))
        sT += rng.binomial(t, q)
        nK += k
        LK += rng.binomial(k, q)
        fn = float(n)
        Bm = per_unique(lambda u: mix_chain(u, fn, RATIO, e1, e2), sT)
        Bb = per_unique(lambda u: bin_chain(u, fn, RATIO, e1, e2), sT)
        lk = np.maximum(nK * (1 - h2(np.where(nK > 0, Bm / np.maximum(nK, 1), 0.5))) - FEC * nK * h2(0.02) - PA_OVH, 0.0)
        live = ~stopped
        for m, Bx in (("mix", Bm), ("bin", Bb)):
            fail_any[m] |= live & (LK > Bx)
        hit = live & (lk >= ell)
        for m, Bx in (("mix", Bm), ("bin", Bb)):
            fail_stop[m] |= hit & (LK > Bx)
        tau = np.where(hit, n, tau)
        stopped |= hit
        attack |= live & (lk >= trigger * ell)
    return {"eps": eps, "ell_target": ell, "trigger_fraction": trigger, "attack_fraction": f_att, "trials": trials, "stopped": float(stopped.mean()),
            "median_tau": float(np.nanmedian(tau)), **{f"{m}_fail_at_stop": float(fail_stop[m].mean()) for m in fail_stop},
            **{f"{m}_fail_any_before_stop": float(fail_any[m].mean()) for m in fail_any}}


def run_gaps(out, n_pub, n_iter, n_tight, n_aware):
    ell, nmax = 1e6, 2e8
    qs = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
    looks2 = geometric_looks(1e4, nmax, 1.02)
    looks05 = geometric_looks(1e4, nmax, 1.005)
    rows = []
    for i, q in enumerate(qs):
        nd = n_needed("mix", q, ell)
        tau, ok, qu = seq_public_leak(q, n_pub, 1000 + i, looks2, ell)
        m, lo, hi = summarize(tau)
        rows.append({"q": q, "n_det_mix": nd, "pub_mean": m, "pub_lo": lo, "pub_hi": hi, "pub_over_ideal_pct": 100 * (m / nd - 1),
                     "pub_reached": float(np.isfinite(tau).mean()), "ec_success": float(ok[np.isfinite(tau)].mean()), "mean_qU_at_stop": float(np.nanmean(qu))})
    pd.DataFrame(rows).to_csv(out / "gap_public_leak.csv", index=False)
    rows = []
    for q in (0.01, 0.03, 0.05):
        i = qs.index(q)
        nd = n_needed("mix", q, ell)
        tau = seq_run(q, n_pub, 1000 + i, looks05, ell)
        m, lo, hi = summarize(tau)
        rows.append({"q": q, "looks_ratio": 1.005, "dense_mean": m, "dense_lo": lo, "dense_hi": hi, "dense_over_ideal_pct": 100 * (m / nd - 1),
                     "dense_p95_over_ideal_pct": 100 * (float(np.nanpercentile(tau, 95)) / nd - 1), "reached": float(np.isfinite(tau).mean())})
    pd.DataFrame(rows).to_csv(out / "gap_dense_looks.csv", index=False)
    pd.DataFrame([iterative_sifting(n_iter, 900 + int(10 * f), f_after=f) for f in (0.5, 1.0)]).to_csv(out / "gap_iterative_sifting.csv", index=False)
    looks = np.unique(np.round(1e3 * 1.02 ** np.arange(0, 466)).astype(np.int64))
    looks = looks[looks <= 10_000_000]
    pd.DataFrame(coverage_tight(n_tight, 4242, 1e-3, looks)).to_csv(out / "gap_tight_target.csv", index=False)
    pd.DataFrame([target_aware(n_aware, 5151, looks)]).to_csv(out / "gap_target_aware.csv", index=False)


def run_decoy(out, step_km):
    eps = EPS_PE
    Ls = np.arange(0, 301, step_km, dtype=float)
    rows = []
    for N in (1e9, 1e10, 1e11):
        for meth in ("mix", "bin"):
            for L in Ls:
                rows.append({"N": N, "method": meth, "L_km": L, "key_bits": dk.expected_key(N, L, dk.MUS, dk.PS, dk.PX_DECOY, eps, meth)})
    for L in Ls:
        rows.append({"N": np.inf, "method": "asymptotic", "L_km": L, "key_bits": dk.asymptotic_key(L)})
    pd.DataFrame(rows).to_csv(out / "decoy_key_vs_distance.csv", index=False)

    def maxdist(N, meth):
        f = (lambda L: dk.expected_key(N, L, dk.MUS, dk.PS, dk.PX_DECOY, eps, meth)) if np.isfinite(N) else dk.asymptotic_key
        lo, hi = 0.0, 400.0
        if f(hi) > 0:
            return np.inf
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        return lo

    mx = [{"N": N, "method": m, "max_distance_km": maxdist(N, m)} for N in (1e9, 1e10, 1e11) for m in ("mix", "bin")]
    mx.append({"N": np.inf, "method": "asymptotic", "max_distance_km": maxdist(np.inf, "asymptotic")})
    pd.DataFrame(mx).to_csv(out / "decoy_max_distance.csv", index=False)


def run_satellite(out, trials, ell=1.5e6):
    eps_each = EPS_PE / 9
    rows = []
    for delta in (0.0, 1.5, 3.0, 4.5):
        xs, ks = dk.satellite_expected_curve(delta, eps_each)
        rows += [{"delta_db": delta, "passes": a, "expected_key_bits": b} for a, b in zip(xs, ks)]
    pd.DataFrame(rows).to_csv(out / "satellite_expected_key.csv", index=False)
    used, deltas = dk.satellite_sequential(trials, 77, ell, eps_each)
    sat = {"sequential": used}
    first = {}
    for P, lab in ((2, "block_optimistic_2"), (3, "block_nominal_3"), (5, "block_pessimistic_5")):
        sat[lab], first[lab] = dk.satellite_blocks(deltas, P, 100 + P, ell, eps_each)
    d = pd.DataFrame(sat)
    d["session"] = np.arange(1, len(d) + 1)
    d.to_csv(out / "decoy_satellite_passes.csv", index=False)
    rows = []
    for lab in ("sequential", "block_optimistic_2", "block_nominal_3", "block_pessimistic_5"):
        m, lo, hi = summarize(d[lab].values)
        v = d[lab].values
        rows.append({"design": lab, "sessions": len(v), "mean_passes": m, "lo95": lo, "hi95": hi, "median": float(np.nanmedian(v)),
                     "p95": float(np.nanpercentile(v, 95)), "max": float(np.nanmax(v)), "first_block_ok": first.get(lab, np.nan)})
    pd.DataFrame(rows).to_csv(out / "decoy_satellite_summary.csv", index=False)


def wilson(p, n, z=1.959964):
    p = np.asarray(p, float)
    d = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return np.clip(mid - half, 0, p), np.maximum(mid + half, p)


def style():
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


COL = {"mix": "#1F4E9C", "bin": "#A8835F", "kato": "#4D7A55", "fixed": "#7E4F4F", "serf": "#8E86A6", "azuma": "#6E625C"}


def letter(ax, s):
    ax.text(-0.16, 1.03, s, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def fig_tightness(out):
    g = pd.read_csv(out / "tightness_grid.csv")
    g = g[g.qber == 0.03].pivot(index="n", columns="method", values="key_bits")
    n = g.index.values.astype(float)
    lab = {"mix": "Mixture, time-uniform", "bin": "Binomial, i.i.d. only", "kato": "Kato, fixed n, oracle-tuned", "fixed": "Fixed lambda, tuned at 1e7",
           "serf": "Serfling, random sampling", "azuma": "Azuma"}
    ls = {"mix": "-", "bin": (0, (5, 2)), "kato": "-.", "fixed": ":", "serf": (0, (8, 2, 2, 2)), "azuma": "-"}
    fig, axs = plt.subplots(1, 2, figsize=(6.18, 2.95), layout="constrained")
    for m in lab:
        y = g[m].values / n
        axs[0].plot(n, np.where(y > 0, y, np.nan), color=COL[m], ls=ls[m], lw=2 if m == "mix" else 1.2, label=lab[m])
        if m != "bin":
            r = np.where((g["bin"].values > 0) & (g[m].values > 0), g[m].values / np.where(g["bin"].values > 0, g["bin"].values, 1), np.nan)
            axs[1].plot(n, r, color=COL[m], ls=ls[m], lw=2 if m == "mix" else 1.2)
    axs[1].axhline(1, color=COL["bin"], ls=(0, (5, 2)), lw=1.2)
    for ax, yl in zip(axs, ("Secret key per round (bits)", "Key / binomial key")):
        ax.set_xscale("log")
        ax.set_xlim(1e4, 1e9)
        ax.set_xlabel("Rounds in the block, n")
        ax.set_ylabel(yl)
        ax.grid(True, color="#E3E3E3", lw=0.6)
    axs[0].set_ylim(0, 0.52)
    axs[1].set_ylim(0, 1.04)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.savefig(out / "fig1_tightness.png")
    plt.close(fig)


def fig_coverage(out):
    c = pd.read_csv(out / "coverage_failure.csv")
    c = c[c.looks != "at_quota_stop"].copy()
    c["looks"] = c["looks"].astype(int)
    scen = ["iid", "drift", "adaptive", "quota"]
    mk = {"mix": "o", "fixed": "s", "kato": "D", "bin": "^", "serf": "v"}
    fig, axs = plt.subplots(1, 2, figsize=(6.18, 3.0), layout="constrained", gridspec_kw={"width_ratios": [1.55, 1]})
    for i, m in enumerate(["mix", "fixed", "kato", "bin", "serf"]):
        d = c[(c.method == m) & (c.looks == 466)].set_index("scenario").loc[scen]
        lo, hi = wilson(d.fail_prob.values, d.trials.values)
        axs[0].errorbar(np.arange(4) - 0.3 + 0.15 * i, d.fail_prob, yerr=[d.fail_prob - lo, hi - d.fail_prob], fmt=mk[m], color=COL[m], ms=4.5, label=m)
        d = c[(c.method == m) & (c.scenario == "iid")].sort_values("looks")
        lo, hi = wilson(d.fail_prob.values, d.trials.values)
        axs[1].errorbar(d.looks, d.fail_prob, yerr=[d.fail_prob - lo, hi - d.fail_prob], fmt=mk[m] + "-", color=COL[m], ms=4.5, lw=1)
    axs[0].set_xticks(range(4), ["i.i.d.", "Drift", "Adaptive", "Quota"])
    axs[1].set_xscale("log")
    axs[1].set_xticks([1, 11, 466], ["1", "11", "466"])
    axs[1].minorticks_off()
    axs[1].set_xlabel("Looks at the data (i.i.d. case)")
    for ax in axs:
        ax.axhline(0.01, color="#6B6B6B", ls=(0, (4, 2)), lw=0.9)
        ax.set_ylabel("Failure probability")
        ax.set_ylim(bottom=0)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.savefig(out / "fig2_coverage.png")
    plt.close(fig)


def fig_target(out):
    t = pd.read_csv(out / "target_key_rounds.csv")
    x = t.q.values * 100
    des = {"seq": ("o", COL["mix"], "Sequential, mixture"), "oracle95": ("D", "#1E4620", "Kato block, true QBER, 95% margin"),
           "oracle": ("s", "#2E6B3A", "Kato block, true QBER"), "blk2": ("^", "#4D7F55", "Kato block, QBER 2%"), "blk5": ("v", "#66806A", "Kato block, QBER 5%")}
    fig, axs = plt.subplots(1, 2, figsize=(6.18, 3.05), layout="constrained")
    for d, (mkr, c, lab) in des.items():
        m = t[f"{d}_mean"].values
        axs[0].errorbar(x, m / 1e6, yerr=[(m - t[f"{d}_lo"].values) / 1e6, (t[f"{d}_hi"].values - m) / 1e6], fmt=mkr + "-", color=c, ms=4.5, lw=1, label=lab)
        ex = 100 * (m / t.n_det_mix.values - 1)
        axs[1].plot(x, ex, mkr + "-", color=c, ms=4.5, lw=1)
    axs[0].set_ylabel("Mean rounds (x1e6)")
    axs[1].set_ylabel("Rounds above the ideal (%)")
    axs[1].set_yscale("log")
    for ax in axs:
        ax.set_xlabel("True QBER (%)")
        ax.grid(True, color="#E3E3E3", lw=0.6)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.savefig(out / "fig3_target_key.png")
    plt.close(fig)


def fig_abort(out):
    e = pd.read_csv(out / "early_abort_decisions.csv")
    fa = json.loads((out / "false_abort.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(6.18, 2.95), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]})
    for sel, mkr, c, lab in ((e.p_key > 0.5, "o", COL["mix"], "Target key reached"), (e.p_abort > 0.5, "^", "#B03A2E", "Session aborted")):
        d = e[sel]
        yerr = [np.maximum(d.mean_decision - d.p05, 0), np.maximum(d.p95 - d.mean_decision, 0)]
        axs[0].errorbar(d.q * 100, d.mean_decision, yerr=yerr, fmt=mkr, color=c, ms=5, label=lab)
    axs[0].axhline(1e8, color="#6B6B6B", ls=(0, (4, 2)), lw=0.9)
    axs[0].axvline(fa["qcrit"] * 100, color="#6B6B6B", ls=":", lw=0.8)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("QBER under attack (%)")
    axs[0].set_ylabel("Rounds until the decision")
    axs[0].legend(loc="upper right")
    vals = [fa["anytime_mix"], fa["naive_cp_all_looks"], fa["cp_last_look"]]
    lo, hi = wilson(np.array(vals), fa["trials"])
    axs[1].errorbar(range(3), vals, yerr=[np.array(vals) - lo, hi - np.array(vals)], fmt="o", color=COL["mix"], ms=5)
    axs[1].axhline(0.01, color="#6B6B6B", ls=(0, (4, 2)), lw=0.9)
    axs[1].set_yscale("log")
    axs[1].set_xticks(range(3), ["Time-\nuniform,\nall looks", "Clopper-\nPearson,\nall looks", "Clopper-\nPearson,\nlast look"])
    axs[1].set_ylabel("False-abort probability")
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.savefig(out / "fig4_early_abort.png")
    plt.close(fig)


def fig_decoy(out):
    dkey = pd.read_csv(out / "decoy_key_vs_distance.csv")
    mxd = pd.read_csv(out / "decoy_max_distance.csv")
    lw = {1e9: 1.2, 1e10: 1.6, 1e11: 2.0}
    lab_n = {1e9: "$10^{9}$", 1e10: "$10^{10}$", 1e11: "$10^{11}$"}
    yb = 1e-7
    fig, axs = plt.subplots(1, 2, figsize=(6.18, 3.0), layout="constrained")
    asy = dkey[dkey.method == "asymptotic"].sort_values("L_km")
    ya = asy.key_bits.values
    axs[0].plot(asy.L_km, np.where(ya >= yb, ya, np.nan), color="#555555", ls=":", lw=1.4, label="Asymptotic, perfect estimates")
    for N in (1e9, 1e10, 1e11):
        s = dkey[dkey.N == N]
        for m, ls in (("mix", "-"), ("bin", (0, (5, 2)))):
            d = s[s.method == m].sort_values("L_km")
            y = d.key_bits.values / N
            axs[0].plot(d.L_km, np.where(y >= yb, y, np.nan), color=COL[m], ls=ls, lw=lw[N],
                        label=("Mixture, time-uniform" if m == "mix" else "Binomial, i.i.d. only") if N == 1e11 else None)
        lb = float(mxd[(mxd.N == N) & (mxd.method == "bin")].max_distance_km.iloc[0])
        axs[0].text(lb + 2, 2.2e-7, lab_n[N], color=COL["mix"], ha="left", va="bottom", fontsize=8)
    la = float(mxd[mxd.method == "asymptotic"].max_distance_km.iloc[0])
    axs[0].text(la + 2, 2.2e-7, "$\\infty$", color="#555555", ha="left", va="bottom", fontsize=8)
    axs[0].set_yscale("log")
    axs[0].set_ylim(yb, 0.3)
    axs[0].set_xlim(0, 285)
    axs[0].set_ylabel("Secret key per pulse (bits)")
    piv = dkey[dkey.method != "asymptotic"].pivot_table(index=["N", "L_km"], columns="method", values="key_bits").reset_index()
    for N in (1e9, 1e10, 1e11):
        s = piv[(piv.N == N) & (piv["bin"] > 0) & (piv["mix"] > 0)].sort_values("L_km")
        s = s[s.L_km % 5 == 0]
        loss = 100 * (1 - s["mix"].values / s["bin"].values)
        axs[1].plot(s.L_km, loss, color=COL["mix"], lw=lw[N], marker="o", ms=2.5)
        axs[1].text(float(s.L_km.values[-1]) + 4, float(loss[-1]), lab_n[N], color=COL["mix"], ha="left", va="center", fontsize=8)
    axs[1].set_yscale("log")
    axs[1].set_ylim(0.02, 150)
    axs[1].set_xlim(0, 245)
    axs[1].set_ylabel("Key given up against binomial (%)")
    for ax in axs:
        ax.set_xlabel("Fibre length (km)")
        ax.grid(True, color="#E3E3E3", lw=0.6)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    fig.savefig(out / "fig5_decoy_fibre.png")
    plt.close(fig)


def fig_satellite(out, ell=1.5e6):
    cur = pd.read_csv(out / "satellite_expected_key.csv")
    sat = pd.read_csv(out / "decoy_satellite_passes.csv")
    fig, axs = plt.subplots(1, 2, figsize=(6.18, 3.0), layout="constrained")
    ramp = {0.0: "#0B2A5B", 1.5: "#1F4E9C", 3.0: "#4F7FC4", 4.5: "#7FA6D8"}
    for delta, c in ramp.items():
        d = cur[cur.delta_db == delta].sort_values("passes")
        axs[0].plot(d.passes, d.expected_key_bits / 1e6, color=c, lw=1.6)
        axs[0].text(8.1, d.expected_key_bits.values[-1] / 1e6, f"{delta:g} dB", color=c, ha="left", va="center", fontsize=8)
    axs[0].axhline(ell / 1e6, color="#6B6B6B", ls=(0, (4, 2)), lw=0.9)
    axs[0].text(0.12, ell / 1e6 + 0.15, "Target", color="#6B6B6B", fontsize=8, ha="left", va="bottom")
    axs[0].set_xlim(0, 8)
    axs[0].set_ylim(0, 12.5)
    axs[0].set_xlabel("Passes in one session")
    axs[0].set_ylabel("Expected key (Mbit)")
    des = [("sequential", "Sequential, stop at target", COL["mix"], "-", 2.0), ("block_optimistic_2", "Blocks of 2 passes", "#7E4F4F", (0, (1.5, 1.5)), 1.4),
           ("block_nominal_3", "Blocks of 3 passes", "#4D7A55", (0, (5, 2)), 1.4), ("block_pessimistic_5", "Blocks of 5 passes", "#6E625C", (0, (8, 2, 2, 2)), 1.4)]
    grid = np.linspace(0, 6.5, 1301)
    for key, lab, c, ls, w in des:
        v = np.sort(sat[key].dropna().values)
        axs[1].plot(grid, np.searchsorted(v, grid, side="right") / len(sat), color=c, ls=ls, lw=w, label=lab)
    axs[1].set_xlim(0, 6.5)
    axs[1].set_ylim(-0.02, 1.04)
    axs[1].set_xlabel("Passes used")
    axs[1].set_ylabel("Fraction of sessions done")
    for ax in axs:
        ax.grid(True, color="#E3E3E3", lw=0.6)
    letter(axs[0], "a")
    letter(axs[1], "b")
    fig.legend(*axs[1].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    fig.savefig(out / "fig6_satellite.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reproduced")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[], choices=["tightness", "coverage", "target", "abort", "gaps", "decoy", "satellite"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cov_n, tgt_n, draws, ab_n, fa_n = (300, 50, 1000, 50, 1000) if a.quick else (20000, 1000, 4000, 2000, 20000)
    pub_n, iter_n, tight_n, aware_n, step_km, sat_n = (40, 100, 2000, 1000, 10, 40) if a.quick else (1000, 2000, 100000, 20000, 1, 400)
    style()
    if "tightness" not in a.skip:
        run_tightness(out)
        fig_tightness(out)
    if "coverage" not in a.skip:
        run_coverage(out, cov_n)
        fig_coverage(out)
    if "target" not in a.skip:
        run_target(out, tgt_n, draws)
        fig_target(out)
    if "abort" not in a.skip:
        run_abort(out, ab_n, fa_n)
        fig_abort(out)
    if "gaps" not in a.skip:
        run_gaps(out, pub_n, iter_n, tight_n, aware_n)
    if "decoy" not in a.skip:
        run_decoy(out, step_km)
        fig_decoy(out)
    if "satellite" not in a.skip:
        run_satellite(out, sat_n)
        fig_satellite(out)


if __name__ == "__main__":
    main()
