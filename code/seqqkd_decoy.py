import numpy as np
from scipy.special import betainc

from seqqkd import (FEC, PA_OVH, L_mu_bin, L_mu_mix, U_Lam_bin, U_Lam_mix, U_mu_bin, U_mu_mix, _bisect_down, h2, logK_minus)

MUS = (0.5, 0.1, 0.0)
PS = (0.7, 0.2, 0.1)
PX_DECOY = 0.1
SAT = {"R": 1e8, "T": 300.0, "Lmin": 30.0, "Lmax": 45.0, "pdc": 1e-6, "emis": 0.01}


def L_Lam_mix(u, n, eps, A=0.0, B=10.0):
    u = np.asarray(u, float).ravel()
    nn = np.broadcast_to(np.asarray(n, float), u.shape).astype(float).copy()
    L = np.log(1.0 / eps)
    zero = np.zeros_like(u)
    base = logK_minus(zero, u, nn, A, B)
    out = _bisect_down(lambda s: logK_minus(s, u, nn, A, B), zero, u.copy(), L)
    return np.where(base < L, -np.inf, out)


def L_Lam_bin(u, n, eps):
    u = np.asarray(u, float).ravel()
    n = np.broadcast_to(np.asarray(n, float), u.shape).astype(float)
    p = np.clip(u / n, 1e-300, 1 - 1e-16)

    def cdf(s):
        return betainc(np.maximum(n - s, 1e-12), s + 1.0, 1.0 - p)

    lo = np.zeros_like(u)
    hi = u.copy()
    ok0 = cdf(lo) <= eps
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        ok = cdf(mid) <= eps
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return np.where(ok0, lo, -np.inf)


METHODS = {
    "mix": (U_mu_mix, L_mu_mix, U_Lam_mix, L_Lam_mix),
    "bin": (lambda s, n, e: U_mu_bin(s, np.broadcast_to(np.asarray(n, float), np.shape(s)), e),
            lambda s, n, e: L_mu_bin(s, np.broadcast_to(np.asarray(n, float), np.shape(s)), e),
            U_Lam_bin, L_Lam_bin),
}


def channel(L_km, mus, ps, pX, alpha=0.2, eta_bob=0.6, pdc=1e-7, emis=0.01):
    mus = np.asarray(mus, float)
    ps = np.asarray(ps, float)
    eta = 10 ** (-alpha * L_km / 10) * eta_bob
    Y0 = 2 * pdc
    Q = Y0 + 1 - np.exp(-eta * mus)
    EQ = 0.5 * Y0 + emis * (1 - np.exp(-eta * mus))
    sX = pX ** 2
    sZ = (1 - pX) ** 2
    return {"pZ_det": ps * sZ * Q, "pX_det": ps * sX * Q, "pX_err": ps * sX * EQ, "EZ": float((ps * EQ).sum() / (ps * Q).sum()),
            "eta": eta, "Y0": Y0, "emis": emis}


def decoy_key(nZ, mX, N, mus, ps, pX, eps_each, lam_ec, method="mix", detail=False):
    up_mu, lo_mu, up_lam, lo_lam = METHODS[method]
    mus = np.asarray(mus, float)
    ps = np.asarray(ps, float)
    nZ = np.asarray(nZ, float)
    mX = np.asarray(mX, float)
    w = np.exp(mus) / ps
    nZp = np.array([w[k] * up_mu(np.array([nZ[k]]), N, eps_each)[0] for k in range(3)])
    nZm = np.array([w[k] * lo_mu(np.array([nZ[k]]), N, eps_each)[0] for k in (1, 2)])
    mXp = w[1] * up_mu(np.array([mX[1]]), N, eps_each)[0]
    mXm = w[2] * lo_mu(np.array([mX[2]]), N, eps_each)[0]
    m1, m2, m3 = mus
    tau0 = float((ps * np.exp(-mus)).sum())
    tau1 = float((ps * np.exp(-mus) * mus).sum())
    s0 = max(tau0 * (m2 * nZm[1] - m3 * nZp[1]) / (m2 - m3), 0.0)
    s1 = tau1 * m1 * (nZm[0] - nZp[2] - (m2 ** 2 - m3 ** 2) / m1 ** 2 * (nZp[0] - s0 / tau0)) / (m1 * (m2 - m3) - m2 ** 2 + m3 ** 2)
    v1 = max(tau1 * (mXp - mXm) / (m2 - m3), 0.0)
    r = (1 - pX) ** 2 / pX ** 2
    if s1 <= 0:
        out = {"key": 0.0, "s0": s0, "s1": s1, "v1": v1, "E1_up": np.nan, "N1_low": -np.inf, "e1": np.nan}
        return out if detail else 0.0
    E1u = float(up_lam(np.array([min(r * v1, N * (1 - 1e-9))]), N, eps_each)[0])
    N1l = float(lo_lam(np.array([s1]), N, eps_each)[0])
    if not np.isfinite(N1l) or N1l <= 0:
        out = {"key": 0.0, "s0": s0, "s1": s1, "v1": v1, "E1_up": E1u, "N1_low": N1l, "e1": np.nan}
        return out if detail else 0.0
    e1 = E1u / N1l
    key = max(0.0, N1l * (1 - float(h2(min(e1, 0.5)))) - lam_ec - PA_OVH)
    if detail:
        return {"key": key, "s0": s0, "s1": s1, "v1": v1, "E1_up": E1u, "N1_low": N1l, "e1": e1}
    return key


def expected_key(N, L_km, mus, ps, pX, eps_pe, method="mix", detail=False, **chan):
    c = channel(L_km, mus, ps, pX, **chan)
    nZ = N * c["pZ_det"]
    mX = N * c["pX_err"]
    lam_ec = FEC * nZ.sum() * float(h2(c["EZ"]))
    return decoy_key(nZ, mX, N, mus, ps, pX, eps_pe / 9, lam_ec, method, detail)


def asymptotic_key(L_km, mus=MUS, ps=PS, pX=PX_DECOY, emis=0.01, f=FEC, **chan):
    mus = np.asarray(mus, float)
    ps = np.asarray(ps, float)
    c = channel(L_km, mus, ps, pX, emis=emis, **chan)
    eta, Y0 = c["eta"], c["Y0"]
    Y1 = Y0 + eta
    e1 = (0.5 * Y0 + emis * eta) / Y1
    tau1 = float((ps * np.exp(-mus) * mus).sum())
    Qbar = float((ps * (Y0 + 1 - np.exp(-eta * mus))).sum())
    return max(0.0, (1 - pX) ** 2 * (tau1 * Y1 * (1 - float(h2(e1))) - f * Qbar * float(h2(c["EZ"]))))


def decoy_key_vec(nZ, nX, mX, N, eps_each, mus=MUS, ps=PS, pX=PX_DECOY, f=FEC):
    mus = np.asarray(mus, float)
    ps = np.asarray(ps, float)
    nZ = np.asarray(nZ, float)
    nX = np.asarray(nX, float)
    mX = np.asarray(mX, float)
    N = np.broadcast_to(np.asarray(N, float), nZ.shape[1:]).astype(float)
    w = np.exp(mus) / ps
    up = lambda c: U_mu_mix(c, N, eps_each)
    lo = lambda c: L_mu_mix(c, N, eps_each)
    nZp = [w[k] * up(nZ[k]) for k in range(3)]
    nZm2 = w[1] * lo(nZ[1])
    nZm3 = w[2] * lo(nZ[2])
    mXp2 = w[1] * up(mX[1])
    mXm3 = w[2] * lo(mX[2])
    m1, m2, m3 = mus
    tau0 = float((ps * np.exp(-mus)).sum())
    tau1 = float((ps * np.exp(-mus) * mus).sum())
    s0 = np.maximum(tau0 * (m2 * nZm3 - m3 * nZp[1]) / (m2 - m3), 0.0)
    s1 = tau1 * m1 * (nZm2 - nZp[2] - (m2 ** 2 - m3 ** 2) / m1 ** 2 * (nZp[0] - s0 / tau0)) / (m1 * (m2 - m3) - m2 ** 2 + m3 ** 2)
    v1 = np.maximum(tau1 * (mXp2 - mXm3) / (m2 - m3), 0.0)
    r = (1 - pX) ** 2 / pX ** 2
    E1u = U_Lam_mix(np.minimum(r * v1, N * (1 - 1e-9)), N, eps_each)
    N1l = L_Lam_mix(np.maximum(s1, 0.0), N, eps_each)
    ok = (s1 > 0) & np.isfinite(N1l) & (N1l > 0)
    e1 = np.where(ok, E1u / np.where(ok, N1l, 1.0), 0.5)
    qhat = mX.sum(0) / np.maximum(nX.sum(0), 1.0)
    lam = f * nZ.sum(0) * h2(np.minimum(qhat, 0.5))
    with np.errstate(invalid="ignore"):
        val = N1l * (1 - h2(np.minimum(e1, 0.5))) - lam - PA_OVH
    return np.where(ok, np.maximum(val, 0.0), 0.0)


def interval_probs(delta, t0, t1, steps=15, mus=MUS, ps=PS, pX=PX_DECOY, sat=SAT):
    mus = np.asarray(mus, float)
    ps = np.asarray(ps, float)
    delta = np.atleast_1d(np.asarray(delta, float))
    ts = np.linspace(t0, t1, steps + 1)
    tm = 0.5 * (ts[1:] + ts[:-1])
    u = 2 * tm / sat["T"] - 1
    eta = 10 ** (-(sat["Lmin"] + (sat["Lmax"] - sat["Lmin"]) * u[None, :] ** 2 + delta[:, None]) / 10)
    Y0 = 2 * sat["pdc"]
    Q = (Y0 + 1 - np.exp(-eta[:, None, :] * mus[None, :, None])).mean(2)
    EQ = (0.5 * Y0 + sat["emis"] * (1 - np.exp(-eta[:, None, :] * mus[None, :, None]))).mean(2)
    return ps * (1 - pX) ** 2 * Q, ps * pX ** 2 * Q, EQ / Q


def draw_interval(rng, delta, t0, t1, sat=SAT):
    pz, px, eq = interval_probs(delta, t0, t1, sat=sat)
    n_int = sat["R"] * (t1 - t0)
    nz = rng.binomial(int(n_int), pz.T)
    nx = rng.binomial(int(n_int), px.T)
    mx = rng.binomial(nx, eq.T)
    return nz, nx, mx


def satellite_sequential(trials, seed, ell, eps_each, max_passes=40, dlo=0.0, dhi=3.0, look_s=15.0, sat=SAT):
    rng = np.random.default_rng(seed)
    deltas = rng.uniform(dlo, dhi, size=(trials, max_passes))
    nZ = np.zeros((3, trials))
    nX = np.zeros((3, trials))
    mX = np.zeros((3, trials))
    used = np.full(trials, np.nan)
    active = np.ones(trials, bool)
    looks_per_pass = int(sat["T"] / look_s)
    for p in range(max_passes):
        for j in range(looks_per_pass):
            idx = np.where(active)[0]
            if idx.size == 0:
                return used, deltas
            nz, nx, mx = draw_interval(rng, deltas[idx, p], j * look_s, (j + 1) * look_s, sat=sat)
            nZ[:, idx] += nz
            nX[:, idx] += nx
            mX[:, idx] += mx
            ncum = (p * sat["T"] + (j + 1) * look_s) * sat["R"]
            key = decoy_key_vec(nZ[:, idx], nX[:, idx], mX[:, idx], ncum, eps_each)
            hit = key >= ell
            used[idx[hit]] = p + (j + 1) / looks_per_pass
            active[idx[hit]] = False
    return used, deltas


def satellite_blocks(deltas, passes_per_block, seed, ell, eps_each, max_passes=40, sat=SAT):
    rng = np.random.default_rng(seed)
    trials = deltas.shape[0]
    acc = np.zeros(trials)
    used = np.full(trials, np.nan)
    done = np.zeros(trials, bool)
    first_ok = None
    for b in range(max_passes // passes_per_block):
        idx = np.where(~done)[0]
        if idx.size == 0:
            break
        nZ = np.zeros((3, idx.size))
        nX = np.zeros((3, idx.size))
        mX = np.zeros((3, idx.size))
        for p in range(b * passes_per_block, (b + 1) * passes_per_block):
            nz, nx, mx = draw_interval(rng, deltas[idx, p], 0.0, sat["T"], sat=sat)
            nZ += nz
            nX += nx
            mX += mx
        key = decoy_key_vec(nZ, nX, mX, passes_per_block * sat["T"] * sat["R"], eps_each)
        if b == 0:
            first_ok = float((key >= ell).mean())
        acc[idx] += key
        fin = acc[idx] >= ell
        used[idx[fin]] = (b + 1) * passes_per_block
        done[idx[fin]] = True
    return used, first_ok


def satellite_expected_curve(delta, eps_each, max_passes=8, looks_per_pass=20, steps=15, sat=SAT, mus=MUS, ps=PS, pX=PX_DECOY):
    mus = np.asarray(mus, float)
    ps = np.asarray(ps, float)
    parts = []
    for j in range(looks_per_pass):
        t0, t1 = j * sat["T"] / looks_per_pass, (j + 1) * sat["T"] / looks_per_pass
        ts = np.linspace(t0, t1, steps + 1)
        tm = 0.5 * (ts[1:] + ts[:-1])
        u = 2 * tm / sat["T"] - 1
        eta = 10 ** (-(sat["Lmin"] + (sat["Lmax"] - sat["Lmin"]) * u ** 2 + delta) / 10)
        Q = (2 * sat["pdc"] + 1 - np.exp(-eta[None, :] * mus[:, None])).mean(1)
        EQ = (sat["pdc"] + sat["emis"] * (1 - np.exp(-eta[None, :] * mus[:, None]))).mean(1)
        n_int = sat["R"] * (t1 - t0)
        parts.append((n_int * ps * (1 - pX) ** 2 * Q, n_int * ps * pX ** 2 * Q, n_int * ps * pX ** 2 * EQ))
    nZ = np.zeros(3)
    nX = np.zeros(3)
    mX = np.zeros(3)
    xs, ks = [0.0], [0.0]
    for p in range(max_passes):
        for j in range(looks_per_pass):
            nZ = nZ + parts[j][0]
            nX = nX + parts[j][1]
            mX = mX + parts[j][2]
            P = p + (j + 1) / looks_per_pass
            xs.append(P)
            ks.append(float(decoy_key_vec(nZ[:, None], nX[:, None], mX[:, None], np.array([P * sat["R"] * sat["T"]]), eps_each)[0]))
    return np.array(xs), np.array(ks)
