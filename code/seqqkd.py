import numpy as np
from scipy.special import logsumexp, betainc
from scipy import stats
from numpy.polynomial.legendre import leggauss

EPS_PA = 2.5e-11
EPS_EV = 2.5e-11
EPS_AT = 2.5e-11
EPS_PE = EPS_AT ** 2
FEC = 1.16
PA_OVH = 2 * np.log2(1 / (2 * EPS_PA)) + np.log2(2 / EPS_EV)

_GLX = {k: leggauss(k) for k in (48, 160)}


def _seg(a, b, k):
    x, w = _GLX[k]
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return mid[:, None] + half[:, None] * x[None, :], half[:, None] * w[None, :]


def _grid(lc, sig, A, B):
    lo = np.clip(lc - 40.0 * sig, A, B)
    hi = np.clip(lc + 40.0 * sig, A, B)
    n1, w1 = _seg(np.full_like(lo, A), lo, 48)
    n2, w2 = _seg(lo, hi, 160)
    n3, w3 = _seg(hi, np.full_like(hi, B), 48)
    lam = np.concatenate([n1, n2, n3], 1)
    w = np.concatenate([w1, w2, w3], 1)
    with np.errstate(divide="ignore"):
        lw = np.where(w > 0, np.log(np.maximum(w, 1e-300)), -np.inf)
    return lam, lw


def logK_minus(s, u, n, A=0.0, B=10.0):
    s, u, n = np.broadcast_arrays(np.asarray(s, float), np.asarray(u, float), np.asarray(n, float))
    s, u, n = s.ravel(), u.ravel(), n.ravel()
    x, y = s / n, u / n
    with np.errstate(divide="ignore", invalid="ignore"):
        lh = np.log(y * (1 - x)) - np.log(x * (1 - y))
    lh = np.where(s <= 0, B, lh)
    lc = np.clip(np.nan_to_num(lh, nan=B, posinf=B, neginf=A), A, B)
    sig = 1.0 / np.sqrt(np.maximum(s * (1 - x), 1e-9))
    lam, lw = _grid(lc, sig, A, B)
    g = -lam * s[:, None] - n[:, None] * np.log1p(np.expm1(-lam) * y[:, None])
    return logsumexp(g + lw, axis=1) - np.log(B - A)


def logK_plus(r, u, n, A=0.0, B=10.0):
    r, u, n = np.broadcast_arrays(np.asarray(r, float), np.asarray(u, float), np.asarray(n, float))
    r, u, n = r.ravel(), u.ravel(), n.ravel()
    x, y = r / n, u / n
    with np.errstate(divide="ignore", invalid="ignore"):
        lh = np.log(x * (1 - y)) - np.log(y * (1 - x))
    lh = np.where(u <= 0, B, lh)
    lc = np.clip(np.nan_to_num(lh, nan=A, posinf=B, neginf=A), A, B)
    sig = 1.0 / np.sqrt(np.maximum(r * (1 - x), 1e-9))
    lam, lw = _grid(lc, sig, A, B)
    g = lam * r[:, None] - n[:, None] * np.log1p(np.expm1(lam) * y[:, None])
    return logsumexp(g + lw, axis=1) - np.log(B - A)


def _bisect_up(f, lo, hi, target, it=48):
    lo = lo.copy()
    hi = hi.copy()
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        ok = f(mid) >= target
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return hi


def _bisect_down(f, lo, hi, target, it=48):
    lo = lo.copy()
    hi = hi.copy()
    for _ in range(it):
        mid = 0.5 * (lo + hi)
        ok = f(mid) >= target
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    return lo


def U_mu_mix(s, n, eps, A=0.0, B=10.0):
    s = np.asarray(s, float).ravel()
    nn = np.broadcast_to(np.asarray(n, float), s.shape).astype(float).copy()
    L = np.log(1.0 / eps)
    hi = nn * (1 - 1e-12)
    top = logK_minus(s, hi, nn, A, B)
    out = _bisect_up(lambda u: logK_minus(s, u, nn, A, B), s.copy(), hi, L)
    return np.where(top < L, nn, out)


def U_Lam_mix(u, n, eps, A=0.0, B=10.0):
    u = np.asarray(u, float).ravel()
    nn = np.broadcast_to(np.asarray(n, float), u.shape).astype(float).copy()
    L = np.log(1.0 / eps)
    top = logK_plus(nn * (1 - 1e-12), u, nn, A, B)
    out = _bisect_up(lambda r: logK_plus(r, u, nn, A, B), u.copy(), nn.copy(), L)
    return np.where(top < L, nn, out)


def L_mu_mix(s, n, eps, A=0.0, B=10.0):
    s = np.asarray(s, float).ravel()
    nn = np.broadcast_to(np.asarray(n, float), s.shape).astype(float).copy()
    L = np.log(1.0 / eps)
    zero = np.zeros_like(s)
    base = logK_plus(s, zero, nn, A, B)
    out = _bisect_down(lambda u: logK_plus(s, u, nn, A, B), zero, s.copy(), L)
    return np.where(base < L, 0.0, out)


def kl(x, y):
    x = np.clip(x, 0, 1)
    y = np.clip(y, 1e-300, 1 - 1e-16)
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(x > 0, x * np.log(np.maximum(x, 1e-300) / y), 0.0)
        t2 = np.where(x < 1, (1 - x) * np.log(np.maximum(1 - x, 1e-300) / (1 - y)), 0.0)
    return t1 + t2


def kl_upper(x, c):
    x, c = np.broadcast_arrays(np.asarray(x, float), np.asarray(c, float))
    lo = x.copy()
    hi = np.ones_like(x)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ok = kl(x, mid) >= c
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return hi


def kl_upper_x(y, c):
    y, c = np.broadcast_arrays(np.asarray(y, float), np.asarray(c, float))
    lo = y.copy()
    hi = np.ones_like(y)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        ok = kl(mid, y) >= c
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return hi


def eps_tilde(eps, n, A=0.0, B=10.0):
    return eps / np.sqrt(1.0 + n * (B - A) ** 2 / (2 * np.pi))


def U_mu_mixA(s, n, eps, A=0.0, B=10.0):
    s = np.asarray(s, float)
    n = np.asarray(n, float)
    c = np.log(1.0 / eps_tilde(eps, n, A, B)) / n
    return n * kl_upper(s / n, c)


def U_Lam_mixA(u, n, eps, A=0.0, B=10.0):
    u = np.asarray(u, float)
    n = np.asarray(n, float)
    c = np.log(1.0 / eps_tilde(eps, n, A, B)) / n
    return n * kl_upper_x(u / n, c)


def lam_star(a, b):
    return np.log(b * (1 - a)) - np.log(a * (1 - b))


def lam_mu_tuned(xg, ng, eps):
    return lam_star(xg, kl_upper(xg, np.log(1 / eps) / ng))


def lam_Lam_tuned(yg, ng, eps):
    xp = kl_upper_x(yg, np.log(1 / eps) / ng)
    return lam_star(1 - xp, 1 - yg)


def U_mu_fixed(s, n, lam, eps):
    s = np.asarray(s, float)
    n = np.asarray(n, float)
    v = -n * np.expm1((-lam * s - np.log(1 / eps)) / n) / (-np.expm1(-lam))
    return np.clip(v, 0, n)


def U_Lam_fixed(u, n, lam, eps):
    u = np.asarray(u, float)
    n = np.asarray(n, float)
    v = (np.log(1 / eps) + n * np.log1p(np.expm1(lam) * u / n)) / lam
    return np.clip(v, 0, n)


def _b_rho(a, lne, N, rho):
    return np.sqrt(a ** 2 - (lne / 2.0) * (1 - rho * 4 * a / (3 * np.sqrt(N))) ** 2)


def U_mu_kato(s, N, gL, eps):
    s = np.asarray(s, float)
    N = float(N)
    lne = np.log(eps)
    sq = np.sqrt(N)
    Q = 9 * gL * (N - gL) - 2 * N * lne
    num = 3 * (72 * sq * gL * (N - gL) * lne - 16 * N ** 1.5 * lne ** 2
               + 9 * np.sqrt(2) * (N - 2 * gL) * np.sqrt(-N ** 2 * lne * Q))
    a = max(num / (4 * (9 * N - 8 * lne) * Q), -sq / 2)
    b = _b_rho(a, lne, N, -1)
    return np.clip(s + (b + a * (2 * s / N - 1)) * sq, 0, N)


def U_Lam_kato(u, N, gm, eps):
    u = np.asarray(u, float)
    N = float(N)
    lne = np.log(eps)
    sq = np.sqrt(N)
    num = 3 * sq * (9 * (3 * N ** 2 - 8 * N * gm + 8 * gm ** 2) * lne + 4 * N * lne ** 2
                    + 9 * (N - 2 * gm) * np.sqrt(N * lne * (N * lne - 18 * gm * (N - gm))))
    den = 4 * (36 * (N ** 2 - 2 * N * gm + 2 * gm ** 2) * lne + 81 * N * gm * (N - gm) + 4 * N * lne ** 2)
    a = num / den
    b = _b_rho(a, lne, N, +1)
    if sq - 2 * a <= 0:
        return np.full_like(u, N)
    return np.clip(N / (sq - 2 * a) * (u / sq - a + b), 0, N)


def U_mu_bin(s, n, eps):
    s = np.asarray(s, float)
    n = np.asarray(n, float)
    return n * stats.beta.isf(eps, s + 1, n - s)


def L_mu_bin(s, n, eps):
    s = np.asarray(s, float)
    n = np.asarray(n, float)
    with np.errstate(invalid="ignore"):
        v = n * stats.beta.ppf(eps, np.maximum(s, 1e-12), n - s + 1)
    return np.where(s <= 0, 0.0, v)


def U_Lam_bin(u, n, eps):
    u = np.asarray(u, float)
    n = np.broadcast_to(np.asarray(n, float), u.shape).astype(float)
    p = u / n
    lo = u.copy()
    hi = n.copy()
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        tail = betainc(np.maximum(mid, 1e-12), np.maximum(n - mid + 1, 1e-12), p)
        ok = tail <= eps
        hi = np.where(ok, mid, hi)
        lo = np.where(ok, lo, mid)
    return hi


def U_azuma(v, n, eps):
    return np.asarray(v, float) + np.sqrt(np.asarray(n, float) * np.log(1 / eps) / 2)


def h2(x):
    x = np.clip(np.asarray(x, float), 1e-300, 0.5)
    v = -x * np.log2(x) - (1 - x) * np.log2(1 - x)
    return np.where(x >= 0.5, 1.0, v)


def key_length(nK, B, q_leak, f=FEC):
    nK = np.asarray(nK, float)
    B = np.asarray(B, float)
    e = np.where(nK > 0, B / np.maximum(nK, 1.0), 0.5)
    lk = nK * (1 - h2(e)) - f * nK * h2(q_leak) - PA_OVH
    return np.maximum(lk, 0.0)


def design_fixed(qd, nd, sX, sZ, eps):
    e1 = e2 = eps / 2
    return {"lam1": float(lam_mu_tuned(sX * qd, nd, e1)), "lam2": float(lam_Lam_tuned(sZ * qd, nd, e2))}


def mix_chain(sT, n, ratio, e1, e2):
    mu = U_mu_mix(sT, n, e1)
    return U_Lam_mix(np.minimum(ratio * mu, n * (1 - 1e-9)), n, e2)


def mixA_chain(sT, n, ratio, e1, e2):
    mu = U_mu_mixA(sT, n, e1)
    return U_Lam_mixA(np.minimum(ratio * mu, n * (1 - 1e-9)), n, e2)


def fixed_chain(sT, n, ratio, e1, e2, des):
    mu = U_mu_fixed(sT, n, des["lam1"], e1)
    return U_Lam_fixed(np.minimum(ratio * mu, n), n, des["lam2"], e2)


def kato_chain(sT, n, ratio, e1, e2, qg, sX, sZ):
    mu = U_mu_kato(sT, n, n * sX * qg, e1)
    return U_Lam_kato(np.minimum(ratio * mu, n), n, n * sZ * qg, e2)


def bin_chain(sT, n, ratio, e1, e2):
    sT = np.asarray(sT, float)
    nn = np.full_like(sT, float(n))
    mu = U_mu_bin(sT, nn, e1)
    return U_Lam_bin(np.minimum(ratio * mu, nn), nn, e2)


def azuma_chain(sT, n, ratio, e1, e2):
    return U_azuma(ratio * U_azuma(sT, n, e1), n, e2)


def serf_bound(sT, nX, nK, eps):
    nX = np.maximum(np.asarray(nX, float), 1.0)
    nK = np.asarray(nK, float)
    gam = np.sqrt((nX + nK) * (nX + 1) * np.log(1 / eps) / (2 * np.maximum(nK, 1.0) * nX ** 2))
    return nK * np.minimum(np.asarray(sT, float) / nX + gam, 0.5)


def per_unique(fun, x):
    us, inv = np.unique(x, return_inverse=True)
    return np.asarray(fun(us.astype(float))).ravel()[inv]


def geometric_looks(n0, nmax, r):
    k = int(np.ceil(np.log(nmax / n0) / np.log(r))) + 1
    looks = np.unique(np.round(n0 * r ** np.arange(k)).astype(np.int64))
    looks = looks[looks <= nmax]
    if looks[-1] < nmax:
        looks = np.append(looks, np.int64(nmax))
    return looks
