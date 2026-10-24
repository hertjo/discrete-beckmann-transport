"""Schedule rule and window packing for power schedules alpha_k(t) = (1 - t)^{a_k}.

With uniform training time t, the variable l = log(-log(1 - t)) has the Gumbel density exp(l - e^l) and CDF
G(l) = 1 - exp(-e^l). Block k with n vertices commits while its signal rho = ((1 - t)^{-a} - 1) / sigma crosses
the window [s_n - z, s_n + z]; in the l variable this window is an interval of fixed length
lambda(sigma, s_n) = log(log(1 + sigma (s_n + z)) / log(1 + sigma (s_n - z))) whose position is set by a.

`best_flat_exponent` places one window to maximise its mass (the schedule rule a*), and `packed_exponents`
places K windows, coarse first, to maximise the smallest mass (the z-ordered packing).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

Z = 1.2816  # 10-90 % window of the commitment transition


def G(l):
    return 1 - np.exp(-np.exp(l))


def Ginv(t):
    return np.log(-np.log(1 - t))


def s_of(n):
    return np.sqrt(2 * np.log(n - 1))


def lam(sigma, s, z=Z):
    """Length of the commitment window in l = log(-log(1 - t))."""
    return np.log(np.log1p(sigma * (s + z)) / np.log1p(sigma * (s - z)))


def _mass(c, L):
    return G(c + L) - G(c)


def start_interval(m, L):
    """{c : G(c + L) - G(c) > m}, an interval by log-concavity; returns (lo, hi) or None."""
    cs = np.linspace(-12, 6, 20001)
    ok = _mass(cs, L) > m
    if not ok.any():
        return None
    i = np.nonzero(ok)[0]
    lo = brentq(lambda c: _mass(c, L) - m, cs[i[0] - 1], cs[i[0]]) if i[0] > 0 else cs[0]
    hi = brentq(lambda c: _mass(c, L) - m, cs[i[-1]], cs[i[-1] + 1]) if i[-1] < len(cs) - 1 else cs[-1]
    return lo, hi


def maxmin_fixed(widths):
    """Largest m such that windows of the given lengths fit left to right, each with mass >= m (greedy chain).
    Returns (m, [(start, width), ...])."""

    def chain(m):
        e, wins = -np.inf, []
        for w in widths:
            iv = start_interval(m, w)
            if iv is None:
                return None
            c = max(e, iv[0])
            if c > iv[1]:
                return None
            wins.append((c, w))
            e = c + w
        return wins

    lo, hi = 0.0, 1.0 / len(widths)
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if chain(mid) else (lo, mid)
    return lo, chain(lo)


def exponent_from_start(c, sigma, s, z=Z):
    return float(np.log1p(sigma * (s - z)) / np.exp(c))


def best_flat_exponent(V: int, sigma: float = 1.0):
    """Schedule rule a* for a flat code with V vertices. Returns (a*, window share)."""
    s = s_of(V)
    m, wins = maxmin_fixed([lam(sigma, s)])
    return exponent_from_start(wins[0][0], sigma, s), float(m)


def packed_exponents(v: int, K: int, sigma: float):
    """z-ordered packing of K blocks of size v at prior scale sigma (coarse first). Returns (exponents, share)."""
    s = s_of(v)
    m, wins = maxmin_fixed([lam(sigma, s)] * K)
    return [exponent_from_start(c, sigma, s) for c, _ in wins], float(m)


def window_share(a, sigma, s, z=Z):
    """Mass of the commitment window of a block with threshold scale s under exponent a."""
    return float(G(np.log(np.log1p(sigma * (s + z)) / a)) - G(np.log(np.log1p(sigma * (s - z)) / a)))
