"""Exact posteriors of one simplex block and the commitment threshold.

For uniform data on the n vertices of Delta^{n-1} and I_t = alpha x0 + (1 - alpha) e_k, x0 ~ N(0, sigma^2 I),

    log p(x1 = e_j | I_t = x) = const + (1 - alpha) x_j / (alpha^2 sigma^2),

a softmax of the scaled coordinates. In terms of rho = (1 - alpha) / (alpha sigma) the posterior mass of the
truth is pi_star = 1 / (1 + sum_{j != k} exp(rho (g_j - g_k) - rho^2)) with g ~ N(0, I_n), which commits at
rho = s_n = sqrt(2 log(n - 1)). For alpha = (1 - t)^a this is the time

    t* = 1 - (1 + sigma s_n / c)^(-1/a),

with c the vertex scale of the code (c = 1 for unit vertices).
"""

from __future__ import annotations

import numpy as np


def s_n(n: int) -> float:
    """Threshold scale sqrt(2 log(n - 1))."""
    return float(np.sqrt(2 * np.log(n - 1)))


def tstar(n: int, a: float, sigma: float = 1.0, c: float = 1.0) -> float:
    """Commitment time of a block with n vertices under alpha(t) = (1 - t)^a."""
    return float(1 - (1 + sigma * s_n(n) / c) ** (-1 / a))


def softmax_posterior(x: np.ndarray, alpha: float, sigma: float) -> np.ndarray:
    """Posterior over the vertices given I_t = x (last axis), uniform data."""
    logits = (1 - alpha) * x / (alpha ** 2 * sigma ** 2)
    logits = logits - logits.max(-1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(-1, keepdims=True)


def pi_star(n: int, rho: float, trials: int, rng: np.random.Generator) -> np.ndarray:
    """Monte Carlo draws of the posterior mass of the truth at signal level rho, stabilised log-sum-exp."""
    out = np.empty(trials)
    for i in range(trials):
        g = rng.standard_normal(n)
        z = rho * (g[1:] - g[0]) - rho ** 2
        m = z.max()
        out[i] = 1.0 / (1.0 + np.exp(m) * np.exp(z - m).sum()) if m < 700 else 0.0
    return out


def entropy_curve(V: int, a: float, ts: np.ndarray, rng: np.random.Generator, sigma: float = 1.0,
                  n: int = 400, chunk: int = 64, keep: int = 6):
    """Mean and a few per-sample values of H(x1 | I_t) / log V for one simplex with V vertices."""
    mean, samples = [], []
    for t in ts:
        al = (1 - t) ** a
        hs = []
        for s in range(0, n, chunk):
            m = min(chunk, n - s)
            x0 = rng.normal(0, sigma, size=(m, V)).astype(np.float32)
            j = rng.integers(0, V, size=m)
            x = al * x0
            x[np.arange(m), j] += 1 - al
            p = softmax_posterior(x, al, sigma)
            hs.append(-(p * np.log(np.maximum(p, 1e-30))).sum(1) / np.log(V))
        hs = np.concatenate(hs)
        mean.append(float(hs.mean()))
        samples.append(rng.choice(hs, keep, replace=False).tolist())
    return mean, samples
