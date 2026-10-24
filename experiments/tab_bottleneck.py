"""How tight is the embedding bottleneck? (Table 5, appendix)

Probability that the Bayes-optimal guess from a rank-r linear read W x0 recovers the flat transport map
argmax_i x0_i, for x0 ~ N(0, I_n), with two choices of W:
  read r coordinates   W = first r coordinates; the guess is the known argmax if it beats the unknown ones
  random layer         a random orthonormal row space; Bayes accuracy by Monte Carlo over the unseen component
compared with r / n and the bound p_n(r) of Theorem "The bottleneck hides the transport map",
    p_n(r) = inf_{theta, 0 <= c <= tau} [ r/(theta n) + Q(tau - c) + n Q(c / sqrt(theta)) + exp(-n Q(tau)) ].

Usage: python experiments/tab_bottleneck.py [--quick]   -> results/tab_bottleneck.json
"""
import argparse
import json

import numpy as np
from scipy.stats import norm

import _paths

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="fewer Monte Carlo draws")
args = ap.parse_args()
rng = np.random.default_rng(1)


def p_bound(n, r):
    th = np.exp(np.linspace(-8, 0, 81))[:, None, None]
    tau = np.linspace(0.5, 7, 66)[None, :, None]
    c = np.linspace(0, 1, 40)[None, None, :] * tau
    b = r / (th * n) + norm.sf(tau - c) + n * norm.sf(c / np.sqrt(th)) + np.exp(n * norm.logcdf(tau))
    return float(min(1.0, b.min()))


def p_coord(n, r, N):
    x = rng.standard_normal((N, n))
    kn = x[:, :r].max(1)
    pk = norm.cdf(kn) ** (n - r)  # P(the known argmax is the global one | the read coordinates)
    return float(np.mean(np.maximum(pk, (1 - pk) / (n - r))))


def p_random(n, r, N):
    Q = np.linalg.qr(rng.standard_normal((n, r)))[0].T
    P = Q.T @ Q
    C = np.linalg.cholesky(np.eye(n) - P + 1e-9 * np.eye(n))
    acc = 0.0
    for _ in range(N // 100):
        x = rng.standard_normal(n)
        m = P @ x
        J = (m + rng.standard_normal((400, n)) @ C.T).argmax(1)
        acc += np.bincount(J, minlength=n).max() / 400
    return float(acc / (N // 100))


rows = []
for n, r in ((256, 16), (1024, 32), (4096, 64), (50257, 768)):
    sim = n <= 4096
    row = dict(n=n, r=r, read_coordinates=p_coord(n, r, 2000 if args.quick else 20000) if sim else None,
               random_layer=p_random(n, r, 400 if args.quick else 4000) if sim else None,
               r_over_n=r / n, p_bound=p_bound(n, r))
    rows.append(row)
    fmt = lambda v: "--" if v is None else f"{v:.3f}"
    print(f"n={n:6d} r={r:4d}  read r coords {fmt(row['read_coordinates'])}  random layer {fmt(row['random_layer'])}"
          f"  r/n {r / n:.3f}  p_n(r) {row['p_bound']:.3f}")
json.dump(rows, open(_paths.RESULTS / "tab_bottleneck.json", "w"), indent=1)
