"""Noise memory of the exact flow (appendix, proofs for Section 4).

Integrates the exact field on Delta^2 x Delta^2 (a = (5, 1), sigma = 0.55, product-uniform data) in the original
flow time s with RK4 and tests the identity
    h^c(s) / h^c(0) = (h^f(s) / h^f(0))^{a_c / a_f},   h^k = 1^T x^k - 1,
and the invariance of the blockwise argmax along the trajectory.

Usage: python experiments/noise_memory_check.py [--n 24]   -> results/noise_memory.json
"""
import argparse
import json

import numpy as np

import _paths
from beckmann.fields import product_uniform_field as field

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=24, help="trajectories")
args = ap.parse_args()

V, A, S = (3, 3), (5.0, 1.0), (0.55, 0.55)
rng = np.random.default_rng(1)
res = []
for n in range(args.n):
    x = np.concatenate([rng.normal(0, s, v) for v, s in zip(V, S)])
    h0 = np.array([x[:3].sum() - 1, x[3:].sum() - 1])
    am0 = (x[:3].argmax(), x[3:].argmax())
    s_time, maxdev, flips = 0.0, 0.0, 0
    for it in range(20000):
        b, M, pb, _ = field(x, V, A, S)
        ds = min(2e-3 / max(np.linalg.norm(b), 1.0), 0.1 / (max(A) * M))
        # RK4 in s
        k1 = b
        k2 = field(x + 0.5 * ds * k1, V, A, S)[0]
        k3 = field(x + 0.5 * ds * k2, V, A, S)[0]
        k4 = field(x + ds * k3, V, A, S)[0]
        x = x + ds / 6 * (k1 + 2 * k2 + 2 * k3 + k4); s_time += ds
        h = np.array([x[:3].sum() - 1, x[3:].sum() - 1])
        lc, lf = h[0] / h0[0], h[1] / h0[1]
        if lf > 1e-6 and lc > 1e-10:
            maxdev = max(maxdev, abs(np.log(lc) / A[0] - np.log(lf) / A[1]))
        flips += (x[:3].argmax(), x[3:].argmax()) != am0
        if lf < 1e-3:
            break
    res.append(dict(s=s_time, lam_f=float(lf), maxdev_logsigma=float(maxdev), argmax_flips=int(flips)))
    print(n, res[-1])
json.dump(res, open(_paths.RESULTS / "noise_memory.json", "w"), indent=1)
print("max deviation", max(r["maxdev_logsigma"] for r in res), "argmax flips", sum(r["argmax_flips"] for r in res))
