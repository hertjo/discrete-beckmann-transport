"""Sharp commitment threshold (threshold theorem, Figure 3).

For n vertices, truth e_k and x0 ~ N(0, sigma^2 I) the posterior mass of the truth is
    pi_star = 1 / (1 + sum_{j != k} exp(rho (g_j - g_k) - rho^2)),   g ~ N(0, I_n),
with rho = (1 - alpha) / (alpha sigma). Estimates E[pi_star] and its 10/90 % quantiles against
rho / s_n, s_n = sqrt(2 log(n - 1)), for n = 10, 100, 10^4, 10^6.

Usage: python experiments/threshold_mc.py [--trials 400] [--quick]   -> results/threshold_mc.json
"""
import argparse
import json

import numpy as np

import _paths
from beckmann.posterior import pi_star

ap = argparse.ArgumentParser()
ap.add_argument("--trials", type=int, default=400, help="draws per point (n = 10^6 uses 120)")
ap.add_argument("--quick", action="store_true", help="40 draws per point, n <= 10^4")
args = ap.parse_args()

rng = np.random.default_rng(0)
NS = [10, 100, 10_000] if args.quick else [10, 100, 10_000, 1_000_000]
R = np.linspace(0.0, 2.0, 41)
trials = 40 if args.quick else args.trials

res = {}
for n in NS:
    s = np.sqrt(2 * np.log(n - 1))
    rows = []
    for r in R:
        p = pi_star(n, r * s, trials if n < 10**6 else 120, rng)
        rows.append([float(r), float(p.mean()), float(np.quantile(p, 0.1)), float(np.quantile(p, 0.9))])
    res[str(n)] = {"s": float(s), "rows": rows}
    at = {round(rw[0], 1): round(rw[1], 3) for rw in rows if any(abs(rw[0] - v) < 1e-9 for v in (0.8, 1.0, 1.2))}
    print(f"n={n:>8}  s_n={s:.3f}  E[pi*] at rho/s_n = 0.8, 1.0, 1.2: {list(at.values())}")
out = _paths.RESULTS / "threshold_mc.json"
json.dump(res, open(out, "w"), indent=1)
print("wrote", out)
