"""Staggered commitment of a three-level code (Figure 1, bottom row).

For v in {4, 8, 16, 24, 32} and V = v^3: posterior entropy H(x1 | I_t) of a flat token (a = 1, normalised by
log V) and of each level of a three-level code (a = 3, 1.6, 1, normalised by log v), sigma = 1, unit vertices,
uniform data. 25 values of t in [0.02, 0.98]; 400 draws per point for the flat token (240 for V > 5000), 600 per
level. The predicted commitment times t_k* are stored with the curves.

Usage: python experiments/commitment_entropy.py [--quick]   -> results/commitment_entropy.json
"""
import argparse
import json

import numpy as np

import _paths
from beckmann.posterior import entropy_curve

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="v in {4, 8}, 60 draws per point")
args = ap.parse_args()

SIGMA, A_FLAT, A_LEVELS = 1.0, 1.0, [3.0, 1.6, 1.0]
TS = np.linspace(0.02, 0.98, 25)
rng = np.random.default_rng(7)
vs = [4, 8] if args.quick else [4, 8, 16, 24, 32]

# t* uses s_n = sqrt(2 log n) here (the large-n form); the dotted lines of the figure are drawn from these values
ts_ = lambda n, a: float(1 - (1 + SIGMA * np.sqrt(2 * np.log(n))) ** (-1 / a))

out = {"ts": TS.tolist(), "panels": []}
for v in vs:
    V = v ** len(A_LEVELS)
    n_flat = 60 if args.quick else (240 if V > 5000 else 400)
    flat_m, flat_s = entropy_curve(V, A_FLAT, TS, rng, SIGMA, n=n_flat)
    levels = [entropy_curve(v, a, TS, rng, SIGMA, n=60 if args.quick else 600) for a in A_LEVELS]
    out["panels"].append({
        "v": v, "V": V,
        "flat": {"mean": flat_m, "samples": flat_s, "tstar": ts_(V, A_FLAT)},
        "levels": [{"mean": m, "samples": s_, "tstar": ts_(v, a)} for (m, s_), a in zip(levels, A_LEVELS)],
        "dims": {"flat": V, "hier": v * len(A_LEVELS)},
    })
    print(f"V={V:6d}  t*_flat={ts_(V, A_FLAT):.3f}  t*_levels=" + ", ".join(f"{ts_(v, a):.3f}" for a in A_LEVELS))
dst = _paths.RESULTS / "commitment_entropy.json"
json.dump(out, open(dst, "w"))
print("wrote", dst)
