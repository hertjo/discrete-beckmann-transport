"""Window shares under the best z-ordered exponents (Table 1, Proposition "Staggering as interval packing").

For each vocabulary V: a flat code with its best exponent, and codes with K = 2, 3 levels of equal size
v = round(V^(1/K)), whose windows are packed left to right (coarse first) to maximise the smallest share.
Prior scale sigma = 0.55 for every level (as in Table 1) and sigma = 1, z = 1.2816.

Usage: python experiments/tab_packing.py   -> results/tab_packing.json
"""
import json

import numpy as np

import _paths
from beckmann.schedules import G, lam, maxmin_fixed, packed_exponents, s_of

out = {}
for sig in (0.55, 1.0):
    print(f"--- prior scale sigma = {sig}")
    print(f"{'V':>7} | {'flat':>18} | {'K = 2':>24} | {'K = 3':>32}")
    for V in (256, 1024, 4096, 16384, 50257):
        sV = s_of(V)
        m, w = maxmin_fixed([lam(sig, sV)])
        a_flat = float(np.log1p(sig * (sV - 1.2816)) / np.exp(w[0][0]))
        row = {"flat": {"share": m, "a": a_flat}}
        cells = [f"{m:.3f} (a={a_flat:.2f})"]
        for K in (2, 3):
            v = int(round(V ** (1 / K)))
            As, mk = packed_exponents(v, K, sig)
            row[f"K{K}"] = {"v": v, "share": mk, "a": As}
            cells.append(f"{mk:.3f} (" + ", ".join(f"{x:.2f}" for x in As) + ")")
        out.setdefault(str(sig), {})[V] = row
        print(f"{V:>7} | {cells[0]:>18} | {cells[1]:>24} | {cells[2]:>32}")
json.dump(out, open(_paths.RESULTS / "tab_packing.json", "w"), indent=1)
print("wrote", _paths.RESULTS / "tab_packing.json")
