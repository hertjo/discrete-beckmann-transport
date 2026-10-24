"""Streamlines of the exact Beckmann field (Figure 1 top, Figure 5, Figure 6).

duoprism  Delta^2 (cluster) x Delta^2 (word), 9 words in 3 clusters of 3, product-uniform data,
          a = (5, 1), sigma = 0.55. Streamlines are integrated in the ambient space R^6 with a midpoint rule and
          projected onto the affine hull after every step; they stop within 0.02 of a vertex.
simplex   flat DBTM on one simplex Delta^2 (V = 3), linear interpolant (a = 1), sigma = 0.6, plus one highlighted
          trajectory X_s(x0). Coordinates are stored in the 2D layout of the figure.

Usage: python experiments/exact_fields.py [--n 300] [--only duoprism|simplex]
       -> results/field_duoprism.json, results/field_simplex.json
"""
import argparse
import json

import numpy as np

import _paths
from beckmann.fields import ProductField

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=300, help="number of duoprism seeds")
ap.add_argument("--only", choices=["duoprism", "simplex"])
args = ap.parse_args()


def duoprism(n):
    F = ProductField([3, 3], [5.0, 1.0], sigma=0.55, ts=np.linspace(0.0, 0.995, 200))
    E = F.E

    def streamline(x, h=0.012, steps=2400, eps=0.02):
        pts = [x.copy()]
        for _ in range(steps):
            v = F.b(x)[0]
            sp = np.linalg.norm(v)
            if sp < 1e-9:
                break
            v2 = F.b(x + 0.5 * h * v / sp)[0]
            x = F.project(x + h * v2 / (np.linalg.norm(v2) + 1e-12))[0]
            pts.append(x.copy())
            d = np.linalg.norm(E - x, axis=1)
            if d.min() < eps:
                pts.append(E[d.argmin()].copy())
                return np.array(pts), int(d.argmin())
        return np.array(pts), None

    rng = np.random.default_rng(3)
    lines = []
    for _ in range(n):  # seeds: tangent Gaussian noise around the barycentre of the hull
        z = rng.normal(0, 0.62, size=6)
        x0 = F.project(np.r_[np.full(3, 1 / 3), np.full(3, 1 / 3)] + z)[0]
        pts, sink = streamline(x0)
        if sink is not None:
            lines.append({"pts": pts[::3].tolist() + [pts[-1].tolist()], "sink": sink})
    print("duoprism: streamlines", len(lines), "per word", np.bincount([l["sink"] for l in lines], minlength=9))
    return {"lines": lines, "E": E.tolist(), "atoms": F.atoms}


def simplex():
    F = ProductField([3], [1.0], sigma=0.6, ts=np.linspace(0.0, 0.995, 400))
    E = F.E
    V2 = np.array([[300.0, 72.0], [115.0, 452.0], [535.0, 425.0]])  # vertex positions of the 2D layout

    def b(p):
        return F.tangent(F.b(p))

    to2 = lambda p: np.atleast_2d(p) @ V2

    def from2(q):
        return np.linalg.solve(np.vstack([V2.T, np.ones(3)]), np.r_[q, 1.0])

    def streamline(p, h=0.004, steps=4000, eps=0.012):
        pts = [p.copy()]
        for _ in range(steps):
            v = b(p)[0]
            sp = np.linalg.norm(v)
            if sp < 1e-10:
                break
            v2 = b(p + 0.5 * h * v / sp)[0]
            p = p + h * v2 / (np.linalg.norm(v2) + 1e-12)
            pts.append(p.copy())
            d = np.linalg.norm(E - p, axis=1)
            if d.min() < eps:
                pts.append(E[d.argmin()].copy())
                return np.array(pts), int(d.argmin())
        return np.array(pts), None

    C0, R0, G = np.array([320.0, 327.0]), 292.0, V2.mean(0)
    seeds = [C0 + R0 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 150, endpoint=False)]
    seeds += [G + 105 * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0, 2 * np.pi, 30, endpoint=False) + 0.05]
    lines = []
    for sd in seeds:
        pts, sink = streamline(from2(sd))
        if sink is not None:
            q = to2(pts)
            lines.append({"q": q[:: max(1, len(q) // 160)].tolist() + [q[-1].tolist()], "sink": sink})
    pts, sink = streamline(from2(np.array([372.0, 600.0])))
    traj = to2(pts)
    print("simplex: streamlines", len(lines), "per vertex", np.bincount([l["sink"] for l in lines], minlength=3),
          "trajectory ends at", sink)
    return {"lines": lines, "traj": traj[:: max(1, len(traj) // 200)].tolist() + [traj[-1].tolist()],
            "traj_sink": sink, "V2": V2.tolist()}


if args.only in (None, "duoprism"):
    json.dump(duoprism(args.n), open(_paths.RESULTS / "field_duoprism.json", "w"))
if args.only in (None, "simplex"):
    json.dump(simplex(), open(_paths.RESULTS / "field_simplex.json", "w"))
print("wrote results/field_*.json")
