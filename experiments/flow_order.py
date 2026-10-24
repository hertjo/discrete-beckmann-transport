"""The flow removes the noise of each level on its own schedule (Figure 7, appendix).

Exact coarse-to-fine field on Delta^2 x Delta^2 with product-uniform data. Integrates the flow in the flow time
varsigma (dZ/dvarsigma = b(Z) / M(Z), RK4, step 0.02) and records, per block, the first flow time and original
time s at which the block is within 0.05 of a vertex, the endpoint vertex and argmax(x0). Three settings:
exponent staggering a = (5, 1), noise staggering sigma = (0.3, 0.8), and the control a = (1, 1), sigma = 0.55.
Then checks the two-sided distance bound on the stored trajectories (40 per setting) and summarises the
integrals K and the arrival times.

Usage: python experiments/flow_order.py [--n 500]   -> results/flow_order.json
"""
import argparse
import json

import numpy as np

import _paths
from beckmann.fields import product_uniform_field as field

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=500, help="prior samples per setting")
args = ap.parse_args()

EPS, DSIG, SIGMAX = 0.05, 0.02, 14.0
CONFIGS = {
    "exponent a=(5,1), sigma=(.55,.55)": ((5.0, 1.0), (0.55, 0.55)),
    "noise a=(1,1), sigma=(.3,.8)": ((1.0, 1.0), (0.30, 0.80)),
    "control a=(1,1), sigma=(.55,.55)": ((1.0, 1.0), (0.55, 0.55)),
}
V = (3, 3)
N = args.n


def g(z, A, S):
    b, M, pb, _ = field(z, V, A, S)
    return b / M, M, pb


def run(A, S, rng):
    out = []
    for n in range(N):
        x0 = np.concatenate([rng.normal(0, s, v) for v, s in zip(V, S)])
        z, sig, s_time = x0.copy(), 0.0, 0.0
        hit_sig, hit_s = [None, None], [None, None]
        istar = [int(x0[:3].argmax()), int(x0[3:].argmax())]
        Kc = {1e-4: [0.0, 0.0], 1e-6: [0.0, 0.0]}  # running int a_k e^{a_k sigma} ||pbar_k - e_i*|| d sigma
        dist_bounds_ok = True
        h0 = [x0[:3].sum() - 1, x0[3:].sum() - 1]
        trace = []
        while sig < SIGMAX:
            k1, M1, pb1 = g(z, A, S)
            k2, _, _ = g(z + .5 * DSIG * k1, A, S)
            k3, _, _ = g(z + .5 * DSIG * k2, A, S)
            k4, M4, _ = g(z + DSIG * k3, A, S)
            for k in range(2):
                lam = np.exp(-A[k] * sig)
                val = A[k] * np.exp(A[k] * sig) * np.linalg.norm(pb1[k] - np.eye(3)[istar[k]]) * DSIG
                for cut in Kc:
                    if lam > cut:
                        Kc[cut][k] += val
                zk = z[3 * k:3 * k + 3]  # deterministic lower bound (distance to the hull)
                if np.linalg.norm(zk - np.eye(3)[istar[k]]) < lam * abs(h0[k]) / np.sqrt(3) - 1e-9:
                    dist_bounds_ok = False
            if min(np.exp(-A[0] * sig), np.exp(-A[1] * sig)) < 1e-6 and hit_sig[0] is not None and hit_sig[1] is not None:
                break
            if n < 40:
                trace.append([sig, s_time] + [float(np.linalg.norm(z[3 * k:3 * k + 3] - np.eye(3)[istar[k]])) for k in range(2)])
            z = z + DSIG / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            s_time += DSIG * 0.5 * (1 / M1 + 1 / M4)
            sig += DSIG
            for k, sl in enumerate((slice(0, 3), slice(3, 6))):
                if hit_sig[k] is None and np.min(np.linalg.norm(z[sl][None] - np.eye(3), axis=1)) < EPS:
                    hit_sig[k], hit_s[k] = sig, s_time
        out.append(dict(hit_sigma=hit_sig, hit_s=hit_s, end=[int(z[:3].argmax()), int(z[3:].argmax())],
                        argmax0=istar, K={str(c): v for c, v in Kc.items()}, lower_bound_ok=dist_bounds_ok,
                        trace=trace, h0=h0, x0=x0.tolist()))
    return out


def bound_check(name, d, a):
    """Two-sided bound lam * |h0| / sqrt(3) <= dist <= lam * (||x0 - e|| + K) on the stored trajectories."""
    viol, ratio = 0, []
    for o in d["runs"]:
        if not o["trace"]:
            continue
        x0, K = np.array(o["x0"]), o["K"]["1e-06"]
        for k in range(2):
            e, xk = np.eye(3)[o["argmax0"][k]], x0[3 * k:3 * k + 3]
            ub, lb = np.linalg.norm(xk - e) + K[k], abs(xk.sum() - 1) / np.sqrt(3)
            for row in o["trace"]:
                lam, dist = np.exp(-a[k] * row[0]), row[2 + k]
                if lam < 1e-6:
                    continue  # K was accumulated only while lambda > 1e-6
                if dist > lam * ub * (1 + 1e-6) + 1e-12 or dist < lam * lb * (1 - 1e-6) - 1e-12:
                    viol += 1
                ratio.append(dist / (lam * ub))
    hs = np.array([o["hit_sigma"] for o in d["runs"]], dtype=float)
    return dict(bound_violations=viol, trajectories=sum(bool(o["trace"]) for o in d["runs"]),
                max_dist_over_upper=float(max(ratio)),
                a_times_median_hit_sigma=(np.nanmedian(hs, 0) * np.array(a)).tolist())


rng = np.random.default_rng(7)
res = {}
for name, (A, S) in CONFIGS.items():
    r = run(A, S, rng)
    both = [o for o in r if None not in o["hit_sigma"]]
    hs = np.array([o["hit_sigma"] for o in both])
    Ks = np.array([[o["K"]["0.0001"], o["K"]["1e-06"]] for o in r])
    summ = dict(N=N, finished=len(both),
                coarse_first=float(np.mean([o["hit_sigma"][0] < o["hit_sigma"][1] for o in both])),
                endpoint_equals_argmax_x0=float(np.mean([o["end"] == o["argmax0"] for o in r])),
                lower_bound_ok=bool(all(o["lower_bound_ok"] for o in r)),
                K_median_cut1e4=np.median(Ks[:, 0], 0).tolist(), K_median_cut1e6=np.median(Ks[:, 1], 0).tolist(),
                K_max_rel_change=float(np.max(np.abs(Ks[:, 1] - Ks[:, 0]) / (Ks[:, 0] + 1e-12))),
                median_hit_sigma=np.median(hs, 0).tolist(),
                sigma_star=[float(np.log(1 + s * np.sqrt(2 * np.log(2))) / a) for a, s in zip(A, S)],
                median_hit_s=np.median(np.array([o["hit_s"] for o in both]), 0).tolist())
    res[name] = dict(summary=summ, runs=r)
    res[name]["summary"]["bounds"] = bound_check(name, res[name], A)
    print(name, json.dumps(res[name]["summary"]), flush=True)
dst = _paths.RESULTS / "flow_order.json"
json.dump(res, open(dst, "w"))
print("wrote", dst)
