"""Numerical checks of the convergence theorem (Section 3, Theorem "Convergence and transport").

Exact coarse-to-fine field for L=1, K=2, unequal sizes v=(3,2), unequal sigma, schedules a=(a1,a2),
non-uniform data weights pi over the 6 configurations.  Checks
  (1) structure b^k = a_k M (pbar^k - x^k)                      [Lemma struct]
  (2) M(x) * V(x) bounded above and below near a vertex           [Thm local (ii)]
  (3) local hitting time tau(x) / V(x) bounded above and below    [Thm local (ii)]
  (4) mu0-a.e. absorption, T#mu0 = mu1, E tau <= 1                [Thm global]
V(x) = max_k ||x^k - e^k||^{1/a_k}.

Usage: python experiments/convergence_checks.py [--quick]   -> results/convergence.json
"""
import argparse
import itertools
import json
import sys

import numpy as np

import _paths

V_SIZES = (3, 2)
SIG = np.array([0.6, 0.4])
U = np.linspace(np.log(1e-12), 0.0, 1500)          # log tau grid
TAU = np.exp(U); DU = U[1] - U[0]
CONFIGS = list(itertools.product(*[range(v) for v in V_SIZES]))
OFF = np.cumsum((0,) + V_SIZES)[:-1]
D = sum(V_SIZES)

def vertex(j):
    e = np.zeros(D)
    for k, jk in enumerate(j): e[OFF[k] + jk] = 1.0
    return e
E = np.stack([vertex(j) for j in CONFIGS])          # (J, D)

def blocks(x):
    return [x[..., OFF[k]:OFF[k] + V_SIZES[k]] for k in range(len(V_SIZES))]

def logp(x, a):
    """log p(x | tau, j) for x (P,D): returns (P, G, J)."""
    out = 0.0
    for k, v in enumerate(V_SIZES):
        al = TAU ** a[k]                             # (G,)
        xk = x[:, None, None, OFF[k]:OFF[k] + v]     # (P,1,1,v)
        ek = E[None, None, :, OFF[k]:OFF[k] + v]     # (1,1,J,v)
        d2 = ((xk - (1 - al)[None, :, None, None] * ek) ** 2).sum(-1)   # (P,G,J)
        s2 = (al * SIG[k]) ** 2
        out = out - 0.5 * v * np.log(2 * np.pi * s2)[None, :, None] - d2 / (2 * s2[None, :, None])
    return out

def field(x, a, pi, chunk=150):
    if len(x) > chunk:
        outs = [field(x[i:i+chunk], a, pi, chunk) for i in range(0, len(x), chunk)]
        return tuple(np.concatenate([o[k] for o in outs]) for k in range(4))
    """Returns b (P,D), M (P,), pbar (P,D) via log-sum-exp quadrature in log tau."""
    lp = logp(x, a) + np.log(pi)[None, None, :]
    m = lp.max(axis=(1, 2), keepdims=True)
    w = np.exp(lp - m)                               # (P,G,J)
    Zj = (w * DU).sum(1)                             # int p/(1-t) dt = int p du       (P,J)
    Qj = (w * (TAU * DU)[None, :, None]).sum(1)      # int p dt = int p tau du         (P,J)
    Z, Q = Zj.sum(1), Qj.sum(1)
    M = Z / Q
    pbar = (Zj @ E) / Z[:, None]
    a_vec = np.concatenate([np.full(v, a[k]) for k, v in enumerate(V_SIZES)])
    b = a_vec[None, :] * M[:, None] * (pbar - x)
    # direct formula for b (eq:field) to check the structure lemma
    bdir = np.zeros_like(x)
    for k, v in enumerate(V_SIZES):
        sl = slice(OFF[k], OFF[k] + v)
        bdir[:, sl] = a[k] * (np.einsum('pj,jd->pd', Zj, E[:, sl]) - Z[:, None] * x[:, sl]) / Q[:, None]
    return b, M, pbar, bdir

def Vfun(x, j, a):
    e = vertex(j)
    return np.max(np.stack([np.linalg.norm(xb - eb, axis=-1) ** (1 / a[k])
                            for k, (xb, eb) in enumerate(zip(blocks(x), blocks(e)))]), axis=0)

def run(x, a, pi, dsig=0.05, nmax=4000, vstop=1e-6, dstop=1e-12):
    """Integrate in sigma-time dx/dsigma = a_k (pbar - x), accumulate s = int dsigma / M.
    Stop when V (to the nearest supported vertex) < vstop or every block is within dstop of it (float64 limit).
    Returns s at stop, the extrapolated hitting time s + V/|dV/ds|, the hit vertex, and the range of dV/ds
    observed while V < 0.05 (Theorem: dV/ds in [-C, -c])."""
    a_vec = np.concatenate([np.full(v, a[k]) for k, v in enumerate(V_SIZES)])
    P = len(x); s = np.zeros(P); done = np.zeros(P, bool); hit = -np.ones(P, int)
    tau = np.full(P, np.nan); smin = np.full(P, np.inf); smax = np.full(P, -np.inf)
    s_in = np.full(P, np.nan); v_in = np.full(P, np.nan)   # time and V when V first drops below 0.05
    Vs0 = np.stack([Vfun(x, j, a) for j in CONFIGS], 1); vprev = Vs0.min(1); jprev = Vs0.argmin(1)
    for _ in range(nmax):
        idx = np.where(~done)[0]
        if len(idx) == 0: break
        xa = x[idx]
        _, M, pbar, _ = field(xa, a, pi)
        x[idx] = xa + dsig * a_vec * (pbar - xa)
        ds = dsig / M
        s[idx] += ds
        Vs = np.stack([Vfun(x[idx], j, a) for j in CONFIGS], 1)
        jn = Vs.argmin(1); vmin = Vs.min(1)
        slope = (vmin - vprev[idx]) / ds
        dmax = np.max(np.abs(x[idx] - E[jn]), axis=1)
        near = (vmin < 0.05) & (jn == jprev[idx]) & (dmax > 1e-10)   # exclude float64 stagnation
        new_in = (vmin < 0.05) & np.isnan(s_in[idx])
        s_in[idx[new_in]] = s[idx[new_in]]; v_in[idx[new_in]] = vmin[new_in]
        smin[idx[near]] = np.minimum(smin[idx[near]], slope[near]); smax[idx[near]] = np.maximum(smax[idx[near]], slope[near])
        vprev[idx] = vmin; jprev[idx] = jn
        fin = (vmin < vstop) | (dmax < dstop)
        # remaining time ~ V / (average slope since entering V < 0.05)
        avg = (v_in[idx] - vmin) / np.maximum(s[idx] - s_in[idx], 1e-300)
        tau[idx[fin]] = s[idx[fin]] + vmin[fin] / np.maximum(avg[fin], 1e-12)
        done[idx[fin]] = True; hit[idx[fin]] = jn[fin]
    return s, hit, done, tau, smin, smax

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one schedule, 60 global samples")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    pi = rng.dirichlet(np.ones(len(CONFIGS)) * 2.0)
    res = {"pi": pi.tolist(), "configs": CONFIGS}
    for a in [(5.0, 1.0)] if args.quick else [(5.0, 1.0), (1.0, 1.0), (1.0, 3.0)]:
        a = np.array(a); N = sum(a[k] * v for k, v in enumerate(V_SIZES))
        r = {"N": float(N)}
        # (1) structure lemma
        x = rng.normal(size=(50, D)) * 0.7
        b, M, pbar, bdir = field(x, a, pi)
        r["struct_rel_err"] = float(np.abs(b - bdir).max() / np.abs(bdir).max())
        # (2) M*V near vertex j* = 0, perturbations of size eps in random directions
        js = 0; e = vertex(CONFIGS[js]); MV, PB = [], []
        for eps in [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]:
            d = rng.normal(size=(200, D)); d /= np.linalg.norm(d, axis=1, keepdims=True)
            d *= eps * rng.uniform(0.05, 1, size=(200, 1))
            xx = e + d
            _, M, pbar, _ = field(xx, a, pi)
            Vx = Vfun(xx, CONFIGS[js], a)
            MV.append([eps, float((M * Vx).min()), float((M * Vx).max())])
        r["M_times_V"] = MV
        # (3) local hitting time tau / V
        TV = []
        for eps in [1e-1, 3e-2, 1e-2]:
            d = rng.normal(size=(100, D)); d /= np.linalg.norm(d, axis=1, keepdims=True); d *= eps
            xx = e + d; Vx = Vfun(xx, CONFIGS[js], a)
            s, hit, done, tau, smin, smax = run(xx.copy(), a, pi)
            TV.append({"eps": eps, "tau_over_V_min": float((tau / Vx)[done].min()), "tau_over_V_max": float((tau / Vx)[done].max()),
                       "dVds_min": float(smin[done].min()), "dVds_max": float(smax[done].max()),
                       "absorbed": float(done.mean()), "hit_jstar": float((hit[done] == js).mean())})
        r["tau_over_V"] = TV
        # (4) global: mu0 samples
        x0 = rng.normal(size=(60 if args.quick else 600, D)) * np.concatenate([np.full(v, SIG[k]) for k, v in enumerate(V_SIZES)])
        s, hit, done, tau, smin, smax = run(x0.copy(), a, pi)
        freq = np.bincount(hit[done], minlength=len(CONFIGS)) / done.sum()
        r["global"] = {"absorbed_frac": float(done.mean()), "mean_tau": float(tau[done].mean()),
                       "freq": freq.tolist(), "max_abs_freq_minus_pi": float(np.abs(freq - pi).max()),
                       "mc_se": float(np.sqrt(pi.max() * (1 - pi.max()) / done.sum()))}
        res[str(tuple(a))] = r
        print(tuple(a), json.dumps(r, indent=1)); sys.stdout.flush()
    json.dump(res, open(_paths.RESULTS / "convergence.json", "w"), indent=1)
