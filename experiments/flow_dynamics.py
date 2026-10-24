"""Dynamics of the coarse-to-fine flow on Delta^2 x Delta^1 (Figure 4).

The exact field with a_cluster = 5, a_word = 1, sigma = 0.55 and uniform data on the 6 vertex pairs.
  (a) 900 prior samples integrated by the autonomous ODE dX/ds = b(X) (explicit Euler, step 0.02, absorption
      within 0.025 of a vertex): snapshots in the 3D layout of the prism and the hitting times.
  (b) the hitting time tau(x) on a horizontal slice of the prism and the in-slice field direction.
  (c) the posterior over the 6 words along the interpolant towards "network", averaged over x0, for the
      coarse-to-fine code and for flat DBTM (one-hot in R^6, a = 1, same sigma).
  (d) fraction of particles whose cluster and word are resolved.

Usage: python experiments/flow_dynamics.py [--n 900] [--grid 70]   -> results/dynamics.npz
"""
import argparse

import numpy as np

import _paths
from beckmann.fields import ProductField

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=900, help="particles")
ap.add_argument("--grid", type=int, default=70, help="resolution of the hitting-time slice")
args = ap.parse_args()

SIGMA, A_C, A_F = 0.55, 5.0, 1.0
F = ProductField([3, 2], [A_C, A_F], sigma=SIGMA, ts=np.linspace(0.0, 0.995, 220))
E = F.E
# 3D layout of the prism: the cluster triangle in the (X, Y) plane, the word coordinate along Z
TRI = np.array([[0.0, 1.0], [-0.866, -0.5], [0.866, -0.5]])
HZ = 1.25
DATA3 = np.array([np.r_[TRI[a], (b - 0.5) * HZ] for a, b in F.atoms])
rng = np.random.default_rng(11)


def lift(P3):
    """3D point on the affine hull -> ambient x in R^5."""
    P3 = np.atleast_2d(P3)
    p = np.linalg.solve(np.vstack([TRI.T, np.ones(3)]), np.vstack([P3[:, 0], P3[:, 1], np.ones(len(P3))])).T
    s = P3[:, 2] / HZ + 0.5
    return np.c_[p, 1 - s, s]


def to3(x):
    """Ambient R^5 -> 3D layout (tangential part on the affine hull)."""
    x = np.atleast_2d(x)
    p = x[:, :3] - x[:, :3].mean(1, keepdims=True) + 1 / 3
    q = x[:, 3:] - x[:, 3:].mean(1, keepdims=True) + 1 / 2
    return np.c_[p @ TRI, (q[:, 1] - 0.5) * HZ]


def b3(P3):
    v = F.tangent(F.b(lift(P3)))
    return np.c_[v[:, :3] @ TRI, v[:, 4] * HZ]


def integrate(x, s_max, ds, eps=0.025):
    """Euler on the ambient flow, absorbing at the data vertices. Returns path (steps, n, 5) and hitting times."""
    path, hit = [x.copy()], np.full(len(x), np.nan)
    alive = np.ones(len(x), bool)
    for k in range(int(round(s_max / ds))):
        if alive.any():
            x[alive] = x[alive] + ds * F.b(x[alive])
            d = np.linalg.norm(x[:, None, :] - E[None], axis=-1)
            j = d.argmin(1)
            new = alive & (d[np.arange(len(x)), j] < eps)
            x[new] = E[j[new]]
            hit[new] = (k + 1) * ds
            alive &= ~new
        path.append(x.copy())
    return np.array(path), hit


# (a) particles
DS = 0.02
x0 = rng.normal(0, SIGMA, size=(args.n, 5))
path, hit = integrate(x0.copy(), 3.0, DS)
final = np.linalg.norm(path[-1][:, None, :] - E[None], axis=-1).argmin(1)
SNAP_S = np.array([0.0, 0.12, 0.3, 0.6, 1.1, 2.4])
snap_idx = np.round(SNAP_S / DS).astype(int)
P3 = np.array([to3(p) for p in path])
print("particles: absorbed", np.isfinite(hit).mean().round(3), "median tau", np.nanmedian(hit).round(3))


def resolved(x3):
    d_cluster = np.min(np.linalg.norm(x3[:, None, :2] - TRI[None], axis=-1), axis=1)
    d_word = np.min(np.linalg.norm(x3[:, None, :] - DATA3[None], axis=-1), axis=1)
    return d_cluster, d_word


res = np.array([[np.mean(r < 0.12) for r in resolved(P3[i])] for i in range(len(P3))])

# (b) hitting time on a slice
G = args.grid
gx, gy = np.meshgrid(np.linspace(-1.35, 1.35, G), np.linspace(-1.2, 1.45, G))
ZS = -0.18
pts3 = np.c_[gx.ravel(), gy.ravel(), np.full(G * G, ZS)]
_, tau = integrate(lift(pts3).copy(), 6.0, 0.03)
fld = b3(pts3)
print("tau map: absorbed", np.isfinite(tau).mean().round(3), "range", np.nanmin(tau).round(2), np.nanmax(tau).round(2))

# (c) posterior streams along the interpolant towards x1 = "network" (atom (2, 1))
TQ = np.linspace(0.0, 0.995, 120)
J, M = 5, 400


def post_hier(t, x):
    ac, af = (1 - t) ** A_C, (1 - t) ** A_F
    lc = -((x[:, None, :3] - (1 - ac) * E[None, :, :3]) ** 2).sum(-1) / (2 * (ac * SIGMA) ** 2)
    lf = -((x[:, None, 3:] - (1 - af) * E[None, :, 3:]) ** 2).sum(-1) / (2 * (af * SIGMA) ** 2)
    l = lc + lf
    p = np.exp(l - l.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def post_flat(t, x):
    al = 1 - t
    l = (1 - al) * x / (al ** 2 * SIGMA ** 2)
    p = np.exp(l - l.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


sh, sf = [], []
x0h, x0f = rng.normal(0, SIGMA, size=(M, 5)), rng.normal(0, SIGMA, size=(M, 6))
eh, ef = E[J], np.eye(6)[J]
for t in TQ:
    ac, af = (1 - t) ** A_C, (1 - t) ** A_F
    xh = np.c_[ac * x0h[:, :3] + (1 - ac) * eh[:3], af * x0h[:, 3:] + (1 - af) * eh[3:]]
    sh.append(post_hier(t, xh).mean(0))
    sf.append(post_flat(t, (1 - t) * x0f + t * ef).mean(0))
tst = [1 - (1 + SIGMA * np.sqrt(2 * np.log(n))) ** (-1 / a) for n, a in ((3, A_C), (2, A_F), (6, 1.0))]
print("t*: cluster %.3f  word %.3f  flat %.3f" % tuple(tst))

dst = _paths.RESULTS / "dynamics.npz"
np.savez_compressed(dst, P3=P3.astype(np.float32), final=final, hit=hit, snap_s=SNAP_S, snap_idx=snap_idx, ds=DS,
                    res=res, gx=gx, gy=gy, zs=ZS, tau=tau.reshape(G, G), fld=fld.reshape(G, G, 3), tq=TQ,
                    sh=np.array(sh), sf=np.array(sf), tstar=np.array(tst), tri=TRI, hz=HZ, data3=DATA3)
print("wrote", dst)
