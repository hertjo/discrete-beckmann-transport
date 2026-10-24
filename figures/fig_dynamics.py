"""Figure 4: dynamics of the coarse-to-fine flow on Delta^2 x Delta^1. Reads results/dynamics.npz.

(a) prior samples under dX/ds = b(X) at several flow times, coloured by the word they reach; (b) hitting time on a
slice with the in-slice field direction; (c) posterior over the 6 words along the interpolant towards "network",
coarse-to-fine against flat DBTM; (d) fraction of particles whose cluster and word are resolved.
"""
import numpy as np

import _paths
from _style import CLUSTER, NAVY, TEAL, VIOLET, clean, plt

D = np.load(_paths.RESULTS / "dynamics.npz")
TRI = D["tri"]
WORDS = ["flow", "stream", "map", "chart", "model", "network"]
wcol = [CLUSTER[j // 2] for j in range(6)]
fig = plt.figure(figsize=(11, 5.6))
gs = fig.add_gridspec(2, 6, height_ratios=[0.8, 1.05])

# (a) filmstrip
for i, (s, k) in enumerate(zip(D["snap_s"], D["snap_idx"])):
    ax = fig.add_subplot(gs[0, i])
    P = D["P3"][k]
    ax.plot(*np.r_[TRI, TRI[:1]].T, color=NAVY, lw=0.8)
    ax.scatter(P[:, 0], P[:, 1], s=5, c=[wcol[j] for j in D["final"]], lw=0, alpha=0.7)
    ax.scatter(D["data3"][:, 0], D["data3"][:, 1], s=14, color=NAVY, zorder=3)
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.4, 1.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(rf"$s={s:g}$", fontsize=9)
fig.text(0.01, 0.97, "(a)", fontsize=10)

# (b) hitting time on a slice
ax = fig.add_subplot(gs[1, 0:2])
im = ax.pcolormesh(D["gx"], D["gy"], D["tau"], cmap="Purples", shading="auto")
ax.streamplot(D["gx"], D["gy"], D["fld"][..., 0], D["fld"][..., 1], color="white", linewidth=0.5, density=0.9, arrowsize=0.5)
ax.plot(*np.r_[TRI, TRI[:1]].T, color=NAVY, lw=0.8)
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, label=r"$\tau(x)$")
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(rf"(b) hitting time on the slice $z={float(D['zs']):.2f}$", fontsize=9)

# (c) posterior streams
for j, (key, title) in enumerate((("sh", "coarse-to-fine $a=(5,1)$"), ("sf", "flat DBTM, $a=1$"))):
    ax = fig.add_subplot(gs[1, 2 + j])
    ax.stackplot(D["tq"], D[key].T, colors=[(*plt.matplotlib.colors.to_rgb(c), 0.35 + 0.5 * (i % 2)) for i, c in enumerate(wcol)],
                 labels=WORDS)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel(r"$t$")
    ax.set_title(f"(c) {title}", fontsize=9)
    if j == 0:
        ax.set_ylabel(r"$P(x_1=w\mid I_t)$, truth: network")
        ax.legend(frameon=False, fontsize=6, loc="upper left")
    tst = D["tstar"]
    for t in (tst[:2] if key == "sh" else tst[2:]):
        ax.axvline(t, color="#333333", lw=0.8, ls=(0, (1, 2)))

# (d) resolved fractions
ax = fig.add_subplot(gs[1, 4:6])
s = np.arange(len(D["res"])) * float(D["ds"])
ax.plot(s, D["res"][:, 0], color=VIOLET, lw=1.6, label="cluster resolved")
ax.plot(s, D["res"][:, 1], color=TEAL, lw=1.6, label="word resolved")
ax.set_xlabel(r"flow time $s$")
ax.set_ylabel("fraction of particles")
ax.set_xlim(0, s[-1])
ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.set_title("(d) clusters resolve before words", fontsize=9)
clean(ax)
fig.tight_layout()
fig.savefig(_paths.OUT / "dynamics.pdf")
print("wrote", _paths.OUT / "dynamics.pdf")
