"""Figure 7 (appendix): distances to the endpoint vertex along the flow and arrival times, coarse against fine.
Reads results/flow_order.json."""
import json

import numpy as np

import _paths
from _style import NAVY, TEAL, VIOLET, clean, plt

res = json.load(open(_paths.RESULTS / "flow_order.json"))
names = list(res)
fig, axs = plt.subplots(1, 3, figsize=(10.2, 2.75), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))

ax = axs[0]
for o in res[names[0]]["runs"][:40]:
    t = np.array(o["trace"])
    ax.semilogy(t[:, 0], t[:, 2], color=VIOLET, lw=0.6, alpha=0.35)
    ax.semilogy(t[:, 0], t[:, 3], color=TEAL, lw=0.6, alpha=0.35)
sg = np.linspace(0, 4.5, 200)
ax.semilogy(sg, np.exp(-5 * sg), color=NAVY, lw=1.3, ls=(0, (4, 2)), label=r"$e^{-5\varsigma}$")
ax.semilogy(sg, np.exp(-1 * sg), color="#333333", lw=1.3, ls=(0, (1, 1.5)), label=r"$e^{-\varsigma}$")
ax.plot([], [], color=VIOLET, lw=1.2, label="cluster block")
ax.plot([], [], color=TEAL, lw=1.2, label="word block")
ax.axhline(0.05, color="#999999", lw=0.6)
ax.set_ylim(1e-6, 3)
ax.set_xlim(0, 4.5)
ax.set_xlabel(r"flow time $\varsigma$")
ax.set_ylabel(r"$\|\mathbf{Z}^{k}(\varsigma)-\mathbf{e}^\star_k\|$")
ax.set_title(r"(a) $a=(5,1)$: distance to the endpoint vertex", fontsize=9)
ax.legend(frameon=False, fontsize=7, loc="lower left", ncol=2)

for ax, name, title in ((axs[1], names[0], r"(b) exponent staggering $a=(5,1)$"),
                        (axs[2], names[1], r"(c) noise staggering $\sigma=(0.3,0.8)$")):
    S = res[name]["summary"]
    hs = np.array([o["hit_s"] for o in res[name]["runs"] if None not in o["hit_s"]])
    ctrl = np.array([o["hit_s"] for o in res[names[2]]["runs"] if None not in o["hit_s"]])
    ax.scatter(ctrl[:, 1], ctrl[:, 0], s=4, color="#BBBBBB", lw=0, label=r"control $a=(1,1),\ \sigma=0.55$")
    ax.scatter(hs[:, 1], hs[:, 0], s=5, color=VIOLET if "exponent" in name else TEAL, lw=0,
               label=f"coarse first: {100 * S['coarse_first']:.1f}%")
    m = max(hs.max(), ctrl.max()) * 1.05
    ax.plot([0, m], [0, m], color="#444444", lw=0.8, ls=(0, (1, 2)))
    ax.set_xlim(0, m)
    ax.set_ylim(0, m)
    ax.set_xlabel(r"word arrival time $s$")
    ax.set_ylabel(r"cluster arrival time $s$")
    ax.set_title(title, fontsize=9)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
for ax in axs:
    clean(ax)
fig.tight_layout()
fig.savefig(_paths.OUT / "flow_order.pdf")
print("wrote", _paths.OUT / "flow_order.pdf")
