"""Figure 2: commitment under correlation. Reads results/correlated.json."""
import json

import numpy as np

import _paths
from _style import NAVY, TEAL, VIOLET, clean, plt

d = json.load(open(_paths.RESULTS / "correlated.json"))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 2.7))
for (rk, p), c in zip(d["part1"].items(), [NAVY, VIOLET, TEAL]):
    a = np.array(p["rows"])
    ax1.fill_between(a[:, 0], a[:, 2], a[:, 3], color=c, alpha=0.16, lw=0)
    ax1.plot(a[:, 0], a[:, 1], color=c, lw=1.8, label=rf"rank {rk}, $\bar w={p['wbar']:.2g}$")
    if np.isfinite(p["rho_w_over_s"]):
        ax1.axvline(p["rho_w_over_s"], color=c, lw=0.9, ls=(0, (1, 2)))
ax1.set_xlabel(r"$\rho/\sqrt{2\log(n-1)}$  ($n=1000$, Zipf marginal)")
ax1.set_ylabel(r"$\pi_\star$")
ax1.set_xlim(0, 2.2)
ax1.set_ylim(-0.02, 1.02)
ax1.legend(frameon=False, fontsize=7.5, loc="lower right")
b, times = np.array(d["part2"]["rows"]), d["part2"]["times"]
ax2.fill_between(b[:, 0], b[:, 4], b[:, 5], color=VIOLET, alpha=0.18, lw=0)
ax2.plot(b[:, 0], b[:, 3], color=VIOLET, lw=1.8, label=r"cluster $1-\pi_\star^{\ell,1}$")
ax2.fill_between(b[:, 0], b[:, 7], b[:, 8], color=TEAL, alpha=0.18, lw=0)
ax2.plot(b[:, 0], b[:, 6], color=TEAL, lw=1.8, label=r"token $1-\pi_\star^{\mathrm{tok}}$")
ax2.axvline(times["t_c_corr"], color=VIOLET, lw=0.9, ls=(0, (1, 2)))
ax2.axvline(times["t_f_corr"], color=TEAL, lw=0.9, ls=(0, (1, 2)))
ax2.set_xlabel(r"interpolation time $t$  (Markov chain, $V=8$, $a=(5,1)$)")
ax2.set_ylabel("posterior error")
ax2.set_xlim(0, 1)
ax2.set_ylim(-0.02, 1.02)
ax2.legend(frameon=False, fontsize=7.5, loc="upper right")
for ax in (ax1, ax2):
    clean(ax)
fig.tight_layout()
fig.savefig(_paths.OUT / "correlated.pdf")
print("wrote", _paths.OUT / "correlated.pdf")
