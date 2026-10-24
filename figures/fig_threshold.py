"""Figure 3: the commitment threshold sharpens with n. Reads results/threshold_mc.json."""
import json

import numpy as np

import _paths
from _style import NAVY, SKY, TEAL, VIOLET, clean, plt

res = json.load(open(_paths.RESULTS / "threshold_mc.json"))
fig, ax = plt.subplots(figsize=(5.4, 2.6))
for (n, d), c in zip(res.items(), [SKY, TEAL, VIOLET, NAVY]):
    a = np.array(d["rows"])
    ax.fill_between(a[:, 0], a[:, 2], a[:, 3], color=c, alpha=0.18, lw=0)
    ax.plot(a[:, 0], a[:, 1], color=c, lw=1.8, label=rf"$n={int(n):,}$".replace(",", r"{,}"))
ax.axvline(1.0, color="#444444", lw=0.9, ls=(0, (1, 2)))
ax.set_xlabel(r"$\rho/\sqrt{2\log(n-1)}$")
ax.set_ylabel(r"posterior mass of the truth $\pi_\star$")
ax.set_xlim(0, 2)
ax.set_ylim(-0.02, 1.02)
clean(ax)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(_paths.OUT / "threshold_mc.pdf")
print("wrote", _paths.OUT / "threshold_mc.pdf")
