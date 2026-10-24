"""Figure 1 (bottom row): posterior entropy of a flat token and of the levels of a three-level code against t,
with the predicted commitment times (dotted). Reads results/commitment_entropy.json."""
import json

import numpy as np

import _paths
from _style import MINT, SKY, TEAL, VIOLET, clean, plt

d = json.load(open(_paths.RESULTS / "commitment_entropy.json"))
ts = np.array(d["ts"])
P = d["panels"]
fig, axs = plt.subplots(1, len(P), figsize=(2.6 * len(P), 2.6), sharey=True, squeeze=False)
series = [("flat", VIOLET, "DBTM (flat)")] + [(i, c, lab) for i, c, lab in
                                              zip(range(3), [SKY, TEAL, MINT], ["level 1 (cluster)", "level 2", "level 3 (word)"])]
for ax, p in zip(axs[0], P):
    for key, c, lab in series:
        s = p["flat"] if key == "flat" else p["levels"][key]
        smp = np.array(s["samples"])
        ax.scatter(np.repeat(ts, smp.shape[1]), smp.ravel(), s=4, color=c, alpha=0.3, lw=0)
        ax.plot(ts, s["mean"], color=c, lw=1.6, marker="o", ms=2.5, label=lab)
        ax.axvline(s["tstar"], color=c if key != "flat" else "#333333", lw=0.8, ls=(0, (1, 2)))
    V, v = p["V"], p["v"]
    ax.set_title(rf"$V={V:,}={v}^3$ (dim ${V:,}\to{3 * v}$)".replace(",", "{,}"), fontsize=8.5)
    ax.set_xlabel(r"interpolation time $t$")
    ax.set_xlim(0, 1)
    clean(ax)
axs[0][0].set_ylabel(r"posterior entropy $H(x_1\mid I_t)/\log V$", fontsize=8)
axs[0][0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(_paths.OUT / "commitment_entropy.pdf")
print("wrote", _paths.OUT / "commitment_entropy.pdf")
