"""Figure 5: flat DBTM on one simplex Delta^2 (V = 3), exact field, sigma = 0.6, with one integrated trajectory.
Reads results/field_simplex.json."""
import json

import numpy as np
from matplotlib.collections import LineCollection

import _paths
from _style import CLUSTER, NAVY, VIOLET, plt

d = json.load(open(_paths.RESULTS / "field_simplex.json"))
V2 = np.array(d["V2"])
fig, ax = plt.subplots(figsize=(4.2, 4.2))
ax.add_collection(LineCollection([np.array(l["q"]) for l in d["lines"]], colors=[CLUSTER[l["sink"]] for l in d["lines"]],
                                 linewidths=0.6, alpha=0.6))
ax.plot(*np.r_[V2, V2[:1]].T, color=NAVY, lw=1.6)
tr = np.array(d["traj"])
ax.plot(tr[:, 0], tr[:, 1], color=VIOLET, lw=2.4)
ax.scatter(*tr[0], s=30, color=VIOLET, zorder=4)
for p, w in zip(V2, ["beckmann", "transport", "models"]):
    ax.scatter(*p, s=40, color=NAVY, zorder=4)
    ax.annotate(w, p, xytext=(5, 5), textcoords="offset points", fontsize=9, color="white",
                bbox=dict(boxstyle="square,pad=0.2", fc=VIOLET, ec="none"))
ax.set_xlim(0, 650)
ax.set_ylim(650, 0)
ax.set_aspect("equal")
ax.axis("off")
fig.tight_layout()
fig.savefig(_paths.OUT / "simplex.pdf")
print("wrote", _paths.OUT / "simplex.pdf")
