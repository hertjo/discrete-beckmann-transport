"""Figure 1 (top left): streamlines of the exact field on Delta^2 x Delta^2 (9 words in 3 clusters),
a = (5, 1), sigma = 0.55. Reads results/field_duoprism.json."""
import json

import numpy as np
from matplotlib.collections import LineCollection

import _paths
from _duoprism import ATOMS, E, WORDS, view
from _style import CLUSTER, NAVY, VIOLET, plt

d = json.load(open(_paths.RESULTS / "field_duoprism.json"))
fig, ax = plt.subplots(figsize=(5.2, 4.6))
segs, cols = [], []
for line in d["lines"]:
    segs.append(view(np.array(line["pts"])))
    cols.append(CLUSTER[ATOMS[line["sink"]][0]])
ax.add_collection(LineCollection(segs, colors=cols, linewidths=0.6, alpha=0.55))
Q = view(E)
for b in range(3):  # triangles of a fixed word index across clusters
    idx = [3 * a + b for a in range(3)] + [b]
    ax.plot(Q[idx, 0], Q[idx, 1], color=NAVY, lw=0.8, ls=(0, (3, 3)), alpha=0.6)
for a in range(3):  # word triangle of every cluster
    idx = [3 * a + b for b in range(3)] + [3 * a]
    ax.plot(Q[idx, 0], Q[idx, 1], color=VIOLET, lw=2.0)
ax.scatter(Q[:, 0], Q[:, 1], s=26, color=NAVY, zorder=3)
for j, (a, b) in enumerate(ATOMS):
    ax.annotate(WORDS[(a, b)], Q[j], xytext=(4, 4), textcoords="offset points", fontsize=9, color="white",
                bbox=dict(boxstyle="square,pad=0.2", fc=VIOLET, ec="none"), zorder=4)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(r"exact field on $\Delta^2_{\mathrm{cluster}}\times\Delta^2_{\mathrm{word}}$, $a=(5,1)$", fontsize=10, color=NAVY)
fig.tight_layout()
fig.savefig(_paths.OUT / "field_duoprism.pdf")
fig.savefig(_paths.OUT / "field_duoprism.png", dpi=160)
print("wrote", _paths.OUT / "field_duoprism.pdf")
