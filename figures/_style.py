"""Shared matplotlib style: Computer Modern text and the palette of the paper."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.unicode_minus": False, "axes.formatter.use_mathtext": True})
NAVY, VIOLET, SKY, TEAL, MINT = "#0500B5", "#6B67EE", "#93BDF8", "#50B2D7", "#6BDDB9"
GRID = "#E4E2F2"
CLUSTER = ["#3FC4F0", "#8C84EF", "#2FBF8F"]


def clean(ax):
    ax.grid(color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
