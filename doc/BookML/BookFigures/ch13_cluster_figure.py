"""Figure for the section "Attention over time or over atoms" of
Chapter 13.

Run ``cluster_attention.py`` in ``BookPrograms/chapter13_transformers``
first (and ``cluster_sequences.py`` of Chapter 11 before it): this script
reads ``cluster_attention.npz`` and ``cluster_sequences.npz``.

    cd BookFigures && python3 ch13_cluster_figure.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "BookPrograms")
sys.path.insert(0, HERE)
from common import plt, np, save

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
R = np.load(os.path.join(PROG, "chapter13_transformers",
                         "cluster_attention.npz"))
S = np.load(os.path.join(PROG, "chapter11_recurrent_networks",
                         "cluster_sequences.npz"))
t = R["t"]

fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
ax = axs[0]
for K, colour in ((1, GREY), (2, YEL), (4, RED)):
    ax.semilogy(t[K:], R[f"d_frames{K}"][K:], color=colour, lw=1.2,
                label=f"frames as tokens, $K={K}$")
ax.semilogy(t[2:], R["d_atoms"][2:], color=BLUE, lw=1.4,
            label="atoms as tokens")
ax.semilogy(t[2:], S["d_exact"][2:], color=GREEN, lw=1.1,
            label="exact force in the same cell")
ax.semilogy(S["t_ff"], S["d_ff"], color="k", lw=1.0, ls=":",
            label="learned vs. Gupta forces (Ch. 14)")
ax.axhline(0.047, color="k", lw=0.8, ls="--")
ax.set_xlabel("time $t$")
ax.set_ylabel("rms distance to reference")
ax.set_title("(a) free rollouts", fontsize=10)
ax.legend(fontsize=7.5, loc="lower right", ncol=2)

ax = axs[1]
off = ~np.eye(7, dtype=bool)
for h, (colour, marker) in enumerate(((BLUE, "o"), (RED, "s"))):
    ax.plot(R["distances"][off], R["attention"][h][off], marker, ms=4,
            color=colour, alpha=0.8, label=f"head {h + 1}")
ax.axhline(1 / 6, color="k", lw=0.8, ls="--")
ax.set_xlabel("mean distance between atoms $i$ and $j$")
ax.set_ylabel("mean attention $A_{ij}$")
ax.set_title("(b) where an atom looks", fontsize=10)
ax.legend(fontsize=8)
save(fig, 13, "cluster_attention")
