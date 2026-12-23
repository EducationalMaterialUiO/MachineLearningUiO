"""Figure for the section "A cluster of atoms as a sequence" of Chapter 11.

Run ``cluster_sequences.py`` in ``BookPrograms/chapter11_recurrent_networks``
first: it writes ``cluster_sequences.npz``, which this script reads.

    cd BookFigures && python3 ch11_cluster_figure.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "BookPrograms",
                    "chapter11_recurrent_networks")
sys.path.insert(0, HERE)
from common import plt, np, save

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
R = np.load(os.path.join(PROG, "cluster_sequences.npz"))
t = R["t"]
MODELS = (("gru", "GRU", GREY), ("vector", "cell, network force", YEL),
          ("coord", "cell, energy of coordinates", RED),
          ("dist", "cell, energy of distances", BLUE),
          ("exact", "cell, exact force", GREEN))

fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
ax = axs[0]
for key, label, colour in MODELS:
    first = 10 if key == "gru" else 2
    ax.semilogy(t[first:], R["d_" + key][first:], color=colour, lw=1.3,
                label=label)
ax.semilogy(R["t_ff"], R["d_ff"], color="k", lw=1.0, ls=":",
            label="learned vs. Gupta forces (Ch. 14)")
ax.axhline(0.047, color="k", lw=0.8, ls="--")
ax.set_xlabel("time $t$")
ax.set_ylabel("rms distance to reference")
ax.set_title("(a) free rollouts", fontsize=10)
ax.legend(fontsize=7.5, loc="lower right", ncol=2)

ax = axs[1]
for key, label, colour in MODELS:
    delta = np.abs(R["e_" + key])
    ax.semilogy(t[1:-1], np.where(delta > 0, delta, np.nan), color=colour,
                lw=1.1, label=label)
ax.set_xlabel("time $t$")
ax.set_ylabel("absolute change in estimated Gupta energy")
ax.set_title("(b) energy relative to the first interior frame", fontsize=10)
save(fig, 11, "cluster_sequences")
