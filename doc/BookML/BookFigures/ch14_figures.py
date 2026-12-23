"""Figure of Chapter 14: graph neural networks for small clusters.

Run gnn_clusters.py in BookPrograms/chapter14_graph_networks first; it
writes gnn_clusters.npz, which this script reads.  Nothing is recomputed.

    cd BookFigures && python3 ch14_figures.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import plt, np, save

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
R = np.load(os.path.join(HERE, "..", "BookPrograms",
                         "chapter14_graph_networks", "gnn_clusters.npz"))

fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8))

# (a) the cluster as a graph, projected on its two principal axes
ax = axs[0]
X = R["cluster"] - R["cluster"].mean(0)
_, _, Vt = np.linalg.svd(X, full_matrices=False)
P = X @ Vt[:2].T
d = np.linalg.norm(X[:, None] - X[None, :], axis=-1)
for i in range(len(X)):
    for j in range(i + 1, len(X)):
        if d[i, j] < 1.15:
            ax.plot(P[[i, j], 0], P[[i, j], 1], "-", color=BLUE, lw=1.8, zorder=1)
        elif d[i, j] < 2.5:
            ax.plot(P[[i, j], 0], P[[i, j], 1], "-", color=GREY, lw=0.5,
                    alpha=0.5, zorder=0)
ax.scatter(P[:, 0], P[:, 1], s=260, color=YEL, edgecolor="k", zorder=2)
for i, p in enumerate(P):
    ax.text(p[0], p[1], str(i + 1), ha="center", va="center", fontsize=9, zorder=3)
ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("(a) a 7-atom cluster as a graph", fontsize=10)

# (b) error per atom against the size of the cluster
ax = axs[1]
E = R["energy_rows"]
ax.axvspan(2.7, 6.3, color=GREY, alpha=0.12, lw=0)
ax.text(4.5, 0.55, "training sizes", ha="center", fontsize=8, color=GREY)
ax.semilogy(E[:, 0], E[:, 1], "^-", color=GREY, label="pair model")
ax.semilogy(E[:, 0], E[:, 2], "o-", color=BLUE, label="message passing, 1 layer")
ax.semilogy(E[:, 0], E[:, 3], "s-", color=RED, label="message passing, 2 layers")
ax.set_xticks(E[:, 0].astype(int)); ax.set_ylim(1e-3, 1.0)
ax.set_xlabel("number of atoms"); ax.set_ylabel("error of the energy per atom")
ax.set_title("(b) energies, also for sizes never seen", fontsize=10)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.30, 0.52))

# (c) molecular dynamics with exact and with learned forces
ax = axs[2]
t = R["md_t"]
ax.plot(t, R["md_bond_exact"], "-", color="k", lw=1.2, label="exact forces")
ax.plot(t, R["md_bond_nn"], "--", color=RED, lw=1.2, label="learned forces")
ax.set_xlabel("$t$"); ax.set_ylabel("distance between atoms 1 and 2")
ax.set_title("(c) molecular dynamics", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
save(fig, 14, "gnn_clusters")

# A conserved model energy alone does not test the learned forces.
fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.4))
for field, label, colour, style in [
        ("md_e_true", "Reference energy on learned path", GREY, "-"),
        ("md_e_exact", "Reference energy on reference path", BLUE, "-"),
        ("md_e_model", "Model energy on learned path", RED, "--")]:
    e = R[field]
    left.plot(t, e - e.mean(), style, lw=1, color=colour, label=label)
left.set_yscale("symlog", linthresh=5e-5)
left.set_ylim(-0.01, 0.01)
left.set_xlabel("Time")
left.set_ylabel("Total energy minus time average")
left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.21), fontsize=8)
right.plot(t, R["md_dev"], color=BLUE, lw=1.4)
right.set_xlabel("Time")
right.set_ylabel("RMS position error per atom")
right.set_ylim(bottom=0)
for ax in (left, right):
    ax.set_xlim(0, t[-1])
save(fig, 14, "gnn_rollout")
