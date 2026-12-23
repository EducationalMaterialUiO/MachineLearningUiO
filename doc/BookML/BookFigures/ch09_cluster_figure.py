"""Figure for the section "Molecular dynamics: a network as the solution,
or a network in the equation" of Chapter 9.

Run ``cluster_newton.py`` in ``BookPrograms/chapter09_differential_equations``
first: it writes ``cluster_newton.npz``, which this script reads.

    cd BookFigures && python3 ch09_cluster_figure.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "BookPrograms",
                    "chapter09_differential_equations")
sys.path.insert(0, HERE)
from common import plt, np, save

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
R = np.load(os.path.join(PROG, "cluster_newton.npz"))

fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.8))
ax = axs[0]
ax.semilogy(R["t_ref"], R["d_harm"], color=GREY, lw=1.2,
            label="harmonic approximation")
ax.semilogy(R["t_ff"], R["d_ff"], color=RED, lw=1.4,
            label="learned vs. Gupta forces (Ch. 14)")
ax.semilogy(R["ends"], R["d_net"], color=BLUE, lw=1.4, marker=".", ms=3,
            label="network as the solution")
ax.semilogy(R["t_verlet"], R["d_verlet"], color=GREEN, lw=1.4,
            label=r"Verlet, $\Delta t=0.01$")
ax.axhline(np.sqrt(2) * float(R["swing"]), color="k", lw=0.8, ls="--")
ax.set_xlabel("time $t$")
ax.set_ylabel("rms distance to the reference")
ax.set_title("(a) four ways to the trajectory", fontsize=10)
ax.legend(fontsize=7.5, loc="lower right")

ax = axs[1]
ax.semilogy(R["t_growth"], R["growth_1"], color=BLUE, lw=1.3,
            label="start of Chapter 14")
ax.semilogy(R["t_growth"], R["growth_2"], color=RED, lw=1.3,
            label="twice as far from the minimum")
ax.set_xlabel("time $t$")
ax.set_ylabel(r"distance of two runs, in units of $10^{-8}$")
ax.set_title("(b) growth of a perturbation", fontsize=10)
ax.legend(fontsize=8, loc="upper left")

ax = axs[2]
ax.plot(R["ends"], 1e4 * R["e_net"], color=BLUE, lw=1.4, marker=".", ms=3,
        label="network as the solution")
ax.plot(R["t_verlet"], 1e4 * R["e_verlet"], color=GREEN, lw=1.0,
        label=r"Verlet, $\Delta t=0.01$")
ax.set_xlabel("time $t$")
ax.set_ylabel(r"$10^{4}\times$ change of the total energy")
ax.set_title("(c) the conserved quantity", fontsize=10)
ax.legend(fontsize=8, loc="upper left")
save(fig, 9, "cluster_newton")
