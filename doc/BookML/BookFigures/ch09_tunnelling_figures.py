"""Figures for the section "An extended example: quantum tunnelling" of
Chapter 9.

Run ``tunnelling.py`` in ``BookPrograms/chapter09_differential_equations``
first: it writes ``tunnelling.npz``, which this script reads.

    cd BookFigures && python3 ch09_tunnelling_figures.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "BookPrograms",
                    "chapter09_differential_equations")
sys.path.insert(0, HERE)
from common import plt, np, save

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
A, B, V0, K0 = 4.0, 5.0, 20.0, 5.0
R = np.load(os.path.join(PROG, "tunnelling.npz"))
x, t = R["x"], R["t"]
sys.path.insert(0, PROG)
from tunnelling import RESULTS
row = RESULTS.index

# ------------------------------------------------- Figure 1: the problem
fig, axs = plt.subplots(1, 2, figsize=(11.6, 3.9))
ax = axs[0]
for d, tt, c in zip(R["density_ref"], (0.0, 0.3, 0.6, 1.0),
                    (GREY, YEL, RED, BLUE)):
    ax.plot(x, d, color=c, lw=1.4, label=f"$t={tt:.1f}$")
ax.axvspan(A, B, color="0.85", zorder=0)
ax.set_xlabel("$x$")
ax.set_ylabel(r"$|\psi(x,t)|^{2}$")
ax.set_title("(a) the reference solution", fontsize=10)
ax.legend(fontsize=8, ncol=2, loc="upper right")
inset = ax.inset_axes([0.60, 0.25, 0.38, 0.36])
inset.plot(x, R["density_ref"][3], color=BLUE, lw=1.2)
inset.set_xlim(B, 10)
inset.set_ylim(0, 0.03)
inset.set_title("$t=1$, beyond the barrier", fontsize=8)
inset.tick_params(labelsize=7)

ax = axs[1]
k, w, T = R["k"], R["weight"], R["T"]
ax.plot(k, w / w.max(), color=GREY, lw=1.4,
        label=r"$|\phi(k)|^{2}$ of the packet")
ax.plot(k, w * T / (w * T).max(), color=RED, lw=1.4,
        label=r"$|\phi(k)|^{2}\,T(k)$, transmitted")
ax.axvline(np.sqrt(2 * V0), color="k", lw=0.8, ls=":")
ax.text(np.sqrt(2 * V0) - 1.45, 0.55, r"$k^{2}/2=V_0$", fontsize=8)
ax.set_xlim(1, 11)
ax.set_xlabel("momentum $k$")
ax.set_ylabel("scaled to unit maximum")
ax2 = ax.twinx()
ax2.semilogy(k, T, color=BLUE, lw=1.2, ls="--")
ax2.set_ylim(1e-6, 2)
ax2.set_ylabel("$T(k)$ (dashed)", color=BLUE)
ax2.spines["right"].set_visible(True)
ax2.grid(False)
ax.set_title("(b) which momenta get through", fontsize=10)
ax.legend(loc="upper left", fontsize=8)
save(fig, 9, "tunnelling_problem")

# ------------------------------------------------- Figure 2: the networks
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.9))
slab = row("physics inputs, ten networks")
one = row("physics inputs, one network")
data = row("fit, physics, n=4000, t<=1.0")
half = row("fit, physics, n=4000, t<=0.5")

ax = axs[0]
ax.plot(x, np.abs(R["final_ref"])**2, color="k", lw=1.6, label="reference")
ax.plot(x, np.abs(R["finals"][slab])**2, "--", color=RED, lw=1.4,
        label="PINN, ten networks")
ax.plot(x, np.abs(R["finals"][one])**2, ":", color=BLUE, lw=1.4,
        label="PINN, one network")
ax.plot(x, np.abs(R["finals"][data])**2, "-.", color=GREEN, lw=1.2,
        label="fitted to 4000 values")
ax.axvspan(A, B, color="0.85", zorder=0)
ax.set_xlabel("$x$")
ax.set_ylabel(r"$|\psi(x,1)|^{2}$")
ax.set_title("(a) the density at $t=1$", fontsize=10)
ax.legend(fontsize=8)

ax = axs[1]
ax.plot(t, R["p_ref"], color="k", lw=1.6, label="reference")
ax.plot(t, R["p"][slab], "--", color=RED, lw=1.4, label="PINN, ten networks")
ax.plot(t, R["p"][one], ":", color=BLUE, lw=1.4, label="PINN, one network")
ax.plot(t, R["p"][data], "-.", color=GREEN, lw=1.2,
        label="fitted to 4000 values")
ax.plot(t, R["p"][half], "-", color=YEL, lw=1.2,
        label=r"fitted, values with $t\leq0.5$")
ax.set_ylim(-0.005, 0.12)
ax.set_xlabel("$t$")
ax.set_ylabel(r"$P(x>b)$")
ax.set_title("(b) probability beyond the barrier", fontsize=10)
ax.legend(fontsize=8, loc="upper left")

ax = axs[2]
ends = R["ends"]
ax.semilogy(t[1:], R["errors"][slab][1:], color=RED, lw=1.6,
            label="true error, ten networks")
ax.semilogy(ends, R["jumps"] + R["integral"], "o-", color="k", ms=3.5,
            lw=1.2, label="bound, no reference needed")
ax.semilogy(ends, R["jumps"], "s:", color=GREY, ms=3, lw=1.0,
            label="initial error and jumps")
ax.semilogy(t[1:], R["errors"][one][1:], ":", color=BLUE, lw=1.4,
            label="true error, one network")
ax.semilogy(t[1:], R["errors"][data][1:], "-.", color=GREEN, lw=1.2,
            label="true error, fitted")
ax.set_xlabel("$t$")
ax.set_ylabel(r"$\|\psi_\theta(t)-\psi(t)\|$")
ax.set_title("(c) the error in time", fontsize=10)
ax.set_ylim(6e-5, 0.4)
ax.legend(fontsize=7.5, loc="lower right", ncol=2)
save(fig, 9, "tunnelling_networks")
