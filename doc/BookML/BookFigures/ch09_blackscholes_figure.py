"""Figure 9.6: the Black-Scholes equation by a physics-informed network.

Run blackscholes.py in BookPrograms/chapter09_differential_equations first;
it writes blackscholes.npz, which this script reads.  Nothing is recomputed.

    cd BookFigures && python3 ch09_blackscholes_figure.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import plt, np, save

R = np.load(os.path.join(HERE, "..", "BookPrograms",
                         "chapter09_differential_equations", "blackscholes.npz"))
K, T, r, sigma, S_max = R["params"]
n = 120
Sv, tv = np.linspace(0, S_max, n), np.linspace(0, T, n)
Pm, Em = R["pred"].reshape(n, n), R["exact"].reshape(n, n)

fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for t, col in [(0.0, "C0"), (0.5, "C1"), (0.95, "C2")]:
    j = int(t / T * (n - 1))
    axs[0].plot(Sv, Pm[:, j], col, lw=1.7, label=f"$t={t}$")
    axs[0].plot(Sv, Em[:, j], col, ls="--", lw=1.0)
axs[0].plot(Sv, np.maximum(Sv - K, 0), "k:", lw=1.0, label="payoff")
axs[0].axvline(K, color="gray", lw=0.7)
axs[0].set_xlabel("$S$"); axs[0].set_ylabel("$C(S,t)$")
axs[0].set_title("(a) network (solid) vs Black-Scholes (dashed)")
axs[0].legend(fontsize=8)

c = axs[1].contourf(Sv, tv, np.abs(Pm - Em).T, levels=20, cmap="cividis")
plt.colorbar(c, ax=axs[1]); axs[1].grid(False)
axs[1].plot([K], [T], "r*", ms=13)
axs[1].annotate("kink of the payoff\n$S=K$, $t=T$", xy=(K, T), xytext=(9.5, 0.62),
                color="white", fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color="white", lw=1.0))
axs[1].set_xlabel("$S$"); axs[1].set_ylabel("$t$")
axs[1].set_title("(b) absolute error")

axs[2].plot(R["S_delta"], R["delta"], "C0", lw=1.7,
            label=r"$\partial N/\partial S$, network")
axs[2].plot(R["S_delta"], R["delta_exact"], "k--", lw=1.2,
            label=r"$\Delta=N(d_1)$, exact")
axs[2].axhline(0, color="gray", lw=0.6); axs[2].axvline(K, color="gray", lw=0.7)
axs[2].set_xlabel("$S$"); axs[2].set_ylabel(r"$\Delta$")
axs[2].set_title(r"(c) the Greek $\Delta$, free by differentiation")
axs[2].legend(fontsize=8, loc="lower right")
save(fig, 9, "blackscholes")
