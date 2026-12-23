"""Figures for Sections "What can be proved about a physics-informed network?"
and "Beyond the basic physics-informed network" of Chapter 9.

Run ``pinn_extensions.py`` in ``BookPrograms/chapter09_differential_equations``
first: it writes ``pinn_extensions.npz``, which this script reads.  The two
short runs needed for panels (b) and (c) of the first figure (the residual
curves and the energy history) are repeated here with the same seeds.

    cd BookFigures && python3 ch09_extensions_figures.py     (about a minute)
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "BookPrograms",
                    "chapter09_differential_equations")
sys.path.insert(0, HERE)
sys.path.insert(0, PROG)
from common import plt, np, save
import pinn_extensions as P

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
R = np.load(os.path.join(PROG, "pinn_extensions.npz"))
XF = np.asarray(P.XF)

# ---------------------------------------------------------------- Figure 1
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))

ax = axs[0]
h = R["A_hist"]
ax.semilogy(h[:, 0], h[:, 2], "-", color=RED, lw=1.6,
            label=r"bound $\frac{1}{8}\max|r|+\max(|e_0|,|e_1|)$")
ax.semilogy(h[:, 0], h[:, 1], "-", color=BLUE, lw=1.6,
            label=r"true error $\max|\tilde g-g|$")
ax.set_xlabel("Adam step")
ax.set_title("(a) the a-posteriori bound during training", fontsize=10)
ax.legend(fontsize=8)

ax = axs[1]
for n_col, c in ((3, RED), (40, BLUE)):
    _, xc, r = P.error_bound(n_col=n_col, return_residual=True)
    ax.plot(XF, r, "-", color=c, lw=1.4,
            label=f"{n_col} collocation points")
    if n_col == 3:
        ax.plot(xc, np.zeros_like(xc), "o", color=c, ms=6)
ax.set_xlabel("$x$")
ax.set_ylabel(r"residual $r(x)=\tilde g''(x)+f(x)$")
ax.set_title("(b) what the loss does not see", fontsize=10)
ax.legend(fontsize=8)

ax = axs[2]
hist = []
P.ritz_vs_residual("ritz", "tanh", history=hist)
hist = np.array(hist)
ax.semilogy(hist[:, 0], np.abs(hist[:, 1]), "-", color=BLUE, lw=2.2,
            label=r"$E[g_t]-E[g]$")
ax.semilogy(hist[:, 0], hist[:, 2], "--", color=YEL, lw=1.4,
            label=r"$\frac{1}{2}\int(g_t'-g')^2\,dx$")
ax.set_xlabel("Adam step")
ax.set_title("(c) deep Ritz: excess energy = error", fontsize=10)
ax.legend(fontsize=8)
save(fig, 9, "pinn_theory")

# ---------------------------------------------------------------- Figure 2
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))

ax = axs[0]
ax.plot(XF, R["B_exact"], "-", color="k", lw=1.0, label="exact")
ax.plot(XF, R["B_plain_0"], "-", color=RED, lw=1.3, label="plain network")
ax.plot(XF, R["B_fourier_1"], "--", color=YEL, lw=1.3,
        label="Fourier features, $s=1$")
ax.set_xlabel("$x$")
ax.set_ylabel("$g(x)$")
ax.set_title("(a) a solution with two scales", fontsize=10)
ax.legend(fontsize=8)

ax = axs[1]
for s, c in ((1, BLUE), (5, GREEN), (20, RED)):
    ax.semilogy(XF, np.abs(R[f"B_fourier_{s}"] - R["B_exact"]) + 1e-12, "-",
                color=c, lw=1.0, label=f"$s={s}$")
ax.set_ylim(1e-7, 10)
ax.set_xlabel("$x$")
ax.set_ylabel("absolute error")
ax.set_title("(b) the scale of the features matters", fontsize=10)
ax.legend(fontsize=8, ncol=3)

ax = axs[2]
D = R["D_rows"]
ax.loglog(D[:, 0], D[:, 3], "s--", color=GREY, label="one Feynman-Kac sample")
ax.loglog(D[:, 0], D[:, 2], "o-", color=BLUE, label="trained network")
ax.set_ylim(1e-3, 5)
ax.set_xlabel("dimension $d$")
ax.set_ylabel("relative $L^2$ error")
ax.set_title("(c) the heat equation in $d$ dimensions", fontsize=10)
ax.legend(fontsize=8)
save(fig, 9, "pinn_extensions")
