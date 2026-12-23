"""Figures for Sections 9.14-9.16 of Chapter 9: more dimensions and
geometries (pinn_multid), operator learning (operator_learning) and the
links to generative models (generative_links).

Run the three programs pinn_multid.py, operator_learning.py and
generative_links.py in BookPrograms/chapter09_differential_equations first:
each writes an .npz file that this script reads.  Nothing is recomputed here.

    cd BookFigures && python3 ch09_sciml_figures.py
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
PROG = os.path.join(HERE, "..", "BookPrograms",
                    "chapter09_differential_equations")
sys.path.insert(0, HERE)
from common import plt, np, save

BLUE, RED, YEL, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
load = lambda name: np.load(os.path.join(PROG, name + ".npz"))

# ------------------------------------------------------------ pinn_multid
R = load("pinn_multid")
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.8))

ax = axs[0]
A, F = R["A_pinn"], R["A_fd"]
ax.semilogy(A[:, 0], A[:, 2], "o-", color=BLUE, label="network, 5000 steps")
ax.semilogy(F[:, 0], F[:, 3], "s--", color=RED,
            label="finite differences, $h=1/50$")
ax.set_xticks([1, 2, 3, 5])
ax.set_xlabel("space dimension $d$")
ax.set_ylabel("relative error")
ax.set_ylim(2e-4, 1e-1)
for d_, n_, e_ in zip(F[:, 0], ("49", "2401", r"$1.2\times10^{5}$"), F[:, 3]):
    ax.annotate(n_, (d_, e_), textcoords="offset points", xytext=(6, -12),
                fontsize=8, color=RED)
ax.annotate("$2.8\\times10^{8}$ unknowns:\nnot run", (5, 3e-3), ha="center",
            fontsize=8, color=RED)
ax.set_title("(a) diffusion in $d$ dimensions", fontsize=10)
ax.legend(fontsize=8, loc="upper left")

ax = axs[1]
P, E = R["B_points"][:8000], R["B_err"][:8000]
sc = ax.scatter(P[:, 0], P[:, 1], c=E, s=3, cmap="viridis")
ax.set_aspect("equal")
ax.set_xlabel("$x$")
ax.set_ylabel("$y$")
ax.grid(False)
fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04, label="absolute error")
ax.set_title("(b) Poisson equation on an annulus", fontsize=10)

ax = axs[2]
x = R["C_x"]
for t, c in ((0.25, BLUE), (0.5, GREEN), (0.75, YEL), (1.0, RED)):
    ax.plot(x, R[f"C_pred_{t}"], "-", color=c, lw=1.5, label=f"$t={t}$")
    ax.plot(x, R[f"C_exact_{t}"], "--", color="k", lw=0.8)
ax.set_xlabel("$x$")
ax.set_ylabel("$g(x,t)$")
ax.set_title("(c) Burgers' equation", fontsize=10)
ax.legend(fontsize=8)
save(fig, 9, "pinn_multid")

# ------------------------------------------------------ operator_learning
R = load("operator_learning")
x = R["x"]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))
cols = (BLUE, GREEN, RED)
ax = axs[0]
for j, c in enumerate(cols):
    ax.plot(x, np.exp(R["G_test"][j]), "-", color=c, lw=1.4)
ax.set_xlabel("$x$")
ax.set_ylabel("$a(x)$")
ax.set_title("(a) three test coefficients", fontsize=10)
ax = axs[1]
for j, c in enumerate(cols):
    ax.plot(x, R["U_test"][j] / 8, "-", color=c, lw=2.2, alpha=0.45,
            label="exact" if j == 0 else None)
    ax.plot(x, R["don"][j] / 8, "--", color=c, lw=1.1,
            label="DeepONet" if j == 0 else None)
    ax.plot(x, R["fno"][j] / 8, ":", color="k", lw=1.1,
            label="Fourier neural operator" if j == 0 else None)
ax.set_xlabel("$x$")
ax.set_ylabel("$u(x)$")
ax.set_title("(b) solutions and predictions", fontsize=10)
ax.legend(fontsize=8)
ax = axs[2]
S = R["shift"]
ax.semilogy(S[:, 0], S[:, 1], "^-", color=GREY, label="POD + linear regression")
ax.semilogy(S[:, 0], S[:, 2], "o-", color=BLUE, label="DeepONet")
ax.semilogy(S[:, 0], S[:, 3], "s-", color=RED, label="Fourier neural operator")
ax.axvline(0.5, color=GREY, lw=0.8, ls=":")
ax.set_xlabel(r"amplitude $\sigma$ of the test coefficients")
ax.set_ylabel("relative test error")
ax.set_title("(c) outside the training distribution", fontsize=10)
ax.legend(fontsize=8)
save(fig, 9, "operator_learning")

# ------------------------------------------------------- generative_links
G = load("generative_links")
fig, axs = plt.subplots(1, 3, figsize=(13.5, 3.7))

ax = axs[0]
m, s = R["uq_mean"] / 8, R["uq_std"] / 8
ax.fill_between(x, m[0] - s[0], m[0] + s[0], color=BLUE, alpha=0.2,
                label="exact solver, mean $\\pm$ std")
ax.plot(x, m[0], "-", color=BLUE, lw=1.4)
ax.plot(x, m[1], "--", color=RED, lw=1.2, label="DeepONet, mean")
ax.plot(x, m[1] - s[1], ":", color=RED, lw=1.2, label="DeepONet, mean $\\pm$ std")
ax.plot(x, m[1] + s[1], ":", color=RED, lw=1.2)
ax.set_xlabel("$x$")
ax.set_ylabel("$u(x)$")
ax.set_title("(a) an uncertain coefficient", fontsize=10)
ax.legend(fontsize=7.5, loc="lower center")

ax = axs[1]
xg = (np.arange(32) + 0.5) / 32
sens = np.array([3, 9, 16, 22, 28])
ax.fill_between(xg, G["inv_m_exact"] - 2 * G["inv_std_exact"],
                G["inv_m_exact"] + 2 * G["inv_std_exact"], color=BLUE,
                alpha=0.2, label="exact posterior, $\\pm2$ std")
ax.plot(xg, G["inv_m_exact"], "-", color=BLUE, lw=1.4,
        label="exact posterior mean")
ax.plot(xg, G["inv_mu"], "--", color=RED, lw=1.2, label="network, mean")
ax.plot(xg, G["inv_mu"] - 2 * G["inv_std_net"], ":", color=RED, lw=1.2,
        label="network, $\\pm2$ std")
ax.plot(xg, G["inv_mu"] + 2 * G["inv_std_net"], ":", color=RED, lw=1.2)
ax.plot(xg, G["inv_u"], "-", color=GREY, lw=0.9, label="the field")
ax.plot(xg[sens], G["inv_y"], "ko", ms=5, label="observations")
ax.set_xlabel("$x$")
ax.set_title("(b) a field from five noisy observations", fontsize=10)
ax.legend(fontsize=7, ncol=2, loc="upper center")
lo, hi = ax.get_ylim()
ax.set_ylim(lo, hi + 0.45 * (hi - lo))

ax = axs[2]
k = np.arange(1, 9)
true = G["dm_spec_true"]
gen = G["dm_spec_gen"]
ax.loglog(k, true[:8], "k-", lw=1.2, label="exact variance $k^{-3}$")
ax.loglog(k, gen[:8], "o", color=BLUE, ms=6, label="generated, cosine modes")
ax.loglog(k, gen[8:], "s", color=RED, ms=4, label="generated, sine modes")
ax.set_xlabel("wave number $k$")
ax.set_ylabel("variance of the mode")
ax.set_title("(c) fields generated by the diffusion model", fontsize=10)
ax.legend(fontsize=8, loc="upper right")
ax.set_xticks([1, 2, 4, 8])
ax.set_xticks([], minor=True)
ax.set_xticklabels(["1", "2", "4", "8"])
ins = ax.inset_axes([0.06, 0.07, 0.38, 0.27])
for j, c in enumerate((BLUE, RED)):
    ins.plot(xg, G["dm_fields_gen"][j], "-", color=c, lw=1.0)
ins.set_xticks([])
ins.set_yticks([])
ins.grid(False)
save(fig, 9, "generative_links")
