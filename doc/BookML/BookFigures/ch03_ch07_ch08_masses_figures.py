"""Figures for the nuclear-mass example of Sections 3.17, 7.16 and 8.18.

Run, in this order, nuclear_masses.py (BookPrograms/chapter03_linear_regression),
nuclear_trees.py (chapter07_trees_and_ensembles) and nuclear_network.py
(chapter08_neural_networks); this script reads the .npz files they write
next to themselves.  Figures whose input is missing are skipped.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import plt, np, save

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                 "BookPrograms")
MAGIC = (8, 20, 28, 50, 82, 126)
GREY = "0.72"


def load(folder, name):
    path = os.path.join(R, folder, name)
    return np.load(path) if os.path.exists(path) else None


def magic_lines(ax, n_max, z_max):
    for m in MAGIC:
        if m <= n_max:
            ax.axvline(m, color="0.4", lw=0.5, ls=":")
        if m <= z_max:
            ax.axhline(m, color="0.4", lw=0.5, ls=":")


d3 = load("chapter03_linear_regression", "nuclear_masses.npz")
d7 = load("chapter07_trees_and_ensembles", "nuclear_trees.npz")
d8 = load("chapter08_neural_networks", "nuclear_network.npz")

# ===========================================================================
# Chapter 3
# ===========================================================================
if d3 is not None:
    N, Z, BE = d3["N"], d3["Z"], d3["BE"]
    train, test, edge = d3["train"], d3["test"], d3["edge"]
    res = d3["residual"]

    # --- the chart of nuclides: the three sets, and the residuals ----------
    with plt.rc_context({"figure.autolayout": False}):
        fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.5))
        ax = axs[0]
        for rows, c, lab in ((train, GREY, "training"), (test, "C0", "test"),
                             (edge, "C3", "edge")):
            ax.scatter(N[rows], Z[rows], s=4.5, marker="s", color=c,
                       label=f"{lab} ({rows.sum()})", linewidths=0)
        magic_lines(ax, N.max(), Z.max())
        ax.legend(loc="upper left", markerscale=2.5)
        ax.set_title("the three sets of nuclei", fontsize=10)
        ax = axs[1]
        im = ax.scatter(N, Z, s=4.5, marker="s", c=res, cmap="seismic",
                        vmin=-10, vmax=10, linewidths=0)
        magic_lines(ax, N.max(), Z.max())
        ax.set_title("binding energy minus the liquid-drop fit", fontsize=10)
        for ax in axs:
            ax.set_xlabel("neutron number $N$")
            ax.set_ylabel("proton number $Z$")
            ax.grid(False)
        fig.subplots_adjust(left=0.06, right=0.90, bottom=0.12, top=0.92,
                            wspace=0.18)
        cax = fig.add_axes([0.915, 0.12, 0.014, 0.80])
        fig.colorbar(im, cax=cax, label="MeV", extend="both")
        save(fig, 3, "masses_chart")

    # --- residuals against N, and the weak directions of the dictionary ----
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
    ax = axs[0]
    ax.scatter(N, res, s=3, color="C0", alpha=0.5, linewidths=0)
    for m in MAGIC:
        ax.axvline(m, color="C3", lw=0.8, ls="--")
        ax.text(m + 1, 0.93 * res.max(), str(m), color="C3", fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("neutron number $N$")
    ax.set_ylabel("residual of the liquid-drop fit (MeV)")
    ax = axs[1]
    s, part = d3["singular"], d3["direction"]
    ax.loglog(s, part[:, 0], "o-", ms=4, color=GREY, label="training nuclei")
    ax.loglog(s, part[:, 1], "s", ms=4, color="C0", label="test nuclei")
    ax.loglog(s, part[:, 2], "^-", ms=4, color="C3", label="edge nuclei")
    ax.set_xlabel("singular value $\\sigma_i$ of the standardised design")
    ax.set_ylabel("rms contribution to the prediction (MeV)")
    ax.legend()
    save(fig, 3, "masses_directions")

    # --- validation, test and edge error against the penalty ---------------
    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0), sharey=True)
    for ax, m, title in ((axs[0], "ridge", "Ridge"), (axs[1], "lasso", "Lasso")):
        g, path = d3[f"grid_{m}"], d3[f"path_{m}"]
        ax.loglog(g, d3[f"cv_{m}"], "-", color="0.45", lw=1.2,
                  label="validation, random folds")
        ax.loglog(g, d3[f"peel_{m}"], "--", color="k", lw=1.2,
                  label="validation, peeled edge")
        ax.loglog(g, path[:, 1], "-", color="C0", label="test")
        ax.loglog(g, path[:, 2], "-", color="C3", label="edge")
        chosen = d3["chosen"][0 if m == "ridge" else 1]
        ax.axvline(chosen, color="k", lw=0.6, ls=":")
        ax.set_xlabel("penalty $\\lambda$")
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0.9, 40)
    ols_edge = np.sqrt(np.mean((BE - d3["predictions"][1])[edge] ** 2))
    axs[0].axhline(ols_edge, color="C3", lw=0.8, ls="-.")
    axs[0].text(2e-10, ols_edge * 1.08, "least squares, edge", color="C3",
                fontsize=8)
    axs[0].set_ylabel("rms error (MeV)")
    axs[1].legend()
    save(fig, 3, "masses_penalty")

# ===========================================================================
# Chapter 7
# ===========================================================================
if d3 is not None and d7 is not None:
    names7 = [str(n) for n in d7["names"]]
    pred7 = dict(zip(names7, d7["predictions"]))
    drop = pred7["liquid drop"]
    tin = Z == 50
    order = np.argsort(N[tin])
    n_sn = N[tin][order]

    fig, axs = plt.subplots(1, 2, figsize=(11.6, 4.0))
    ax = axs[0]
    truth = (BE - drop)[tin][order]
    for key, c, ls, lab in (
            ("random forest, BE", "C1", "-", "random forest on $BE$"),
            ("random forest, 7 features", "C2", "-",
             "random forest on the residual"),
            ("gradient boosting, 7 features", "C4", "-",
             "boosting on the residual")):
        ax.plot(n_sn, (pred7[key] - drop)[tin][order], ls, color=c, lw=1.3,
                label=lab)
    for rows, c, mk, lab in ((train, "0.35", "o", "training"),
                             (test, "C0", "s", "test"), (edge, "C3", "^", "edge")):
        sel = rows[tin][order]
        ax.plot(n_sn[sel], truth[sel], mk, color=c, ms=4.5, label=lab)
    ax.set_xlabel("neutron number $N$ of the tin isotopes ($Z=50$)")
    ax.set_ylabel("binding energy minus liquid drop (MeV)")
    ax.set_ylim(-4, 26)
    ax.legend(fontsize=8, ncol=2, loc="upper center")
    ax = axs[1]
    stage = d7["stage"]
    k = np.arange(1, len(stage) + 1)
    ax.loglog(k, stage[:, 0], color=GREY, label="training")
    ax.loglog(k, stage[:, 1], color="C0", label="test")
    ax.loglog(k, stage[:, 2], color="C3", label="edge")
    ax.set_xlabel("number of trees")
    ax.set_ylabel("rms error (MeV)")
    ax.set_title("gradient boosting on the residual", fontsize=10)
    ax.legend()
    save(fig, 7, "masses_trees")

# ===========================================================================
# Chapter 8
# ===========================================================================
if d3 is not None and d8 is not None:
    names8 = [str(n) for n in d8["names"]]
    rms = lambda p, rows: np.sqrt(np.mean((BE - p)[rows] ** 2))
    te = [rms(p, test) for p in d8["predictions"]]
    ed = [rms(p, edge) for p in d8["predictions"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    y = np.arange(len(names8))[::-1]
    ax.barh(y + 0.2, te, height=0.38, color="C0", label="test (interior)")
    ax.barh(y - 0.2, ed, height=0.38, color="C3", label="edge")
    ax.set_yticks(y)
    ax.set_yticklabels(names8, fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("rms error (MeV)")
    for g in (3.5, 6.5):
        ax.axhline(len(names8) - 1 - g, color="0.5", lw=0.6)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, 8, "masses_compare")

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    n = d8["tin_N"]
    net = d8["tin_network"]
    mean, sd = net.mean(axis=0), net.std(axis=0)
    ax.fill_between(n, mean - 2 * sd, mean + 2 * sd, color="C0", alpha=0.2,
                    linewidth=0)
    ax.plot(n, mean, color="C0", lw=1.4, label="network, mean and $\\pm2$ spreads")
    ax.plot(n, d8["tin_boosting"], color="C4", lw=1.2, label="gradient boosting")
    ax.plot(n, d8["tin_forest"], color="C2", lw=1.2, label="random forest")
    ax.plot(n, d8["tin_ridge"], color="C1", lw=1.2, label="Ridge, 19 terms")
    known, which = d8["tin_known"], d8["tin_set"]
    for code, c, mk, lab in ((1, "0.35", "o", "training"), (2, "C0", "s", "test"),
                             (3, "C3", "^", "edge")):
        sel = which == code
        ax.plot(n[sel], known[sel], mk, color=c, ms=4.5, label=lab)
    last = n[which > 0].max()
    ax.axvspan(last + 0.5, n.max(), color="0.9", zorder=0)
    ax.text(last + 2, 17, "no measurement", fontsize=8, color="0.3")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlim(n.min(), n.max())
    ax.set_ylim(-16, 20)
    ax.set_xlabel("neutron number $N$ of the tin isotopes ($Z=50$)")
    ax.set_ylabel("binding energy minus liquid drop (MeV)")
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    save(fig, 8, "masses_tin")
