"""Figures for Chapter 20, policy gradient methods.

Run ``run_ppo.py`` in ``BookPrograms/chapter20_policy_gradients`` first: this
script only plots the arrays it writes (``ppo_results.npz``), so that every
number in a figure is the number quoted in the text.  Set the environment
variable CH20_RUN if the file is somewhere else.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = os.path.join(HERE, "..", "BookPrograms",
                        "chapter20_policy_gradients")
sys.path.insert(0, HERE)
import matplotlib                                               # noqa: E402
from matplotlib.patches import Rectangle                        # noqa: E402
from common import plt, np, save                                # noqa: E402

RUN = os.environ.get("CH20_RUN", PROGRAMS)
N = np.load(os.path.join(RUN, "ppo_results.npz"))

BLUE, RED, YELLOW, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                                  "#228833")
FORCE_MAP = matplotlib.colors.ListedColormap([RED, "#f0f0f0", BLUE])


def start_box(ax):
    """The region in which episodes start."""
    ax.add_patch(Rectangle((-1.5, -1), 3, 2, fill=False, ec="k", ls="--",
                           lw=0.8))


def force_map(ax, axis, actions, title):
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    ax.pcolormesh(X, Y, actions, cmap=FORCE_MAP, vmin=0, vmax=2,
                  shading="auto", rasterized=True)
    ax.grid(False)
    start_box(ax)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("position $x$")


# ---------------------------------------------------------------------------
# figure 1: the clipped objective
# ---------------------------------------------------------------------------
rho = np.linspace(0.3, 1.7, 301)
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.2))
for ax, advantage, tag in zip(axs, (1.0, -1.0), ("(a)", "(b)")):
    ax.plot(rho, rho * advantage, "--", color=GREY,
            label="$\\rho\\,\\tilde A$ (not clipped)")
    ax.plot(rho, np.minimum(rho * advantage,
                            np.clip(rho, 0.8, 1.2) * advantage),
            color=BLUE, lw=2, label="clipped term")
    for edge in (0.8, 1.2):
        ax.axvline(edge, color=GREY, lw=0.6, ls=":")
    ax.plot(1, advantage, "o", color=RED, ms=5)
    ax.set_title(f"{tag} advantage $\\tilde A={advantage:+.0f}$", fontsize=9)
    ax.set_xlabel("probability ratio $\\rho$")
    ax.set_ylabel("contribution to the objective")
    ax.legend(fontsize=7.5)
save(fig, 20, "pg_clipping")


# ---------------------------------------------------------------------------
# figure 2: three ways to use the same episodes, and the long runs
# ---------------------------------------------------------------------------
refs = dict(zip(("no force", "feedback", "grid DP", "LQR bound"),
                -N["validation_refs"]))
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.5))
for key, name, color in (("reinforce", "REINFORCE", GREY),
                         ("with_baseline", "with baseline", YELLOW),
                         ("ppo", "PPO", BLUE)):
    x = N[f"transitions_{key}"] / 1000
    for curve in N[f"curve_{key}"]:
        axs[0].plot(x, curve, color=color, lw=0.6, alpha=0.6)
    axs[0].plot(x, N[f"curve_{key}"].mean(axis=0), color=color, lw=2,
                label=name)
for name, ls in (("no force", ":"), ("feedback", "--"), ("grid DP", "-")):
    axs[0].axhline(refs[name], color="k", lw=0.8, ls=ls)
    axs[0].text(309, refs[name] * 1.05, name, fontsize=7, ha="right")
axs[0].set_yscale("log")
axs[0].set_xlabel("training transitions (thousands)")
axs[0].set_ylabel("mean cost $-G_0$, validation starts")
axs[0].set_title("(a) 120 batches, three seeds each", fontsize=9)
axs[0].legend(fontsize=8)
x = N["transitions_ppo_600"] / 1000
for curve, color in zip(N["curve_ppo_600"], (BLUE, GREEN, RED)):
    axs[1].plot(x, curve, color=color, lw=1)
axs[1].axvline(120 * 2.56, color=GREY, lw=0.8, ls=":")
axs[1].text(120 * 2.56 + 15, 3.0, "120 batches", fontsize=7, color=GREY)
for name, ls in (("no force", ":"), ("feedback", "--"), ("grid DP", "-"),
                 ("LQR bound", "-.")):
    axs[1].axhline(refs[name], color="k", lw=0.8, ls=ls)
    axs[1].text(1530, refs[name] * 1.04, name, fontsize=7, ha="right")
axs[1].set_yscale("log")
axs[1].set_ylim(0.35, 8)
axs[1].set_xlabel("training transitions (thousands)")
axs[1].set_title("(b) PPO, 600 batches, three seeds", fontsize=9)
save(fig, 20, "pg_methods")


# ---------------------------------------------------------------------------
# figure 3: inside one PPO run
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(13, 3.0))
batch = np.arange(1, len(N["diag_entropy"]) + 1)
for ax, key, label in zip(axs, ("entropy", "kl", "clip_fraction", "value_mse"),
                          ("(a) entropy of the policy",
                           "(b) KL divergence from the old policy",
                           "(c) fraction of ratios outside $[0.8,1.2]$",
                           "(d) critic: mean squared error")):
    ax.plot(batch, N[f"diag_{key}"], color=BLUE, lw=1)
    ax.set_title(label, fontsize=9)
    ax.set_xlabel("batch")
axs[0].axhline(np.log(3), color=GREY, ls=":", lw=1)
axs[1].axhline(0.02, color=RED, ls=":", lw=1)
axs[3].set_yscale("log")
save(fig, 20, "pg_diagnostics")


# ---------------------------------------------------------------------------
# figure 4: the policy of the network in every state
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 4, figsize=(13, 3.3))
force_map(axs[0], N["map_axis"], N["map_short"], "(a) PPO, 120 batches")
force_map(axs[1], N["map_axis"], N["map_long"], "(b) PPO, 600 batches")
force_map(axs[2], N["map_axis"], N["map_dp"], "(c) dynamic programming")
X, Y = np.meshgrid(N["map_axis"], N["map_axis"], indexing="ij")
im = axs[3].pcolormesh(X, Y, N["map_long_max"], cmap="viridis", vmin=1 / 3,
                       vmax=1, shading="auto", rasterized=True)
axs[3].grid(False)
start_box(axs[3])
axs[3].set_title("(d) PPO, 600 batches: largest probability", fontsize=9)
axs[3].set_xlabel("position $x$")
fig.colorbar(im, ax=axs[3], pad=0.02)
axs[0].set_ylabel("velocity $v$")
save(fig, 20, "pg_policymaps")


# ---------------------------------------------------------------------------
# figure 5: the generalized advantage estimate
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
for lam, scores in zip(N["gae_lams"], N["gae_scores"]):
    axs[0].semilogy(np.full_like(scores, lam), -scores, "o", ms=4, color=BLUE)
# The archived run predates test_refs. Read its test row, not the
# validation reference, since the two banks have different starts.
if "test_refs" in N:
    grid_cost = -N["test_refs"][2]
else:
    with open(os.path.join(RUN, "ppo.txt")) as log:
        grid_cost = -next(float(row.split()[-1]) for row in log
                          if row.strip().startswith(("grid DP", "optimum")))
axs[0].axhline(grid_cost, color="k", lw=0.8)
axs[0].text(0.25, grid_cost * 1.04, "grid DP", fontsize=7, va="bottom")
axs[0].set_xlabel("$\\lambda$")
axs[0].set_ylabel("mean cost on the test starts")
axs[0].set_title("(a) after 120 batches, three seeds", fontsize=9)
x = N["transitions_ppo"] / 1000
for lam, curve, color in zip(N["gae_lams"][1:], N["gae_curves"][1:],
                             (GREY, YELLOW, GREEN, BLUE, RED)):
    axs[1].semilogy(x, curve, color=color, lw=1.2, label=f"$\\lambda={lam}$")
axs[1].set_xlabel("training transitions (thousands)")
axs[1].set_ylabel("mean cost, validation starts")
axs[1].set_title("(b) learning curves, mean of three seeds", fontsize=9)
axs[1].legend(fontsize=7.5)
save(fig, 20, "pg_gae")
