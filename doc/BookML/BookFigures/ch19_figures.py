"""Figures for Chapter 19, reinforcement learning.

Run ``verify_rl.py`` in ``BookPrograms/chapter19_reinforcement_learning``
first: this script only plots the arrays it writes (``verify_results.npz``),
so that every number in a figure is the number quoted in the text.  Set the
environment variable CH19_RUN if the file is somewhere else.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = os.path.join(HERE, "..", "BookPrograms",
                        "chapter19_reinforcement_learning")
sys.path.insert(0, HERE)
sys.path.insert(0, PROGRAMS)
import matplotlib                                               # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle        # noqa: E402
from common import plt, np, save                                # noqa: E402
import gridworld as gw                                          # noqa: E402

RUN = os.environ.get("CH19_RUN", PROGRAMS)
T = np.load(os.path.join(RUN, "verify_results.npz"))

BLUE, RED, YELLOW, GREY, GREEN = ("#004488", "#BB5566", "#DDAA33", "#777777",
                                  "#228833")
FORCE_MAP = matplotlib.colors.ListedColormap([RED, "#f0f0f0", BLUE])
DT, HORIZON = 0.1, 80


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
# figure 1: the interaction loop
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(4.8, 2.5))
ax.set_xlim(-0.6, 10.6)
ax.set_ylim(0, 5)
ax.axis("off")
for (x, y, text, color) in ((3.3, 3.4, "agent\npolicy $\\pi(a\\mid s)$", BLUE),
                            (3.3, 0.4, "environment\n$p(s',r\\mid s,a)$", RED)):
    ax.add_patch(FancyBboxPatch((x, y), 3.4, 1.2, boxstyle="round,pad=0.08",
                                fc="white", ec=color, lw=1.6))
    ax.text(x + 1.7, y + 0.6, text, ha="center", va="center", fontsize=11)
ax.annotate("", xy=(6.85, 1.0), xytext=(6.85, 4.0),
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color="k",
                            connectionstyle="bar,fraction=-0.45"))
ax.annotate("", xy=(3.15, 4.0), xytext=(3.15, 1.0),
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color="k",
                            connectionstyle="bar,fraction=-0.45"))
ax.text(8.55, 2.5, "action $A_t$", ha="left", va="center", fontsize=11)
ax.text(1.45, 2.5, "state $S_{t+1}$\nreward $R_{t+1}$", ha="right",
        va="center", fontsize=11)
save(fig, 19, "rl_loop")


# ---------------------------------------------------------------------------
# figure 2: the grid world
# ---------------------------------------------------------------------------
def draw_grid(ax, values, title, arrows=None, path=None):
    shown = np.ma.masked_where(gw.GRID != 0, values.reshape(gw.GRID.shape))
    ax.imshow(shown, cmap="viridis", vmin=-0.75, vmax=1.0)
    ax.grid(False)
    names = list(gw.ACTIONS)
    for row in range(gw.N_ROWS):
        for col in range(gw.N_COLS):
            s = row * gw.N_COLS + col
            if (row, col) == gw.GOAL:
                ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fc=YELLOW))
                ax.text(col, row, "G", ha="center", va="center", weight="bold")
            elif gw.GRID[row, col] == -1:
                ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fc="0.25"))
            else:
                ax.text(col, row + (0.25 if arrows is not None else 0),
                        f"{values[s]:.2f}", ha="center", va="center",
                        fontsize=7.5, color="w" if values[s] < 0.45 else "k")
                if arrows is not None:
                    d_row, d_col = gw.ACTIONS[names[arrows[s]]]
                    ax.arrow(col - 0.18 * d_col, row - 0.12 - 0.18 * d_row,
                             0.3 * d_col, 0.3 * d_row, head_width=0.12,
                             color="w" if values[s] < 0.45 else "k", lw=0.8)
    if path is not None:
        ax.plot(path[:, 1], path[:, 0] - 0.33, color=RED, lw=1.5, alpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5),
                        gridspec_kw={"width_ratios": [1, 1, 1.15]})
draw_grid(axs[0], T["grid_v_random"], "(a) $v_\\pi$, uniform random policy")
draw_grid(axs[1], T["grid_v_star"], "(b) $v_*$ and an optimal policy",
          arrows=T["grid_pi"], path=T["grid_path"])
errors = T["grid_errors"]
vi_errors = np.abs(T["grid_vi"] - T["grid_v_star"]).max(axis=1)
axs[2].semilogy(errors, color=BLUE, label="policy evaluation, random policy")
k = np.arange(len(errors))
axs[2].semilogy(k, errors[100] * 0.9407**(k - 100.0), ":", color=GREY,
                label="slope $\\rho(\\gamma P_\\pi)=0.9407$")
axs[2].semilogy(np.arange(len(vi_errors)), np.maximum(vi_errors, 1e-17), "o-",
                ms=3, color=RED, label="value iteration")
axs[2].set_ylim(1e-11, 5)
axs[2].set_xlim(-5, 330)
axs[2].set_xlabel("sweep $k$")
axs[2].set_ylabel("$\\max_s|v_k(s)-v(s)|$")
axs[2].set_title("(c) convergence of the sweeps", fontsize=9)
axs[2].legend(fontsize=7.5)
save(fig, 19, "rl_gridworld")


# ---------------------------------------------------------------------------
# figure 3: the oscillator solved by dynamic programming
# ---------------------------------------------------------------------------
time = DT * np.arange(HORIZON + 1)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.3))
labels = ("no force, $G_0=-5.05$", "feedback, $G_0=-1.33$",
          "grid DP, $G_0=-1.13$")
for k, (label, color) in enumerate(zip(labels, (GREY, YELLOW, RED))):
    axs[0].plot(time, T["osc_trace_x"][k], color=color, label=label)
    if k > 0:
        axs[1].step(time[:-1], T["osc_trace_f"][k] + 0.08 * (k - 1.5),
                    color=color, where="post", lw=1)
axs[0].axhline(0, color="k", lw=0.4)
axs[0].set_xlabel("time $t\\,\\Delta t$")
axs[0].set_ylabel("position $x$")
axs[0].set_title("(a) one episode from $(1.2, 0.6)$", fontsize=9)
axs[0].legend(fontsize=7.5)
axs[1].set_xlabel("time $t\\,\\Delta t$")
axs[1].set_ylabel("force $f$")
axs[1].set_title("(b) the forces", fontsize=9)
force_map(axs[2], T["osc_axis"], T["osc_policy_t0"],
          "(c) grid DP force, 80 decisions left")
force_map(axs[3], T["osc_axis"], T["osc_policy_t78"],
          "(d) grid DP force, 2 decisions left")
axs[2].set_ylabel("velocity $v$")
axs[2].text(-2.3, -2.2, "$f=+2$", color="w", fontsize=8)
axs[2].text(1.2, 2.0, "$f=-2$", color="w", fontsize=8)
save(fig, 19, "rl_oscillator_dp")


# ---------------------------------------------------------------------------
# figure 4: Monte Carlo prediction
# ---------------------------------------------------------------------------
g, exact = T["mc_returns"], float(T["mc_exact"])
n = np.arange(1, len(g) + 1)
running = np.cumsum(g) / n
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
axs[0].hist(g, bins=60, color=BLUE, alpha=0.8)
axs[0].axvline(exact, color=RED, lw=1.5, label=f"$v_\\pi={exact:.2f}$")
axs[0].set_xlabel("return $G_0$ of one episode")
axs[0].set_ylabel("number of episodes")
axs[0].set_title("(a) 10 000 returns from $(1,0)$", fontsize=9)
axs[0].legend(fontsize=8)
axs[1].semilogx(n, running, color=BLUE, label="running mean")
band = g.std(ddof=1) / np.sqrt(n)
axs[1].fill_between(n, exact - band, exact + band, color=RED, alpha=0.2,
                    label="$v_\\pi\\pm\\sigma/\\sqrt{N}$")
axs[1].axhline(exact, color=RED, lw=1)
axs[1].set_ylim(exact - 2.5, exact + 2.5)
axs[1].set_xlabel("number of episodes $N$")
axs[1].set_ylabel("estimate of $v_\\pi(1,0)$")
axs[1].set_title("(b) the Monte Carlo estimate", fontsize=9)
axs[1].legend(fontsize=8)
save(fig, 19, "rl_montecarlo")


# ---------------------------------------------------------------------------
# figure 5: TD(0), Monte Carlo and n-step TD on the lake
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
episodes = np.arange(1, 2001)
for curve, name, color, ls in zip(
        T["td_curves"],
        ("Monte Carlo, $\\alpha=0.01$", "Monte Carlo, $\\alpha=0.05$",
         "TD(0), $\\alpha=0.02$", "TD(0), $\\alpha=0.1$"),
        (RED, RED, BLUE, BLUE), ("-", "--", "-", "--")):
    axs[0].loglog(episodes, curve, color=color, ls=ls, lw=1.2, label=name)
axs[0].set_xlabel("episodes")
axs[0].set_ylabel("RMS error of $V$ over the states")
axs[0].set_title("(a) learning curves, mean of 20 runs", fontsize=9)
axs[0].legend(fontsize=7.5)
for n_step, row, color in zip((1, 2, 4, 8, 1000), T["td_nstep"],
                              (BLUE, GREEN, YELLOW, GREY, RED)):
    axs[1].semilogx(T["td_alphas"], row, "o-", ms=3, color=color,
                    label="Monte Carlo" if n_step == 1000 else f"$n={n_step}$")
axs[1].set_xlabel("step size $\\alpha$")
axs[1].set_ylabel("mean RMS error, first 500 episodes")
axs[1].set_title("(b) $n$-step targets", fontsize=9)
axs[1].legend(fontsize=7.5)
save(fig, 19, "rl_tdprediction")


# ---------------------------------------------------------------------------
# figure 6: the cliff
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.2),
                        gridspec_kw={"width_ratios": [1, 1.25]})
axs[1].add_patch(Rectangle((0.5, 2.5), 10, 1, color="k"))
axs[1].text(5.5, 3, "the cliff", color="w", ha="center", va="center",
            fontsize=8)
axs[1].text(0, 3, "S", ha="center", va="center", weight="bold")
axs[1].text(11, 3, "G", ha="center", va="center", weight="bold")
for k, (label, color, total) in enumerate((("SARSA", BLUE, -17),
                                           ("Q-learning", RED, -13),
                                           ("Expected SARSA", GREEN, -15))):
    smooth = np.convolve(T["cliff_curves"][k], np.ones(10) / 10, mode="valid")
    axs[0].plot(np.arange(10, 501), smooth, color=color, lw=1.2, label=label)
    rows, cols = np.divmod(T["cliff_paths"][k], 12)
    axs[1].plot(cols + 0.08 * (k - 1), rows + 0.08 * (k - 1), "-o", ms=2.5,
                color=color, lw=1.5, label=f"{label}: {total}")
axs[0].set_ylim(-110, 0)
axs[0].set_xlabel("episode")
axs[0].set_ylabel("sum of rewards in the episode")
axs[0].set_title("(a) while learning (20 runs, smoothed)", fontsize=9)
axs[0].legend(fontsize=7.5, loc="lower right")
axs[1].set_xlim(-0.5, 11.5)
axs[1].set_ylim(3.5, -0.5)
axs[1].grid(False)
axs[1].set_xticks(np.arange(-0.5, 12), minor=True)
axs[1].set_yticks(np.arange(-0.5, 4), minor=True)
axs[1].grid(which="minor", color=GREY, lw=0.4)
axs[1].tick_params(which="both", length=0, labelbottom=False, labelleft=False)
axs[1].set_title("(b) greedy paths after 500 episodes", fontsize=9)
axs[1].legend(fontsize=7.5, loc="upper center", ncol=3,
              bbox_to_anchor=(0.5, -0.02))
save(fig, 19, "rl_cliff")


# ---------------------------------------------------------------------------
# figure 7: Q-learning with a table for the oscillator
# ---------------------------------------------------------------------------
def cell(x, v, n, L=2.5):
    i = np.clip(((x + L) / (2 * L) * n).astype(int), 0, n - 1)
    j = np.clip(((v + L) / (2 * L) * n).astype(int), 0, n - 1)
    return i, j


axis = T["osc_axis"]
X, Y = np.meshgrid(axis, axis, indexing="ij")
fig, axs = plt.subplots(1, 4, figsize=(13, 3.3))
for size, row, color in zip(T["tdosc_sizes"], T["tdosc_scores"],
                            (GREY, BLUE, GREEN, YELLOW)):
    axs[0].loglog(T["tdosc_marks"], -row, "o-", ms=3, color=color,
                  label=f"{size} x {size} cells")
axs[0].axhline(0.478, color="k", lw=0.8)
axs[0].text(1100, 0.435, "grid DP", fontsize=7)
axs[0].set_ylim(0.4, 6)
axs[0].set_xlabel("training episodes")
axs[0].set_ylabel("mean cost $-G_0$ on the test starts")
axs[0].set_title("(a) cost against data", fontsize=9)
axs[0].legend(fontsize=7)
for ax, key, size, tag in ((axs[1], "tdosc_q21", 21, "(b)"),
                           (axs[2], "tdosc_q81", 81, "(c)")):
    i, j = cell(X, Y, size)
    force_map(ax, axis, T[key][i, j],
              f"{tag} Q-learning, {size} x {size} cells")
force_map(axs[3], axis, T["osc_policy_t0"], "(d) dynamic programming")
axs[1].set_ylabel("velocity $v$")
save(fig, 19, "rl_tdoscillator")


# ---------------------------------------------------------------------------
# figure 8: the qubit
# ---------------------------------------------------------------------------
names = ["Monte Carlo, terminal reward", "Monte Carlo, shaped reward",
         "SARSA, shaped reward", "Q-learning, shaped reward",
         "Q-learning, terminal reward"]
colors = (RED, YELLOW, BLUE, GREEN, GREY)
open_loop = float(T["qubit_fixed"][1])
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.4),
                        gridspec_kw={"width_ratios": [1.2, 1]})
for name, curve, color in zip(names, T["qubit_curves"], colors):
    smooth = np.convolve(curve, np.ones(50) / 50, mode="valid")
    axs[0].plot(np.arange(50, 2501), smooth, color=color, lw=1.1, label=name)
axs[0].axhline(open_loop, color="k", lw=0.8, ls=":")
axs[0].set_xlabel("training episode")
axs[0].set_ylabel("final fidelity while learning")
axs[0].set_title("(a) learning curves (5 seeds, smoothed)", fontsize=9)
axs[0].legend(fontsize=7)
for k, (fidelities, color) in enumerate(zip(T["qubit_fidelities"], colors)):
    axs[1].barh(k, 1 - fidelities.mean(), color=color)
    axs[1].plot(1 - fidelities, np.full(len(fidelities), k), "k|", ms=6)
axs[1].barh(len(names), 1 - open_loop, color="k")
axs[1].set_yticks(range(len(names) + 1))
axs[1].set_yticklabels(names + ["six pulses $+x$, no learning"], fontsize=7.5)
axs[1].set_xscale("log")
axs[1].invert_yaxis()
axs[1].set_xlabel("infidelity $1-F$ of the greedy policy")
axs[1].set_title("(b) after 2500 episodes", fontsize=9)
save(fig, 19, "rl_qubit")
