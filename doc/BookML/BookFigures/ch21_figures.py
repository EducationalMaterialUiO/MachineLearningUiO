"""Figures for Chapter 21.

Run ``run_chapter21.py`` in ``BookPrograms/chapter21_deep_reinforcement_learning`` first: this
script plots the results it stores (``chapter21_results.pkl``), so that
the plotted training histories and reported results use the same runs.  Set the environment
variable CH21_RUN if the file is somewhere else.
"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = os.path.join(HERE, "..", "BookPrograms", "chapter21_deep_reinforcement_learning")
sys.path.insert(0, HERE)
sys.path.insert(0, PROGRAMS)
from common import save                                         # noqa: E402
import numpy as np                                              # noqa: E402
import matplotlib.colors                                        # noqa: E402
from concurrent.futures import ProcessPoolExecutor
import matplotlib
import matplotlib.pyplot as plt
import torch
from oscillator import HORIZON, TEST_BANK_SEED, initial_bank, evaluate
from oscillator import zero_policy, feedback_policy
from dp_oscillator import Grid, optimal_values, action_values, greedy_policy
from value_network import train_value
from dqn import Config, QNetwork, train, evaluate_q, observe
from oscillator import HORIZON, FORCES, TEST_BANK_SEED, step, initial_bank
from dp_oscillator import Grid, optimal_values, action_values, lqr
from linear_fa import FEATURES, limits, sgd_prediction, update_footprint
from divergence import two_state, baird, baird_sampled
from ppo import Config
from continuous_ppo import GaussianActorCritic, train_gaussian, evaluate_gaussian
from continuous_ppo import lqr_return, optimum_with_forces
from qubit_network import train_qubit, evaluate_pulses, pulse_network_policy
from qubit_network import no_pulse_policy, random_pulse_policy, myopic_policy
from exp_deep import *                                     # noqa: E402,F403
from exp_approximation import *                                     # noqa: E402,F403

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "figure.autolayout": False, "figure.dpi": 110})
RUN = os.environ.get("CH21_RUN", PROGRAMS)


def figure_value(errors, save=None):
    """The error of the value network against the amount of experience."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2), sharey=True)
    styles = {"Monte Carlo targets": (RED, "-"), "TD targets": (BLUE, "-"),
              "TD, copy every batch": (GREEN, "-"),
              "TD, copy every 5 batches": (GREEN, "--"),
              "Monte Carlo, 3 x step size": (RED, "-"), "TD, 3 x step size": (BLUE, "-")}
    for name, e in errors.items():
        ax = axes[1] if "3 x" in name else axes[0]
        color, ls = styles[name]
        transitions = 2560 * np.arange(e.shape[1])
        for row in e:
            ax.plot(transitions[1:], row[1:], color=color, ls=ls, lw=0.5, alpha=0.35)
        ax.plot(transitions[1:], e.mean(axis=0)[1:], color=color, ls=ls, lw=1.5,
                label=name.replace(", 3 x step size", " targets"))
    for ax, title in zip(axes, ("(a) step size $\\alpha=10^{-3}$",
                                "(b) step size $\\alpha=3\\times10^{-3}$")):
        ax.set_yscale("log")
        ax.set_xlabel("transitions")
        ax.set_title(title, fontsize=9)
        ax.legend(frameon=False, fontsize=7.5)
    axes[0].set_ylabel("RMS error of $\\hat v$ on the test states")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_dqn(results, refs, save=None):
    """Learning curves of DQN and of the target and replay variants."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
    for result in results["DQN"]:
        t, r = curve(result)
        axes[0].plot(t[1:], -r[1:], color=BLUE, lw=0.6, alpha=0.5)
    t = curve(results["DQN"][0])[0]
    mean = np.mean([curve(result)[1] for result in results["DQN"]], axis=0)
    axes[0].plot(t[1:], -mean[1:], color=BLUE, lw=1.6, label="DQN, mean of the seeds")
    for name, ls in (("no force", ":"), ("feedback", "--"), ("optimum", "-")):
        axes[0].axhline(-refs[name][0], color=GREY, ls=ls, lw=0.9, label=LABELS.get(name, name))
    axes[0].set_ylim(0.45, 3.2)
    axes[0].set_title("(a) deep Q-learning", fontsize=9)
    for name, color in (("DQN", BLUE), ("no target network", GREEN),
                        ("no replay buffer", YELLOW), ("neither", RED)):
        if name in results:
            mean = np.mean([curve(result)[1] for result in results[name]], axis=0)
            axes[1].plot(t[1:], -mean[1:], color=color, lw=1.3, label=LABELS.get(name, name))
    axes[1].axhline(-refs["optimum"][0], color=GREY, lw=0.9)
    axes[1].set_title("(b) target refresh and replay capacity", fontsize=9)
    for ax in axes:
        ax.set_yscale("log")
        ax.set_xlabel("transitions")
        ax.set_ylabel("mean cost $-G_0$, validation starts")
        ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_belief(results, refs, save=None, name="DQN, 600 batches"):
    """What the network says about its policy, and what the policy gets."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
    for k, result in enumerate(results[name]):
        t, got = curve(result)
        _, said = curve(result, "validation_belief")
        axes[0].plot(t[1:], got[1:], color=BLUE, lw=0.9,
                     label="return of the greedy policy" if k == 0 else None)
        axes[0].plot(t[1:], said, color=RED, lw=0.9,
                     label="$\\max_a\\hat q(S_0,a)$ of the network" if k == 0 else None)
    axes[0].axhline(refs["optimum"][0], color=GREY, lw=0.9, label="grid DP")
    axes[0].axhline(0.0, color="k", lw=0.5, ls=":")
    axes[0].set_ylim(-1.2, 0.2)
    axes[0].set_xlabel("transitions")
    axes[0].set_ylabel("mean over the validation starts")
    axes[0].set_title("(a) belief and result", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    # (b) the greedy action of the network at t = 0, and the grid DP boundaries
    model = QNetwork()
    model.load_state_dict(results[name][0]["weights"])
    xs, vs = np.linspace(-1.8, 1.8, 181), np.linspace(-1.8, 1.8, 181)
    X, V = np.meshgrid(xs, vs)
    with torch.no_grad():
        action = model(observe(X.ravel().astype(np.float32), V.ravel().astype(np.float32),
                               0)).argmax(1).numpy().reshape(X.shape)
    grid = Grid()
    values = optimal_values(grid)
    best = action_values(grid, values[1], X, V).argmax(-1)
    cmap = matplotlib.colors.ListedColormap([BLUE, "#EEEEEE", RED])
    axes[1].pcolormesh(X, V, action, cmap=cmap, vmin=0, vmax=2, shading="auto", rasterized=True)
    axes[1].contour(X, V, best, levels=[0.5, 1.5], colors="k", linewidths=0.9)
    axes[1].set_xlabel("position $x$")
    axes[1].set_ylabel("velocity $v$")
    axes[1].set_title("(b) greedy force at $t=0$: blue $-2$, grey 0, red $+2$", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_linear(table, save=None, episodes=(100, 1000, 4000)):
    """(a) the limits for the three feature maps; (b) learning with a step
    size for the radial basis functions."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    for name, color in (("table", YELLOW), ("rbf", GREEN), ("quadratic", BLUE)):
        rows = table[name]
        axes[0].plot(episodes, [e["mc"] for e in rows], "o-", color=color, ms=3, lw=1.2,
                     label=f"{name}, $d$ = {rows[0]['d']}")
        axes[0].plot(episodes, [e["td"] for e in rows], "s--", color=color, ms=3, lw=1.2)
        axes[0].plot(episodes, [e["best"] for e in rows], ":", color=color, lw=1.0)
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlim(80, 30000)
    axes[0].set_xlabel("episodes in the data set")
    axes[0].set_ylabel("RMS error on the test states")
    axes[0].set_title("(a) fits: Monte Carlo (solid), TD fixed point (dashed), oracle fit (dotted)",
                      fontsize=8)
    axes[0].legend(frameon=False, fontsize=7.5, loc="center right")
    episodes_axis = 50 * np.arange(41)
    for label, target, alpha, decay, color, ls in (
            ("Monte Carlo, $\\alpha=0.03$", "mc", 0.03, None, RED, "-"),
            ("Monte Carlo, decreasing $\\alpha$", "mc", 0.1, 50, RED, "--"),
            ("TD(0), $\\alpha=0.1$", "td", 0.1, None, BLUE, "-"),
            ("TD(0), decreasing $\\alpha$", "td", 0.5, 50, BLUE, "--")):
        e = sgd_prediction("rbf", target, alpha, decay)
        axes[1].plot(episodes_axis[1:], e[1:], color=color, ls=ls, lw=1.1, label=label)
        print(f"  rbf, {label.replace('$', '').replace(chr(92) + 'alpha', 'alpha'):32s}"
              f" after 500, 1000, 2000 episodes: {e[10]:.3f} {e[20]:.3f} {e[40]:.3f}")
    e2000 = limits("rbf", 2000)
    for key, color in (("mc", RED), ("td", BLUE)):
        axes[1].axhline(e2000[key], color=color, lw=0.7, ls=":")
    print(f"  rbf, limits for the same 2000 episodes: Monte Carlo {e2000['mc']:.3f},"
          f" TD fixed point {e2000['td']:.3f}, best fit {e2000['best']:.3f}")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("episodes")
    axes[1].set_title("(b) one update per transition (dotted: the limits)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_divergence(save=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.0))
    for gamma, color in ((0.4, GREEN), (0.5, GREY), (0.9, RED)):
        axes[0].plot(two_state(gamma), color=color, lw=1.3, label=f"$\\gamma$ = {gamma}")
    axes[0].plot(two_state(0.9, on_policy=True), color=BLUE, lw=1.3, ls="--",
                 label="$\\gamma$ = 0.9, both states updated")
    axes[0].set_yscale("log"); axes[0].set_ylim(1e-10, 1e2)
    axes[0].set_xlabel("iterations (one or two updates)"); axes[0].set_ylabel("weight $w$")
    axes[0].set_title("(a) two states, one weight", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    h = baird()
    for k in range(8):
        axes[1].plot(h[:, k], color=RED if k < 6 else (YELLOW if k == 6 else BLUE), lw=1.0,
                     label={0: "$w_1,\\dots,w_6$", 6: "$w_7$", 7: "$w_8$"}.get(k))
    axes[1].plot(baird(distribution="target")[:, 6], color=GREY, lw=1.0, ls="--",
                 label="$w_7$, data from the target policy")
    axes[1].set_xlabel("steps"); axes[1].set_ylabel("weights")
    axes[1].set_title("(b) Baird's counterexample, expected updates", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_continuous(runs, refs, save=None, start=(1.2, 0.6)):
    """(a) learning curves; (b) the force along one episode."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    curves = []
    for run in runs:
        rows = [row for row in run["history"] if "validation_return" in row]
        t = np.array([row["transitions"] for row in rows])
        r = np.array([row["validation_return"] for row in rows])
        axes[0].plot(t[1:], -r[1:], color=BLUE, lw=0.6, alpha=0.5)
        curves.append(r)
    axes[0].plot(t[1:], -np.mean(curves, axis=0)[1:], color=BLUE, lw=1.6,
                 label="PPO, clipped mean")
    finest = max(k for k in refs if isinstance(k, int))
    for key, label, ls in ((3, "grid DP with three forces", "--"),
                           (finest, f"grid DP with {finest} forces", "-"),
                           ("LQR, any force", "LQR without a bound on the force", ":")):
        axes[0].axhline(-refs[key][1], color=GREY, ls=ls, lw=0.9, label=label)
    axes[0].set_xscale("log"); axes[0].set_ylim(0.40, 0.75)
    axes[0].set_xlabel("transitions")
    axes[0].set_ylabel("mean cost $-G_0$, validation starts")
    axes[0].set_title("(a) training with a continuous force", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    # (b) one episode from the same start with three controllers
    model = GaussianActorCritic()
    model.load_state_dict(runs[0]["weights"])
    bank = np.array([start], dtype=np.float32)
    trace = evaluate_gaussian(model, bank, trace=True)
    time = 0.1 * np.arange(HORIZON)
    grid = Grid()
    V = optimal_values(grid)
    gains, _ = lqr()
    x3, v3, xl, vl, f3, fl = start[0], start[1], start[0], start[1], [], []
    for t in range(HORIZON):
        f3.append(FORCES[action_values(grid, V[t + 1], np.array([x3]), np.array([v3])).argmax()])
        x3, v3, _ = step(x3, v3, f3[-1])
        fl.append(float(np.clip(-(gains[t, 0] * xl + gains[t, 1] * vl), -2, 2)))
        xl, vl, _ = step(xl, vl, fl[-1])
    axes[1].step(time, f3, where="post", color=GREY, lw=0.9, label="grid DP with three forces")
    axes[1].step(time, fl, where="post", color=RED, lw=1.2, label="LQR, clipped")
    axes[1].step(time, trace["f"][:, 0], where="post", color=BLUE, lw=1.2,
                 label="PPO, clipped mean")
    axes[1].set_xlim(0, 5)
    axes[1].set_xlabel("time"); axes[1].set_ylabel("force $f$")
    axes[1].set_title(f"(b) the force from the start $(x,v)=({start[0]},{start[1]})$",
                      fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_qubit(runs, save=None):
    """(a) infidelity during training; (b) infidelity against the polar
    angle of the target."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    myopic = evaluate_pulses(myopic_policy)
    smooth = lambda a: np.convolve(a, np.ones(10) / 10, mode="valid")
    for mode, color in (("shaped", BLUE), ("terminal", RED)):
        group = [r for r in runs if r["mode"] == mode and r["updates"] <= 300]
        for r in group:
            axes[0].plot(256 * np.arange(10, len(r["training"]) + 1), 1 - smooth(r["training"]),
                         color=color, lw=0.5, alpha=0.4)
        mean = np.mean([r["training"] for r in group], axis=0)
        axes[0].plot(256 * np.arange(10, len(mean) + 1), 1 - smooth(mean), color=color, lw=1.5,
                     label=f"PPO, {mode} reward")
    for r in runs:
        if r["updates"] > 300:
            axes[0].plot(256 * np.arange(10, len(r["training"]) + 1), 1 - smooth(r["training"]),
                         color=BLUE, lw=1.0, ls="--", label=f"PPO, shaped, {r['updates']} batches")
    axes[0].axhline(myopic["infidelity"], color=GREY, lw=0.9, label="one step ahead (with the model)")
    axes[0].set_xscale("log"); axes[0].set_yscale("log")
    axes[0].set_xlabel("training episodes")
    axes[0].set_ylabel("infidelity $1-F$ of the sampled policy")
    axes[0].set_title("(a) training", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    edges = np.linspace(0, np.pi, 13)
    centers = 0.5 * (edges[1:] + edges[:-1])
    best = max((r for r in runs if r["mode"] == "shaped"), key=lambda r: r["updates"])
    for name, e, color in (("one step ahead", myopic, GREY),
                           (f"PPO, shaped, {best['updates']} batches", best, BLUE)):
        theta = np.arccos(np.clip(e["targets"][:, 2], -1, 1))
        which = np.digitize(theta, edges[1:-1])
        axes[1].plot(np.degrees(centers), [1 - e["all"][which == k].mean() for k in range(12)],
                     "o-", ms=3, color=color, lw=1.2, label=name)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("polar angle of the target (degrees); the start is at 0")
    axes[1].set_ylabel("infidelity $1-F$")
    axes[1].set_title("(b) where on the sphere", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    with open(os.path.join(RUN, "chapter21_results.pkl"), "rb") as handle:
        R = pickle.load(handle)
    save(figure_value(R["value"]), 21, "drl_value")
    save(figure_dqn(R["dqn"], R["refs"]), 21, "drl_dqn")
    save(figure_belief(R["dqn"], R["refs"]), 21, "drl_belief")
    save(figure_linear(R["limits"]), 21, "drl_linear")
    save(figure_divergence(), 21, "drl_divergence")
    save(figure_continuous(R["continuous"], R["continuous_refs"]), 21,
         "drl_continuous")
    save(figure_qubit(R["qubit"]), 21, "drl_qubit")
