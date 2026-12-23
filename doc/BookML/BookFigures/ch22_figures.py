"""Figures for Chapter 22.

Run ``run_chapter22.py`` in ``BookPrograms/chapter22_bayesian_and_applications`` first: this
script plots the results it stores (``chapter22_results.pkl``), so that
every number in a figure is a number quoted in the text.  Set the environment
variable CH22_RUN if the file is somewhere else.
"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = os.path.join(HERE, "..", "BookPrograms", "chapter22_bayesian_and_applications")
sys.path.insert(0, HERE)
sys.path.insert(0, PROGRAMS)
from common import save                                         # noqa: E402
import numpy as np                                              # noqa: E402
import matplotlib.colors                                        # noqa: E402
import matplotlib.pyplot as plt
from scipy.stats import beta
from bandits import PROBS, posterior, summary, run_bandit, kl_bernoulli, lai_robbins
from calibration import TAUS, OMEGA_GRID, excitation, run_calibration
from psrl import (HORIZON, P_TRUE, R_TRUE, run_model_based, run_q_learning, model_error)
from frozenlake import backward_recursion
from concurrent.futures import ProcessPoolExecutor
import matplotlib
import torch
from oscillator import TEST_BANK_SEED, initial_bank
from dp_oscillator import Grid, optimal_values
from dqn import Config
from belief import solve_belief, sensing_region, bayes_optimal, greedy_value, simulated_regret
from corridor import GOAL, WALK_COST, run_method, known_return, threshold
from ensemble_dqn import EnsembleQ, train, evaluate_ensemble, calibration, outside_states
from circuits import breadth_first, q_learning, key
from pulses import (PLAIN, CORPSE, DELTA_MAX, gate_fidelity, infidelity, train_pulse, random_start,
                    direct_optimum, describe)
from qec import NOISE_LEVELS, run_decoder, train_decoder, table_row
from rod import (X_ROD, DT, STEPS, U_MAX, TARGET, SENSORS, simulate, lqr_policy, fit_surrogate,
                 surrogate_policy, policy_search)
from sampling import (X_WELL, U, RELEVANT, WELLS, TRAJECTORIES, run_sampling, free_energy)
from offline import (dynamics, plan, policy_value, CLINICIAN, experiment_evaluation, experiment_offline)
from exp_bandits import *                                     # noqa: E402,F403
from exp_beliefs import *                                     # noqa: E402,F403
from exp_quantum import *                                     # noqa: E402,F403
from exp_applications import *                                     # noqa: E402,F403

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "figure.autolayout": False, "figure.dpi": 110})
RUN = os.environ.get("CH22_RUN", PROGRAMS)


def figure_bandit(results, save=None):
    """(a) mean regret; (b) the regret of the single runs, sorted."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
    horizon = next(iter(results.values()))[0].shape[1]
    t = np.arange(1, horizon + 1)
    for method, color in METHODS.items():
        regret = results[method][0]
        axes[0].plot(t, regret.mean(axis=0), color=color, lw=1.4, label=method)
        axes[1].plot(np.linspace(0, 100, len(regret)), np.sort(regret[:, -1]), color=color,
                     lw=1.4, label=method)
    # Match the asymptotic slope at the Thompson endpoint, without
    # suggesting a finite-time lower bound or plotting negative losses.
    ref = results["thompson"][0][:, -1].mean() + lai_robbins() * np.log(t / horizon)
    show = ref >= 0
    axes[0].plot(t[show], ref[show], color="k", lw=0.8, ls=":",
                 label=r"$c\,\ln T$ + offset")
    axes[0].set_xscale("log"); axes[0].set_xlim(10, horizon)
    axes[0].set_xlabel("round $T$"); axes[0].set_ylabel("mean pseudo-regret")
    axes[0].set_title("(a) mean of the runs", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_yscale("symlog", linthresh=1)
    axes[1].set_xlabel("percentile within each method")
    axes[1].set_ylabel(f"pseudo-regret after {horizon} rounds")
    axes[1].set_title("(b) sorted losses (linear scale up to 1)", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_calibration(results, save=None):
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.1))
    tau = np.linspace(0.6, 2.6, 201)
    for omega, color in ((1.6, RED), (2.0, GREY), (2.4, BLUE)):
        axes[0].plot(tau, excitation(tau, [omega])[0], color=color, lw=1.3,
                     label=f"$\\Omega$ = {omega}")
        axes[0].plot(TAUS, excitation(TAUS, [omega])[0], "o", color=color, ms=2.5)
    axes[0].set_xlabel("pulse length $\\tau$"); axes[0].set_ylabel("probability of $|1\\rangle$")
    axes[0].set_title("(a) the arms", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    for name, (regret, spread) in results.items():
        color = CALIBRATION[name][2]
        axes[1].plot(np.arange(1, regret.shape[1] + 1), regret.mean(axis=0), color=color,
                     lw=1.4, label=name)
        if spread.any():
            axes[2].plot(np.arange(1, len(spread)), spread[1:], color=color, lw=1.4, label=name)
    axes[1].set_xlabel("shots"); axes[1].set_ylabel("mean excess failures (expected)")
    axes[1].set_title("(b) the cost of calibrating", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7)
    axes[2].set_xscale("log"); axes[2].set_yscale("log")
    axes[2].set_xlabel("completed shots"); axes[2].set_ylabel("mean posterior std of $\\Omega$")
    axes[2].set_title("(c) what is known about $\\Omega$", fontsize=9)
    axes[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_lake(results, save=None, window=50):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.2))
    best = backward_recursion(P_TRUE, R_TRUE, HORIZON)[0][0, 0]
    kernel = np.ones(window) / window
    for (name, success), color in zip(results.items(), (BLUE, RED, GREY)):
        smooth = np.convolve(success.mean(axis=0), kernel, mode="valid")
        axes[0].plot(np.arange(window, success.shape[1] + 1), smooth, color=color, lw=1.4,
                     label=name)
        regret = np.cumsum(best - success, axis=1)
        for row in regret:
            axes[1].plot(np.arange(1, len(row) + 1), row, color=color, lw=0.4, alpha=0.35)
        axes[1].plot(np.arange(1, success.shape[1] + 1), regret.mean(axis=0), color=color, lw=1.6, label=name)
    axes[0].axhline(best, color="k", lw=0.8, ls=":", label="known model")
    axes[0].set_xlabel("episode"); axes[0].set_ylabel(f"success rate, last {window} episodes")
    axes[0].set_title("(a) reaching the goal", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_xlabel("episode"); axes[1].set_ylabel("observed success shortfall")
    axes[1].set_title(f"(b) cumulative shortfall, {len(success)} seeds and mean", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_sensing(save=None):
    """(a) the value of a belief; (b) where reading the sensor is optimal."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    beliefs = np.linspace(0, 1, 401)
    for readings, color in ((0, GREY), (1, YELLOW), (2, RED), (3, BLUE)):
        value = [solve_belief(float(b), readings)[0] for b in beliefs]
        axes[0].plot(beliefs, value, color=color, lw=1.4, label=f"{readings} readings allowed")
    axes[0].set_xlabel("belief $b=P(H=\\mathrm{right})$")
    axes[0].set_ylabel("value of the belief")
    axes[0].set_title("(a) sensor correct with probability 0.76, cost 0.08", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    costs = np.linspace(0.005, 0.45, 60)
    for accuracy, color in ((0.65, YELLOW), (0.76, BLUE), (0.9, RED)):
        low, high = [], []
        for cost in costs:
            solve_belief.cache_clear()
            region = sensing_region(3, accuracy, float(cost), n=401)
            low.append(region[0] if region else np.nan)
            high.append(region[1] if region else np.nan)
        axes[1].fill_between(costs, low, high, color=color, alpha=0.25, lw=0)
        axes[1].plot(costs, low, color=color, lw=1.2, label=f"accuracy {accuracy}")
        axes[1].plot(costs, high, color=color, lw=1.2)
    solve_belief.cache_clear()
    axes[1].set_xlabel("cost of one reading")
    axes[1].set_ylabel("beliefs in which sensing is optimal")
    axes[1].set_title("(b) the sensing region, 3 readings allowed", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_ensemble(runs, save=None):
    """(a) belief, spread and result during training; (b) error against
    spread."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3))
    longest = max(r["batches"] for r in runs)
    group = [r for r in runs if r["explore"] == "sample" and r["batches"] == longest]
    for k, r in enumerate(group):
        rows = [row for row in r["history"] if "validation_return" in row]
        t = np.array([row["transitions"] for row in rows])
        got = np.array([row["validation_return"] for row in rows])
        said = np.array([row["validation_belief"] for row in rows])
        spread = np.array([row["validation_spread"] for row in rows])
        axes[0].plot(t, got, color=BLUE, lw=0.9, label="return of the greedy policy" if k == 0 else None)
        axes[0].plot(t, said, color=RED, lw=0.9, label="mean of the member maxima" if k == 0 else None)
        axes[0].fill_between(t, said - 2 * spread, said + 2 * spread, color=RED, alpha=0.15, lw=0,
                             label="$\\pm2$ spreads" if k == 0 else None)
    # Keep early failures as low as -13 visible on the same axes as later returns.
    axes[0].set_yscale("symlog", linthresh=1, linscale=2)
    axes[0].set_yticks([-10, -2, -1, -0.5, 0, 0.5], labels=["−10", "−2", "−1", "−0.5", "0", "0.5"])
    axes[0].axhline(0.0, color="k", lw=0.5, ls=":")
    axes[0].set_xlabel("transitions")
    axes[0].set_ylabel("mean over the validation starts")
    axes[0].set_title("(a) validation returns and estimates (linear for |y| ≤ 1)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    short = [r for r in runs if r["explore"] == "sample" and r["batches"] == 120][0]
    for r, marker, label in ((short, "o", "120 batches"), (group[0], "^", f"{longest} batches")):
        for where, color in (("inside", BLUE), ("outside", RED)):
            axes[1].scatter(r[where]["std"], np.abs(r[where]["error"]), s=5, color=color,
                            marker=marker, alpha=0.5 if marker == "o" else 0.9,
                            facecolors="none" if marker == "^" else color, linewidths=0.5,
                            label=f"{label}, {where} the training box")
    line = np.array([1e-3, 1.0])
    axes[1].plot(line, 2 * line, color="k", lw=0.8, ls=":", label="error = 2 spreads")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].autoscale(enable=True, axis='both')
    axes[1].set_xlabel("spread of the members")
    axes[1].set_ylabel("absolute error against grid DP")
    axes[1].set_title("(b) is the spread as large as the error?", fontsize=9)
    axes[1].legend(frameon=False, fontsize=6.5, loc="lower right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_pulses(pulses, curves, best=None, save=None):
    """(a) training from random starts; (b) infidelity against the detuning."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    final = np.array([infidelity(p) for p in pulses])
    updates = 10 * np.arange(curves.shape[1])
    for curve, value in zip(curves, final):
        axes[0].semilogy(updates, curve, color=BLUE if value < 0.005 else GREY,
                         lw=1.3 if value < 0.005 else 0.7)
    axes[0].axhline(infidelity(PLAIN), color=RED, lw=1.0, ls="--")
    axes[0].axhline(infidelity(CORPSE), color=GREEN, lw=1.0, ls="--")
    axes[0].text(updates[-1], infidelity(PLAIN) * 1.15, "plain pulse", color=RED, fontsize=7.5, ha="right")
    axes[0].text(updates[-1], infidelity(CORPSE) * 0.62, "CORPSE", color=GREEN, fontsize=7.5, ha="right")
    axes[0].set_xlabel("update (16 pulses each)")
    axes[0].set_ylabel("infidelity, averaged over detunings")
    axes[0].set_title(f"(a) policy gradient from {len(pulses)} random pulses", fontsize=9)
    delta = np.linspace(-0.45, 0.45, 181)
    learned = pulses[int(final.argmin())]
    curves_b = [("plain pulse", PLAIN, RED, "-"), ("CORPSE", CORPSE, GREEN, "-"),
                ("learned", learned, BLUE, "-")]
    if best is not None:
        curves_b.append(("direct search", best, GREY, "--"))
    for name, pulse, color, ls in curves_b:
        axes[1].semilogy(delta, 1 - gate_fidelity(pulse, delta)[0] + 1e-9, color=color, lw=1.4, ls=ls,
                         label=name)
    axes[1].axvspan(-DELTA_MAX, DELTA_MAX, color=GREY, alpha=0.1, lw=0)
    axes[1].set_ylim(1e-6, 3.0)
    axes[1].set_xlabel("detuning $\\delta$ (units of the Rabi frequency)")
    axes[1].set_ylabel("infidelity $1-F$")
    axes[1].set_title("(b) the gate at a given detuning (shaded: training range)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_qec(rounds, by_noise, by_rounds, save=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    style = {"none": (GREY, ":", "no correction"), "lookup": (RED, "-", "lookup, latest syndrome"),
             "repeat": (YELLOW, "-", "same syndrome twice"), "filter": (GREEN, "-", "Bayes filter (knows $p$, $q$)"),
             "learned": (BLUE, "-", "learned, last two syndromes")}
    for d, (color, ls, label) in style.items():
        axes[0].plot(NOISE_LEVELS, by_noise[d], color=color, ls=ls, lw=1.4, marker="o", ms=3, label=label)
        axes[1].plot(rounds, by_rounds[d], color=color, ls=ls, lw=1.4, marker="o", ms=3)
    axes[0].set_xlabel("probability $q$ of a wrong syndrome bit")
    axes[0].set_ylabel("logical failures after 30 rounds (%)")
    axes[0].set_title("(a) three-qubit code, flip probability $p=0.02$ per round", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_xlabel("rounds")
    axes[1].set_ylabel("logical failures (%)")
    axes[1].set_title("(b) $q=0.05$: failures against the number of rounds", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_safety(runs, search, save=None):
    """(a) the highest temperature in time; (b) search with the solver."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    time = DT * np.arange(1, STEPS + 1)
    for name, color, ls, label in (("reference", BLUE, "-", "clipped LQR, no temperature filter"),
                                   ("filter, margin 0", YELLOW, "-", "safety filter, margin 0"),
                                   ("filter, margin 0.03", GREEN, "-", "safety filter, margin 0.03")):
        axes[0].plot(time, runs[name]["field"].max(axis=1), color=color, ls=ls, lw=1.4, label=label)
    axes[0].axhline(U_MAX, color="k", lw=0.8, ls=":")
    axes[0].text(1.98, U_MAX + 0.006, "limit", fontsize=7.5, ha="right")
    axes[0].set_xlim(0, 2)
    axes[0].set_ylim(0, 1.3)
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("highest temperature in the rod")
    axes[0].set_title("(a) the limit, the filter, and its margin", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    episodes = 16 * np.arange(1, len(search["penalty"][0][0]) + 1)
    for name, color, label in (("no constraint", BLUE, "no constraint"), ("penalty", RED, "penalty on the peak"),
                               ("filter", GREEN, "safety filter, margin 0.05")):
        curves, unsafe = search[name]
        axes[1].plot(episodes, curves[:, :, 0].mean(axis=0), color=color, lw=1.4,
                     label=f"{label}: {unsafe.mean():.0f} violations per run")
    axes[1].axhline(runs["reference"]["cost"], color=GREY, lw=0.8, ls="--")
    axes[1].set_ylim(bottom=0.066)
    axes[1].set_xlabel("training episodes")
    axes[1].set_ylabel("cost of the current gain")
    axes[1].set_title("(b) search for a feedback gain", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_offline(evaluation, offline, save=None):
    """(a) three estimates of the same value; (b) offline learning."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    truth = plan(dynamics())[1]
    bins = np.linspace(0, 2, 61)
    for column, color, label in ((0, RED, "IS, fitted behavior"), (1, YELLOW, "normalized IS"),
                                 (2, BLUE, "fitted model")):
        axes[0].hist(np.clip(evaluation[:, column], 0, 2), bins=bins, color=color, alpha=0.6, label=label)
    axes[0].axvline(truth, color="k", lw=0.8, ls=":")
    axes[0].set_ylim(bottom=0)
    axes[0].set_xlabel("estimated value of the optimal policy (values above 2 at 2)")
    axes[0].set_ylabel("data sets (of 200)")
    axes[0].set_title("(a) 1000 records per run (dotted line shows true value)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    sizes = np.array(list(offline))
    rows = np.array([offline[n] for n in sizes])
    axes[1].semilogx(sizes, rows[:, 0], color=RED, lw=1.4, marker="o", ms=3, label="greedy: true value")
    axes[1].semilogx(sizes, rows[:, 1], color=RED, lw=1.0, ls="--", marker="o", ms=3, label="greedy, model estimate")
    axes[1].semilogx(sizes, rows[:, 2], color=BLUE, lw=1.4, marker="o", ms=3, label="pessimistic: true value")
    axes[1].axhline(truth, color="k", lw=0.8, ls=":")
    axes[1].axhline(policy_value(dynamics(), CLINICIAN), color=GREY, lw=0.8, ls="--")
    axes[1].text(sizes[-1], policy_value(dynamics(), CLINICIAN) + 0.006, "the clinicians", fontsize=7.5, ha="right", color=GREY)
    axes[1].text(sizes[-1], truth + 0.009, "optimal", fontsize=7.5, ha="right")
    axes[1].set_xlabel("patients in the records")
    axes[1].set_ylabel("probability of recovery")
    axes[1].set_title("(b) a new policy from the records", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def stored(results, name, compute):
    """A result of run_chapter22.py, or the same computation again if it
    was too large to be stored."""
    return results[name] if results.get(name) is not None else compute()


if __name__ == "__main__":
    with open(os.path.join(RUN, "chapter22_results.pkl"), "rb") as handle:
        R = pickle.load(handle)
    save(figure_bandit(stored(R, "bandit", experiment_bandit)), 22,
         "brl_bandit")
    save(figure_calibration(stored(R, "calibration",
                                   experiment_calibration)), 22,
         "brl_calibration")
    save(figure_lake(stored(R, "lake", experiment_lake)), 22, "brl_lake")
    save(figure_sensing(), 22, "brl_sensing")
    save(figure_ensemble(R["ensemble"]), 22, "brl_ensemble")
    pulses, curves = R["pulses"]
    try:
        best = direct_optimum()[0]
    except ImportError:
        best = None
    save(figure_pulses(pulses, curves, best), 22, "brl_pulses")
    save(figure_qec(*R["qec"]), 22, "brl_qec")
    save(figure_safety(*R["rod"]), 22, "brl_safety")
    save(figure_offline(*R["offline"]), 22, "brl_offline")
