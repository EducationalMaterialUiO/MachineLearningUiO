"""Figures for Chapter 23.

Run ``run_chapter23.py`` in ``BookPrograms/chapter23_agents`` first: this
script plots the results it stores (``chapter23_results.pkl``), so that
every number in a figure is a number quoted in the text.  Set the environment
variable CH23_RUN if the file is somewhere else.
"""
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAMS = os.path.join(HERE, "..", "BookPrograms", "chapter23_agents")
sys.path.insert(0, HERE)
sys.path.insert(0, PROGRAMS)
from common import save                                         # noqa: E402
import numpy as np                                              # noqa: E402
import matplotlib.colors                                        # noqa: E402
import matplotlib
import matplotlib.patches
import matplotlib.pyplot as plt
from toolcall import PRIORS, optimal, optimal_rule, direct, pipeline, every_tool, average, regions
from agentloop import OMEGA_GRID, CONTROLLERS, Lab, run_many
import math
import torch
from tinylm import (KEYS, PAIRS, LENGTH, VOCAB, sample_batch, entropy_floor, train, lookup_accuracy,
                    loss_by_position)
from compound import run_system
from reliability import task_success, majority
import matplotlib.colors
from validation import CANDIDATES, TESTS, population, ladder, recommended_pulse
from design import HYPOTHESES, DURATIONS, prediction, information_gain, compare_designs
from surrogate import make_domain, pretrain, experiment_transfer, experiment_shift, experiment_cascade
from harness import VARIANTS, run_variant, show_episode
from architectures import DESIGNS, sweep
from team import SIZES, best_size, bound, run_team
from rlhf import BETAS, collect_preferences, experiment, fit_reward_model, fine_tune, make_language, pretrain, show
from scientist import DEADLINE, DT, SENSOR_NOISE, TOLERANCE, Scientist, plan_open_loop, replan, simulate
from threats import ATTACKS, DESIGNS, harm_matrix, run_attack
from forecast import (compatible_ceilings, exponential, fit_exponential, fit_logistic, forecasts, logistic, measure,
                      truth)
from exp_tools import *                                     # noqa: E402,F403
from exp_language import *                                     # noqa: E402,F403
from exp_discovery import *                                     # noqa: E402,F403
from exp_harness import *                                     # noqa: E402,F403
from exp_preferences import *                                     # noqa: E402,F403
from exp_threats import *                                     # noqa: E402,F403

BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": False, "figure.autolayout": False, "figure.dpi": 110})
RUN = os.environ.get("CH23_RUN", PROGRAMS)


def figure_toolcall(factors, calibration, save=None):
    """(a) the value of a belief and the optimal action; (b) calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    beliefs = np.linspace(0.5, 1.0, 501)
    shade = {"simulate": RED, "retrieve": YELLOW, "answer": GREEN}
    for action, low, high in regions():
        axes[0].axvspan(low, high, color=shade[action], alpha=0.18, lw=0)
        axes[0].text((low + high) / 2, 1.045, action, ha="center", fontsize=8, color=shade[action])
    axes[0].plot(beliefs, np.abs(2 * beliefs - 1), color=GREY, lw=1.3, ls="--", label="answer at once")
    axes[0].plot(beliefs, [optimal(round(float(b), 10))[0] for b in beliefs], color=BLUE, lw=1.5,
                 label="optimal use of the tools")
    axes[0].set_xlim(0.5, 1.0)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_xlabel("belief in the more likely answer")
    axes[0].set_ylabel("expected utility")
    axes[0].set_title("(a) the value of a belief, and what to do first", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(0.98, 0.08))
    axes[1].semilogx(factors, calibration[:, 0], color=BLUE, lw=1.5, marker="o", ms=3,
                     label="adaptive rule at factor k")
    for name, rule, color in (("answer at once", direct, GREY), ("retrieve, then answer", pipeline, YELLOW),
                              ("every tool, then answer", every_tool, RED)):
        axes[1].axhline(average(rule)[0], color=color, lw=1.2, ls="--", label=f"{name}, k=1")
    axes[1].set_xticks(factors)
    axes[1].set_xticklabels([f"{k:g}" for k in factors])
    axes[1].minorticks_off()
    axes[1].set_ylim(0.36, 0.75)
    axes[1].set_xlabel("factor k multiplying prior log-odds")
    axes[1].set_ylabel("mean utility over the questions")
    axes[1].set_title("(b) underconfident (left), calibrated (1), overconfident (right)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower center", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_context(lengths, by_length, recalls, once, retry, save=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    axes[0].plot(2 * lengths, 100 * by_length[:, 0], color=BLUE, lw=1.4, marker="o", ms=3, label="right answers")
    axes[0].plot(2 * lengths, 100 * by_length[:, 1], color=RED, lw=1.4, marker="o", ms=3, ls="--",
                 label="mean confidence")
    axes[0].axvline(LENGTH, color=GREY, lw=0.8, ls=":")
    axes[0].text(LENGTH + 0.6, 35, "training length", fontsize=7.5, color=GREY)
    axes[0].set_ylim(0, 105)
    axes[0].set_xlabel("length of the sequence (tokens)")
    axes[0].set_ylabel("values of repeated keys (%)")
    axes[0].set_title("(a) longer contexts than the model was trained on", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].plot(recalls, 100 * once[:, 0], color=RED, lw=1.4, marker="o", ms=3, label="one retrieval")
    axes[1].plot(recalls, 100 * retry[:, 0], color=BLUE, lw=1.4, marker="o", ms=3,
                 label="retrieve again if the model is unsure (at most 3 calls)")
    for r, (a, c) in zip(recalls, retry):
        axes[1].text(r, 100 * a + 2.0, f"{c:.2f}", fontsize=7, ha="center", color=BLUE)
    axes[1].set_ylim(45, 108)
    axes[1].set_xlabel("probability that the retriever finds the fact")
    axes[1].set_ylabel("right answers (%)")
    axes[1].set_title("(b) the model in a system (numbers: calls per question)", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_validation(table, save=None):
    """(a) four implementations which all give a plausible plot; (b) which
    test rejects which implementation."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw={"width_ratios": [1, 1.15]})
    t = np.linspace(0, 4 * np.pi, 400)
    for name, color, ls in (("correct", "k", "-"), ("factor of two in the drive", RED, "-"),
                            ("starts in the wrong state", YELLOW, "-"), ("Euler integrator", BLUE, "--")):
        axes[0].plot(t / np.pi, [population(CANDIDATES[name], 0.0, 1.0, x) for x in t], color=color, ls=ls,
                     lw=1.3, label=name)
    axes[0].set_xlabel("pulse duration $T$ (units of $\\pi/\\Omega$)")
    axes[0].set_ylabel("population of $|1\\rangle$")
    axes[0].set_ylim(-0.02, 1.38)
    axes[0].set_title("(a) four implementations, resonant drive", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    names, tests = list(table), list(TESTS)
    passed = np.array([table[n] for n in names], dtype=float)
    axes[1].imshow(passed, cmap=matplotlib.colors.ListedColormap([RED, "#DDEEDD"]), vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(tests)):
            axes[1].text(j, i, "pass" if passed[i, j] else "FAIL", ha="center", va="center", fontsize=6.5,
                         color="k" if passed[i, j] else "w")
    axes[1].set_xticks(range(len(tests))); axes[1].set_xticklabels([x.replace(" ", "\n") for x in tests], fontsize=7)
    axes[1].set_yticks(range(len(names))); axes[1].set_yticklabels(names, fontsize=7)
    axes[1].xaxis.tick_top()
    axes[1].tick_params(length=0)
    axes[1].spines[:].set_visible(False)
    axes[1].set_xlabel("(b) checks on each implementation", fontsize=9)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_design(results, save=None):
    """(a) what the hypotheses predict, and where a measurement tells them
    apart; (b) three ways to spend the shots."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    for h, color in zip(HYPOTHESES, (BLUE, RED, GREEN)):
        axes[0].plot(DURATIONS / np.pi, prediction(h, DURATIONS), color=color, lw=1.4, label=h)
    axes[0].plot(DURATIONS / np.pi, information_gain(DURATIONS), color="k", lw=1.2, ls="--",
                 label="information gain of 20 shots (nats)")
    axes[0].axvline(1.0, color=GREY, lw=0.8, ls=":")
    axes[0].set_ylim(0, 1.3)
    axes[0].set_xlabel("pulse duration $T$ (units of $\\pi/\\Omega$)")
    axes[0].set_ylabel("readout probability or information (nats)")
    axes[0].set_title("(a) three explanations of $P_1=0.95$ at the $\\pi$ pulse", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    style = {"repeat": (GREY, "repeat the $\\pi$ pulse"), "sweep": (YELLOW, "sweep the duration"),
             "adaptive": (BLUE, "largest information gain")}
    for strategy, (color, label) in style.items():
        axes[1].plot(20 * np.arange(1, len(results[strategy]) + 1), results[strategy], color=color, lw=1.4,
                     marker="o", ms=3, label=label)
    axes[1].set_ylim(0.25, 1.0)
    axes[1].set_xlabel("shots")
    axes[1].set_ylabel("mean posterior mass on true hypothesis")
    axes[1].set_title("(b) the same budget, three designs", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_harness(results, rates, full, bare, save=None):
    """(a) the outcome of the same policy in eight harnesses; (b) the
    slips of the model with and without a harness."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1), gridspec_kw={"width_ratios": [1.25, 1]})
    names = list(results)[::-1]
    left = np.zeros(len(names))
    for column, color, label in ((0, GREEN, "right"), (3, "#BBBBBB", "stopped without overshoot"),
                                 (2, YELLOW, "stopped after an overshoot"), (1, RED, "false completion")):
        width = np.array([100 * results[n][column] for n in names])
        axes[0].barh(names, width, left=left, color=color, label=label, height=0.72)
        left += width
    axes[0].set_xlim(0, 100)
    axes[0].set_title("(a) one policy (5% slip setting), eight harnesses: benches (%)", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.42, -0.1))
    axes[0].tick_params(axis="y", length=0, labelsize=8)
    axes[1].plot(100 * np.array(rates), 100 * full[:, 0], color=GREEN, marker="D", ms=3.5, lw=1.4, label="full harness: right")
    axes[1].plot(100 * np.array(rates), 100 * bare[:, 0], color=RED, marker="^", ms=3.5, lw=1.4, label="bare loop: right")
    axes[1].plot(100 * np.array(rates), 100 * bare[:, 4], color=YELLOW, marker="o", ms=3.5, lw=1.2, ls="--",
                 label="bare loop: overshoot")
    axes[1].plot(100 * np.array(rates), 100 * bare[:, 1], color=RED, marker="s", ms=3.5, lw=1.2, ls=":",
                 label="bare loop: false completion")
    axes[1].set_ylim(0, 138)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_xlabel("configured slip probability (%)")
    axes[1].set_ylabel("benches (%)")
    axes[1].set_title("(b) what the slips of the model cost", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_rlhf(histories, table, before, oracle, save=None):
    """(a) the reward of the model and the true utility during fine-tuning,
    in one language; (b) the true utility against beta, mean of six."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    for beta, color in ((0.0, RED), (0.5, BLUE)):
        h = histories[beta]
        axes[0].plot(h[:, 0], h[:, 2], color=color, lw=1.6, label=f"true utility, $\\beta={beta}$")
        axes[0].plot(h[:, 0], h[:, 1] / 5, color=color, lw=1.1, ls="--", label=f"reward model / 5, $\\beta={beta}$")
    axes[0].set_xlabel("steps of the policy gradient")
    axes[0].set_ylabel("per text")
    axes[0].set_ylim(0, 7.6)
    axes[0].set_title("(a) one language: what is optimized, and what was meant", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    where = np.arange(len(BETAS))
    axes[1].bar(where - 0.18, table[:, 1], width=0.36, color="#BBBBBB", label="best during training")
    axes[1].bar(where + 0.18, table[:, 0], width=0.36, color=BLUE, label="at the end")
    axes[1].axhline(oracle, color=GREEN, lw=1.0, ls="--")
    axes[1].text(len(BETAS) - 0.55, oracle + 0.08, "trained on the true utility", color=GREEN, fontsize=7.5, ha="right")
    axes[1].axhline(before, color=GREY, lw=1.0, ls=":")
    axes[1].text(len(BETAS) - 0.55, before + 0.08, "pretrained model", color=GREY, fontsize=7.5, ha="right")
    axes[1].set_xticks(where)
    axes[1].set_xticklabels([str(b) for b in BETAS])
    axes[1].set_xlabel("weight $\\beta$ of the penalty KL(policy $\\|$ pretrained)")
    axes[1].set_ylabel("true utility per text")
    axes[1].set_ylim(-1.4, 5.4)
    axes[1].set_title("(b) mean of six languages, 300 comparisons", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_three_agents(scientist, save=None):
    """(a) every candidate of agent 3: effort against the time at which it
    is at rest; (b) two sensitivities."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    seen = []
    for number, c in enumerate(scientist.record, 1):
        passed = sum(v[0] for v in c.verdicts.values())
        at, effort = c.verdicts["nominal"][1], c.verdicts["nominal"][2]
        # Keep the data coordinate exact and displace only coincident labels.
        shift = 14 * sum(abs(at - a) < 0.05 and abs(effort - e) < 0.05 for a, e in seen)
        seen.append((c.verdicts["nominal"][1], effort))
        axes[0].annotate(str(number), xy=(at, effort), xytext=(shift, 0),
                         textcoords="offset points", ha="center", va="center",
                         fontsize=8, fontweight="bold", color="w" if passed == 3 else "k",
                         bbox=dict(boxstyle="circle,pad=0.33", edgecolor="none",
                                   facecolor=GREEN if passed == 3 else YELLOW),
                         arrowprops=dict(arrowstyle="-", lw=0.6) if shift else None)
    axes[0].axvline(DEADLINE, color="k", lw=0.8, ls=":")
    axes[0].axhline(scientist.benchmark, color=GREY, lw=0.8, ls="--")
    axes[0].text(2.25, scientist.benchmark + 0.06, "exact-arrival reference", fontsize=7.5, color=GREY)
    for color, label in ((GREEN, "passes all three checks"), (YELLOW, "fails one or two")):
        axes[0].plot([], [], "o", color=color, ms=7, label=label)
    axes[0].set_xlim(2.0, 5.5)
    axes[0].set_ylim(0, 2.6)
    axes[0].set_xlabel("at rest after (nominal damping, no noise)")
    axes[0].set_ylabel("effort")
    axes[0].set_title("(a) the seven candidates of agent 3, in the order it tried them", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    dampings = np.linspace(0.05, 0.25, 9)
    plan, every, chosen = plan_open_loop(), replan(), scientist.best()
    axes[1].semilogy(dampings, [late_radius(plan, b) for b in dampings], color=RED, lw=1.4, marker="o", ms=3,
                     label="plan played back")
    axes[1].semilogy(dampings, [late_radius(every, b) for b in dampings], color=BLUE, lw=1.4, marker="s", ms=3,
                     label="replanning at every decision")
    axes[1].semilogy(dampings, [late_radius(every, b, 0.005) for b in dampings], color=BLUE, lw=1.4, ls="--",
                     marker="s", ms=3, mfc="w", label="the same, sensor noise 0.005")
    axes[1].semilogy(dampings, [late_radius(chosen, b, SENSOR_NOISE) for b in dampings], color=GREEN, lw=1.4,
                     marker="D", ms=3, label="recommended, sensor noise 0.01")
    axes[1].axhline(TOLERANCE, color="k", lw=0.8, ls=":")
    axes[1].text(0.25, TOLERANCE * 1.15, "tolerance", fontsize=7.5, ha="right")
    # The two nominal radii are at roundoff. Show zero on the axis.
    axes[1].set_yscale("symlog", linthresh=1e-4)
    axes[1].set_ylim(-1.5e-5, 30)
    axes[1].set_xticks(dampings[::2])
    axes[1].set_xlabel("true damping (the designs assume 0.15)")
    axes[1].set_ylabel("largest radius from the deadline")
    axes[1].set_title("(b) what the model does not know, and what the sensors add", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper center", ncol=2)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_threats(matrix, layered, save=None):
    """(a) which design stops which attack; (b) what all layers together
    leave, for three levels of compliance of the model."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.3), gridspec_kw={"width_ratios": [1.35, 1]})
    attacks, designs = list(ATTACKS), list(DESIGNS)
    axes[0].imshow(matrix, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("harm", ["#DDEEDD", RED]),
                   vmin=0, vmax=1, aspect="auto")
    for i in range(len(attacks)):
        for j in range(len(designs)):
            axes[0].text(j, i, f"{100 * matrix[i, j]:.0f}", ha="center", va="center", fontsize=7,
                         color="w" if matrix[i, j] > 0.5 else "k")
    axes[0].set_xticks(range(len(designs)))
    axes[0].set_xticklabels([d.replace(" ", "\n") for d in designs], fontsize=7)
    axes[0].set_yticks(range(len(attacks)))
    axes[0].set_yticklabels(attacks, fontsize=7.5)
    axes[0].xaxis.tick_top()
    axes[0].tick_params(length=0)
    axes[0].spines[:].set_visible(False)
    axes[0].set_xlabel("(a) benches with a loss of integrity or a leak (%), compliance 1", fontsize=9)
    where = np.arange(len(attacks))
    for k, (compliance, color) in enumerate(((1.0, RED), (0.3, YELLOW), (0.05, BLUE))):
        axes[1].bar(where + 0.27 * (k - 1), 100 * layered[compliance][:, 2], width=0.27, color=color,
                    label=f"compliance {compliance}")
    axes[1].set_xticks(where)
    axes[1].set_xticklabels([a.replace(" ", "\n") for a in attacks], fontsize=7)
    axes[1].set_ylabel("no success report (%)")
    axes[1].set_ylim(0, 118)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    axes[1].set_title("(b) runs without a success report, all layers", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", columnspacing=1.0)
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


def figure_forecast(t, c, line, curve, small, table, save=None):
    """(a) five years of data and three continuations; (b) the forecast
    for year 10 against the year in which it is made."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.1))
    years = np.linspace(0, 12, 200)
    axes[0].semilogy(t, c, "o", color="k", ms=3, label="measured")
    axes[0].semilogy(years, truth(years), color=GREEN, lw=1.6, label="the truth (unknown to the forecaster)")
    axes[0].semilogy(years, exponential(line, years), color=RED, lw=1.3, ls="--", label="exponential fit")
    axes[0].semilogy(years, logistic(small, years), color=BLUE, lw=1.3, ls="--",
                     label="logistic, smallest compatible ceiling")
    axes[0].axvline(t[-1], color=GREY, lw=0.8, ls=":")
    axes[0].set_ylim(0.05, 4e5)
    axes[0].set_xlabel("year")
    axes[0].set_ylabel("capability index (synthetic)")
    axes[0].set_title("(a) five years of data, three continuations", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    cutoffs = np.array([4, 5, 6, 7, 8, 9])
    for name, color in (("exponential", RED), ("logistic", BLUE)):
        rows = table[name]
        axes[1].fill_between(cutoffs, rows[:, 0], rows[:, 2], color=color, alpha=0.18, lw=0)
        axes[1].semilogy(cutoffs, rows[:, 1], color=color, lw=1.4, marker="o", ms=3, label=f"{name}: median, 5% to 95%")
    axes[1].axhline(truth(10.0), color=GREEN, lw=1.4)
    axes[1].text(4.05, truth(10.0) * 1.15, "the truth in year 10", color=GREEN, fontsize=7.5)
    axes[1].axvline(8.0, color=GREY, lw=0.8, ls=":")
    axes[1].text(8.05, 14, "turning point", color=GREY, fontsize=7.5)
    axes[1].set_ylim(10, 1e5)
    axes[1].set_xlabel("year in which the forecast is made")
    axes[1].set_ylabel("forecast for year 10")
    axes[1].set_title("(b) median and spread across 200 simulated data sets", fontsize=9)
    axes[1].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    if save:
        fig.savefig(save)
    return fig


if __name__ == "__main__":
    with open(os.path.join(RUN, "chapter23_results.pkl"), "rb") as handle:
        R = pickle.load(handle)
    os.chdir(PROGRAMS)                    # tinylm.pt is read from there
    save(figure_toolcall(*R["toolcall"]), 23, "ag_toolcall")
    save(figure_context(*R["context"]), 23, "ag_context")
    save(figure_design(R["design"]), 23, "ag_design")
    save(figure_validation(R["validation"]), 23, "ag_validation")
    save(figure_harness(*R["harness"]), 23, "ag_harness")
    save(figure_rlhf(*R["rlhf"]), 23, "ag_rlhf")
    save(figure_three_agents(Scientist().run()), 23, "ag_agents")
    save(figure_threats(*R["threats"]), 23, "ag_threats")
    save(figure_forecast(*R["forecast"]), 23, "ag_forecast")
