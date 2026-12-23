"""Experiments of Chapter 22 (bandits): the functions which
run_chapter22.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch22_figures.py.
"""
import numpy as np
from scipy.stats import beta
from bandits import PROBS, posterior, summary, run_bandit, kl_bernoulli, lai_robbins
from calibration import TAUS, OMEGA_GRID, excitation, run_calibration
from psrl import (HORIZON, P_TRUE, R_TRUE, run_model_based, run_q_learning, model_error)
from frozenlake import backward_recursion
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
METHODS = {"greedy": GREY, "eps-greedy": YELLOW, "ucb1": GREEN, "bayes-ucb": RED,
           "thompson": BLUE}


def experiment_bandit(horizon=5000, runs=1000):
    """{method: (cumulative regret [runs, horizon], pulls and successes of
    every arm [runs, arms])}."""
    return {method: run_bandit(method, horizon=horizon, runs=runs) for method in METHODS}


def print_bandit(results):
    horizon = results["thompson"][0].shape[1]
    print(f"Mean number of pulls of the arms in {horizon} rounds:")
    for method in ("ucb1", "bayes-ucb", "thompson"):
        print(f"  {method:10s}" + "".join(f" {x:8.1f}" for x in results[method][1].mean(axis=0)))
    print("  ln T / KL " + "".join(f" {x:8.1f}" for x in
                                    np.log(horizon) / kl_bernoulli(PROBS[:4], PROBS[4])))
    for method in ("ucb1", "thompson"):
        m = results[method][0].mean(axis=0)
        slope = (m[-1] - m[horizon // 5 - 1]) / np.log(5)
        print(f"  {method}: growth of the regret per unit of ln T, last factor 5 in T: {slope:.1f}")
CALIBRATION = {"sweep, 20 shots each": ("sweep", {}, GREY),
               "Thompson, 17 arms": ("thompson", {}, YELLOW),
               "greedy, model": ("model-greedy", {}, RED),
               "Thompson, model": ("model", {}, BLUE)}


def experiment_calibration(shots=1000, runs=1000):
    return {name: run_calibration(method, shots, runs, **kw)
            for name, (method, kw, _) in CALIBRATION.items()}


def experiment_lake(episodes=1000, seeds=range(20)):
    """Success of every episode [seed, episode] for the three methods."""
    return {"posterior sampling": np.array([run_model_based("psrl", episodes, s)[0] for s in seeds]),
            "posterior mean": np.array([run_model_based("mean", episodes, s)[0] for s in seeds]),
            "Q-learning": np.array([run_q_learning(episodes, s) for s in seeds])}
