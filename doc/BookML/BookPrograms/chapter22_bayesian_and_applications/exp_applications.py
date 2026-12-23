"""Experiments of Chapter 22 (applications): the functions which
run_chapter22.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch22_figures.py.
"""
import numpy as np
from rod import (X_ROD, DT, STEPS, U_MAX, TARGET, SENSORS, simulate, lqr_policy, fit_surrogate,
                 surrogate_policy, policy_search)
from sampling import (X_WELL, U, RELEVANT, WELLS, TRAJECTORIES, run_sampling, free_energy)
from offline import (dynamics, plan, policy_value, CLINICIAN, experiment_evaluation, experiment_offline)
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"


def experiment_rod(episodes=5, seed=0):
    """Episodes on the solver for the constant power, the reference, and
    the surrogate's feedback without and with the safety filter."""
    surrogate = fit_surrogate(episodes, seed)
    policies = {"hold": lambda t, y, u: 1.0, "reference": lqr_policy(),
                "surrogate": surrogate_policy(surrogate),
                "filter, margin 0": surrogate_policy(surrogate, True),
                "filter, margin 0.03": surrogate_policy(surrogate, True, 0.03)}
    runs = {}
    for name, policy in policies.items():
        cost, peak, history = simulate(policy, record=True)
        runs[name] = dict(cost=cost, peak=peak, power=np.array([h[1] for h in history]),
                          field=np.array([h[2] for h in history]))
    return surrogate, runs


def experiment_search(surrogate, seeds=range(5)):
    """Model-free search for a feedback gain, without a constraint, with a
    penalty, and with the safety filter.  Per variant: cost and peak of the
    mean gain after every update [seed, update], unsafe training episodes."""
    out = {}
    for name, kwargs in (("no constraint", {}), ("penalty", dict(penalty=10.0)),
                         ("filter", dict(model=surrogate, margin=0.05))):
        runs = [policy_search(seed=s, **kwargs) for s in seeds]
        out[name] = (np.array([r[1] for r in runs]), np.array([r[2] for r in runs]))
    return out


def experiment_sampling(seeds=range(50)):
    """Wells found after every trajectory (mean over the seeds), and the
    counts of the first run, for the four rules."""
    found, first = {}, {}
    for method in ("continue", "random", "counts", "relevant"):
        runs = [run_sampling(method, seed) for seed in seeds]
        found[method] = np.mean([r[2] for r in runs], axis=0)
        first[method] = runs[0][0]
    return found, first
