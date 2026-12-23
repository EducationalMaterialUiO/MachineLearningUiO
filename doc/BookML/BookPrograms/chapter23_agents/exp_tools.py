"""Experiments of Chapter 23 (tools): the functions which
run_chapter23.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch23_figures.py.
"""
import numpy as np
from toolcall import PRIORS, optimal, optimal_rule, direct, pipeline, every_tool, average, regions
from agentloop import OMEGA_GRID, CONTROLLERS, Lab, run_many
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"


def experiment_miscalibration(factors=(0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)):
    """Mean utility, accuracy, cost and calls of the optimal rule when the
    log-odds of the model are a factor k times the true ones."""
    return np.array(factors), np.array([average(optimal_rule, k) for k in factors])


def experiment_agents(devices=400):
    """Right answers, shots, calls and refused calls for the five
    controllers, with a data sheet which is right (Omega around 2.0) and
    one which is out of date (Omega around 2.5)."""
    return {center: [run_many(controller, center, devices=devices, **kwargs)
                     for _, controller, kwargs in CONTROLLERS] for center in (2.0, 2.5)}


def print_agents(results):
    for center, label in ((2.0, "The data sheet is right"), (2.5, "The data sheet is out of date")):
        print(f"{label}: right answers, shots, tool calls, refused calls")
        for (name, _, _), (s, n, c, refused) in zip(CONTROLLERS, results[center]):
            print(f"  {name:36s} {100 * s:5.1f}%   {n:6.1f}   {c:5.1f}   {refused:.2f}")
