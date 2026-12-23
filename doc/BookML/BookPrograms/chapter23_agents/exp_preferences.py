"""Experiments of Chapter 23 (preferences): the functions which
run_chapter23.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch23_figures.py.
"""
import numpy as np
from rlhf import BETAS, collect_preferences, experiment, fit_reward_model, fine_tune, make_language, pretrain, show
from scientist import DT, DEADLINE, SENSOR_NOISE, TOLERANCE, Scientist, plan_open_loop, replan, simulate
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"


def late_radius(candidate, damping, noise=0.0, seed=1):
    """The largest radius of any start from the deadline on."""
    return simulate(candidate, damping, noise, seed)[0][int(round(DEADLINE / DT)) - 1:].max()
