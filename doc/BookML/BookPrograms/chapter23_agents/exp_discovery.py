"""Experiments of Chapter 23 (discovery): the functions which
run_chapter23.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch23_figures.py.
"""
import numpy as np
from validation import CANDIDATES, TESTS, population, ladder, recommended_pulse
from design import HYPOTHESES, DURATIONS, prediction, information_gain, compare_designs
from surrogate import make_domain, pretrain, experiment_transfer, experiment_shift, experiment_cascade
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
