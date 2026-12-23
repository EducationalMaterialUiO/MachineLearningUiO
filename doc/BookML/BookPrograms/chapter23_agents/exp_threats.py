"""Experiments of Chapter 23 (threats): the functions which
run_chapter23.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch23_figures.py.
"""
import numpy as np
from threats import ATTACKS, DESIGNS, harm_matrix, run_attack
from forecast import (compatible_ceilings, exponential, fit_exponential, fit_logistic, forecasts, logistic, measure,
                      truth)
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
