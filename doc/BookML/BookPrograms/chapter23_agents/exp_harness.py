"""Experiments of Chapter 23 (harness): the functions which
run_chapter23.py calls.  They return arrays and dictionaries; the
figures are drawn from these by BookFigures/ch23_figures.py.
"""
import numpy as np
from harness import VARIANTS, run_variant, show_episode
from architectures import DESIGNS, sweep
from team import SIZES, best_size, bound, run_team
BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
