"""Chapter 19: listing 1, from the section on the running example a controlled oscilla.

Extracted from doc/BookML/chapter19.tex.
"""

from pathlib import Path
import sys
import numpy as np

folder = "BookPrograms/chapter19_reinforcement_learning"
root = Path.cwd()
programs = next(base / folder
                for parent in (root, *root.parents)
                for base in (parent, parent / "BookML")
                if (base / folder / "verify_rl.py").is_file())
sys.path.insert(0, str(programs))
from oscillator import DT, DAMPING, HORIZON, FORCES
from oscillator import TEST_BANK_SEED, initial_bank
from gridworld import GAMMA, build_model
from frozenlake import lake_model
from dp_oscillator import Grid, linear_model, prefix_bound
from td_control import CliffWalk

def step(x, v, f):
    """One semi-implicit Euler step: returns (x_next, v_next, reward).

    Works for scalars and for arrays (many oscillators at once).
    """
    v_next = v + DT * (-x - DAMPING * v + f)
    x_next = x + DT * v_next
    reward = -DT * (x_next**2 + 0.1 * v_next**2 + 0.02 * f**2)
    return x_next, v_next, reward

print(step(1., 0., -2.))
