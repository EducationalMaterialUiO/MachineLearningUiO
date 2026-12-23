"""Chapter 19: listing 4, from the section on dynamic programming.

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

def value_iteration(P, R, gamma=GAMMA, tol=1e-6):
    """Iterate v(s) <- max_a [R(s,a) + gamma sum_s' P(s,a,s') v(s')]
    from v = 0 until the largest change is below tol."""
    v, history = np.zeros(R.shape[0]), []
    while True:
        history.append(v)
        v_new = (R + gamma * P @ v).max(axis=1)
        if np.abs(v_new - v).max() < tol:
            return v_new, history + [v_new]
        v = v_new

P, R = build_model()
v, values = value_iteration(P, R)
residual = np.max(np.abs((R + GAMMA * P @ v).max(axis=1) - v))
print(len(values) - 1, "sweeps, residual", residual)
assert residual < 1e-6
