"""Chapter 19: listing 2, from the section on the bellman equation as a linear system.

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

def evaluate_policy_exact(P, R, pi, gamma=GAMMA):
    """Solve the Bellman equation v = r_pi + gamma P_pi v."""
    r_pi = (pi * R).sum(axis=1)
    P_pi = np.einsum("sa,sat->st", pi, P)
    return np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)

P, R = build_model()
uniform = np.full(R.shape, 1.0 / R.shape[1])
print(evaluate_policy_exact(P, R, uniform))
