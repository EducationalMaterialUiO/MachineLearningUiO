"""Chapter 19: listing 7, from the section on a bound from linear control theory.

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

def lqr(horizon=HORIZON):
    """The linear-quadratic regulator: the optimum if any real force
    were allowed.  Returns the gains K[t] (f_t = -K[t] @ s_t) and P_0,
    with the optimal return -(s^T P_0 s)."""
    A, B, W = linear_model()
    P, gains = np.zeros((2, 2)), []
    for t in range(horizon):             # backwards from t = H - 1
        M = DT * W + P
        K = (B @ M @ A) / (0.02 * DT + B @ M @ B)
        P = A.T @ M @ A - np.outer(K, B @ M @ A)
        gains.append(K)
    return np.array(gains[::-1]), P

bank = initial_bank(256, TEST_BANK_SEED)
bounds = [prefix_bound(bank, m).mean() for m in (0, 1, 4, 8)]
assert np.all(np.diff(bounds) <= 0)
print(np.round(bounds, 5))
