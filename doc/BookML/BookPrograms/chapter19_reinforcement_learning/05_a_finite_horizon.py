"""Chapter 19: listing 5, from the section on a finite horizon.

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

def backward_recursion(P, R, horizon):
    """Finite-horizon Bellman optimality equation with gamma = 1,

        Q_t(s, a) = R(s, a) + sum_s' P(s, a, s') V_{t+1}(s'),
        V_t(s) = max_a Q_t(s, a).

    Returns V [H+1, S] and the time-dependent greedy policy [H, S].
    """
    V = np.zeros((horizon + 1, R.shape[0]))
    policy = np.zeros((horizon, R.shape[0]), dtype=int)
    for t in range(horizon - 1, -1, -1):
        q = R + P @ V[t + 1]
        V[t], policy[t] = q.max(axis=1), q.argmax(axis=1)
    return V, policy

P_lake, R_lake, terminal = lake_model()
V_lake, moves = backward_recursion(P_lake, R_lake, 100)
print("Success probability", V_lake[0, 0])
