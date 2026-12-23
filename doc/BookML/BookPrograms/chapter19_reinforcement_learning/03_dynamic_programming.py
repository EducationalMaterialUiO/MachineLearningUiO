"""Chapter 19: listing 3, from the section on dynamic programming.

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

from gridworld import evaluate_policy_exact

def greedy(P, R, v, gamma=GAMMA):
    """The deterministic policy which is greedy with respect to v."""
    q = R + gamma * P @ v
    pi = np.zeros_like(R)
    pi[np.arange(len(v)), q.argmax(axis=1)] = 1.0
    return pi


def policy_iteration(P, R, gamma=GAMMA):
    """Evaluate exactly, improve greedily, repeat until stable."""
    pi = np.full(R.shape, 1.0 / R.shape[1])      # uniform random
    history = []
    while True:
        v = evaluate_policy_exact(P, R, pi, gamma)
        history.append(v)
        new_pi = greedy(P, R, v, gamma)
        if np.array_equal(new_pi, pi):
            return pi, v, history
        pi = new_pi

P, R = build_model()
pi_star, v_star, history = policy_iteration(P, R)
print(len(history), "policy evaluations")
