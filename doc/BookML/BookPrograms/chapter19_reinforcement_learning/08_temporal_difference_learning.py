"""Chapter 19: listing 8, from the section on temporal difference learning.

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

def mc_update(V, episode, alpha, gamma=1.0):
    """Every-visit Monte Carlo with a constant step size."""
    states, rewards, _ = episode
    g = 0.0
    for state, reward in zip(reversed(states), reversed(rewards)):
        g = reward + gamma * g
        V[state] += alpha * (g - V[state])


def td_update(V, episode, alpha, gamma=1.0):
    """TD(0): one update per transition, in the order of the episode.
    V of a terminal state is zero and is never changed."""
    states, rewards, last = episode
    successors = states[1:] + [last]
    for state, reward, successor in zip(states, rewards, successors):
        delta = reward + gamma * V[successor] - V[state]   # TD error
        V[state] += alpha * delta

episode = ([0, 1], [0., 1.], 2)
mc, td = np.zeros(3), np.zeros(3)
mc_update(mc, episode, 1.)
td_update(td, episode, 1.)
print(mc, td)
