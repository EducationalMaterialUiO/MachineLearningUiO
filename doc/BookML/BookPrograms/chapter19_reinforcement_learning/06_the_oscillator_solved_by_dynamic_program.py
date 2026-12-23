"""Chapter 19: listing 6, from the section on the oscillator solved by dynamic program.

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

from oscillator import step

def action_values(grid, V_next, x, v):
    """Q_t(s, a) = r(s, a) + V_{t+1}(s') for the three forces at the
    points (x, v); V_{t+1} is interpolated on the grid."""
    q = []
    for f in FORCES:
        x1, v1, r = step(x, v, f)
        q.append(r + grid.interpolate(V_next, x1, v1))
    return np.stack(q, axis=-1)


def optimal_values(grid, horizon=HORIZON):
    """Backward recursion of the Bellman optimality equation.

    Returns V of shape [H+1, n, n]; V[t] is the best return obtainable
    from decision t on, and V[H] = 0.
    """
    V = np.zeros((horizon + 1, grid.n, grid.n))
    for t in range(horizon - 1, -1, -1):
        q = action_values(grid, V[t + 1], grid.X, grid.V)
        V[t] = q.max(axis=-1)
    return V

small = optimal_values(Grid(41), horizon=8)
assert small.shape == (9, 41, 41)
print("Value at rest at the origin", small[0, 20, 20])
