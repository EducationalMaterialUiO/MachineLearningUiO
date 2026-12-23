"""Chapter 22: listing 2, from the section on the belief as state.

Extracted from doc/BookML/chapter22.tex.
"""

from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.stats import beta

folder = "BookPrograms/chapter22_bayesian_and_applications"
root = Path.cwd()
if "__file__" in globals():
    root = Path(__file__).resolve().parent
programs = next(base / folder for parent in (root, *root.parents)
                for base in (parent, parent / "BookML")
                if (base / folder / "bandits.py").is_file())
if str(programs) not in sys.path:
    sys.path.insert(0, str(programs))

def sense(belief, accuracy):
    """Probability that the sensor says "right", and the two beliefs after
    the reading (Bayes' rule)."""
    if not (0 <= belief <= 1 and 0 <= accuracy <= 1):
        raise ValueError("belief and accuracy must be probabilities")
    p_right = accuracy * belief + (1 - accuracy) * (1 - belief)
    p_left = (1 - accuracy) * belief + accuracy * (1 - belief)
    # The posterior on a zero-probability branch is immaterial to the value.
    after_right = accuracy * belief / p_right if p_right else belief
    after_left = (1 - accuracy) * belief / p_left if p_left else belief
    return p_right, after_right, after_left

@lru_cache(maxsize=None)
def solve_belief(belief, readings, accuracy=0.76, cost=0.08):
    """Value and best action for a belief with `readings` sensor readings
    still allowed: the Bellman equation on the belief."""
    if not (0 <= belief <= 1 and 0 <= accuracy <= 1):
        raise ValueError("belief and accuracy must be probabilities")
    if not isinstance(readings, (int, np.integer)) or readings < 0 or not 0 <= cost < np.inf:
        raise ValueError("require a nonnegative integer budget and a finite nonnegative cost")
    options = {"left": 1 - 2 * belief, "right": 2 * belief - 1}
    if readings > 0:
        p_right, b_right, b_left = sense(belief, accuracy)
        options["sense"] = (-cost
                            + p_right * solve_belief(b_right, readings - 1, accuracy, cost)[0]
                            + (1 - p_right) * solve_belief(b_left, readings - 1, accuracy, cost)[0])
    # Commit on a numerical tie, including when the losses are asymmetric.
    action = max(("left", "right"), key=options.get)
    if readings > 0 and options["sense"] > options[action] + 1e-14:
        action = "sense"
    return options[action], action

for k in range(4):
    print(k, solve_belief(0.5, k))
assert np.isclose(solve_belief(0.5, 1)[0], 0.44)
