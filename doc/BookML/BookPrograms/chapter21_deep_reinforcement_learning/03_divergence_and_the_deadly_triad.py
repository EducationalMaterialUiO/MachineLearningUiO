"""Chapter 21: listing 3, from the section on divergence and the deadly triad.

Extracted from doc/BookML/chapter21.tex.
"""

from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

folder = "BookPrograms/chapter21_deep_reinforcement_learning"
root = Path.cwd()
if "__file__" in globals():
    root = Path(__file__).resolve().parent
programs = next(base / folder for parent in (root, *root.parents)
                for base in (parent, parent / "BookML")
                if (base / folder / "dqn.py").is_file())
sys.path.insert(0, str(programs))
torch.set_num_threads(1)
torch.manual_seed(7)


def two_state(gamma=0.9, alpha=0.1, steps=50, on_policy=False, w0=1.0):
    """The iterates w_k.  on_policy=True adds the update of the second
    state, which is followed by the end of the episode (target zero)."""
    w = [w0]
    for _ in range(steps):
        new = w[-1] + alpha * (gamma * 2 * w[-1] - w[-1]) * 1.0     # feature 1
        if on_policy:
            new = new + alpha * (0.0 - 2 * new) * 2.0               # feature 2
        w.append(new)
    return np.array(w)


k = np.arange(51)
np.testing.assert_allclose(two_state(), 1.08**k)
np.testing.assert_allclose(two_state(on_policy=True), 0.648**k)
print("First transition only", two_state()[-1])
print("Complete cycles", two_state(on_policy=True)[-1])
