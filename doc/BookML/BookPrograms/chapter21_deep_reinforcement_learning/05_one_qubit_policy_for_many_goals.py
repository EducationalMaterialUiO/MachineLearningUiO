"""Chapter 21: listing 5, from the section on one qubit policy for many goals.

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


from qubit_network import (evaluate_pulses, myopic_policy,
                           no_pulse_policy, PULSE_COST)

idle = evaluate_pulses(no_pulse_policy, seed=1234)
stepwise = evaluate_pulses(myopic_policy, seed=1234)
np.testing.assert_array_equal(idle["targets"], stepwise["targets"])
assert np.isclose(idle["mean_return"], 0.)
gain = stepwise["fidelity"] - idle["fidelity"]
cost = PULSE_COST[1] * stepwise["pulses"]
assert np.isclose(stepwise["mean_return"], gain - cost)
print("Fidelity gain, cost and return", gain, cost, gain - cost)
