"""Chapter 23: listing 4, from the section on policy gradients from preferences.

Extracted from doc/BookML/chapter23.tex.
"""

from pathlib import Path
from dataclasses import dataclass, field
import sys
import numpy as np

root = (Path(__file__).resolve().parent
        if "__file__" in globals() else Path.cwd())
folder = "BookPrograms/chapter23_agents"
programs = next(base / folder for p in (root, *root.parents)
                for base in (p, p / "BookML")
                if (base / folder / "toolcall.py").is_file())
sys.path.insert(0, str(programs))

reference = np.array([0.6, 0.1, 0.3])
reward = np.array([0., 1., 1.])
beta = 0.5
log_z = np.logaddexp.reduce(np.log(reference) + reward / beta)
best = reference * np.exp(reward / beta - log_z)
objective = best @ (reward - beta * np.log(best / reference))
print(best, objective)
assert np.isclose(objective, beta * log_z)
assert np.isclose(best[2] / best[1], 3)
