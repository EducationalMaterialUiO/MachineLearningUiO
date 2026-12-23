"""Chapter 22: listing 3, from the section on the belief as state.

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

from belief import bayes_optimal

for horizon in (31, 100):
    values, actions = bayes_optimal(horizon)
    tested, fresh = actions[30, 0][:, 25, 0]
    print(horizon - 30, "pulls left", tested, fresh)
    assert (fresh > tested) == (horizon == 100)
    del values, actions
