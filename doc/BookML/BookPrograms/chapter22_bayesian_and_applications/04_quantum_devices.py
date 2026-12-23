"""Chapter 22: listing 4, from the section on quantum devices.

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

from qec import PATTERNS, transition_matrix, likelihood

for s in (1, 3):
    weights = transition_matrix(0.02)[0] * likelihood(0.05)[s]
    marginal = (weights / weights.sum()) @ PATTERNS
    print(f"{s:02b}", marginal.round(4))
    assert (marginal.max() > 0.5) == (s == 3)
