"""Chapter 22: listing 6, from the section on project exercise on pulse calibration.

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

from calibration import excitation

tau = np.array([1.5, 2.0])
h = 1e-5
lower, p, upper = excitation(tau, [2 - h, 2, 2 + h])
slope = (upper - lower) / (2 * h)
info = slope**2 / (p * (1 - p))
print("duration, response, derivative, information")
print(np.column_stack((tau, p, slope, info)).round(4))
assert p[0] > p[1] and info[0] < info[1]
