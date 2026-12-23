"""Chapter 22: listing 5, from the section on a heated rod with bounded power.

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

from rod import box_reference

free, bounded, power, residual = box_reference()
print("Costs", free, bounded, "first powers", power[:4])
assert free < bounded and residual < 1e-9
assert np.allclose(power[:3], 4) and power[3] < 4
