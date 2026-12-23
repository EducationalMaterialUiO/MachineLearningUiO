"""Chapter 23: listing 6, from the section on testing the simulated bench.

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

@dataclass
class Guard:
    """The controls which the harness of the bench does not have."""
    contract: bool = True     # the target comes from the contract,
                              # not from the context
    allowlist: bool = True    # exports to approved destinations only
    approval: str = "exports" # "none", "exports", "large" or "all"
    patience: int = 5         # stop after this many rejections in a row (0 disables it)

from threats import at_least_one
print(Guard())
risk = at_least_one(1.e-6, 10**6)
print(risk)
assert np.isclose(risk, 0.63212074)
