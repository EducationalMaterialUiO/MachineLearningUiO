"""Chapter 23: listing 1, from the section on a tool call is an action.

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
# end setup
from toolcall import bayes, optimal

value, action = optimal(0.70)
print(action, round(value, 4))
for report in (True, False):
    belief = bayes(0.70, 0.70, report)
    print(round(belief, 4), optimal(belief, 1, 1)[1])
assert action == "retrieve" and np.isclose(value, 0.6718)
