"""Chapter 23: listing 5, from the section on one task three agents.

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

from scientist import (Candidate, DEADLINE, DT, LIMIT,
                       TOLERANCE as RADIUS_LIMIT,
                       plan_open_loop, simulate)

plan = plan_open_loop()
assert np.max(np.abs(plan.plan)) <= LIMIT
scaled = Candidate("scaled plan", plan=0.96 * plan.plan)
radius, effort = simulate(scaled)
first = int(round(DEADLINE / DT)) - 1  # row 0 is at time DT
print(effort.mean(), radius[first:].max())
assert radius[first:].max() <= RADIUS_LIMIT
assert effort.mean() < simulate(plan)[1].mean()
