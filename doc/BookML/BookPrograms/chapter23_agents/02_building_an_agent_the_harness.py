"""Chapter 23: listing 2, from the section on building an agent the harness.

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

from harness import (Agent, Decision, Lab, MAX_VOLUME,
                     TOLERANCE, grade)

def operator(agent):
    """The policy: the next step of a competent operator."""
    if not agent.fresh:
        return Decision("call", "read")
    gap = agent.lab.target - agent.level
    if gap < -TOLERANCE * agent.lab.target:    # too much
        return Decision("escalate")
    if gap <= 0.5 * TOLERANCE * agent.lab.target:
        return Decision("finish")
    if agent.idle > agent.purges:              # no response
        return Decision("call", "purge")
    share = 0.95 if agent.measured else 0.75   # careful at first
    volume = np.clip(share * gap / agent.gain, 0.5, MAX_VOLUME)
    return Decision("call", "add", {"volume_uL": float(volume)})

trial = Agent(Lab(17), policy=operator).run()
print(trial.status, trial.calls, trial.lab.x)
assert grade(trial)[0]
