"""Chapter 23: listing 3, from the section on building an agent the harness.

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
class Decision:
    """What the policy may return: one of a finite set of variants."""
    kind: str                  # "call", "finish" or "escalate"
    tool: str = ""
    arguments: dict = field(default_factory=dict)

@dataclass
class Harness:
    """The parts of the harness; each can be switched off."""
    schema: bool = True        # the tool exists, arguments in range
    state: bool = True         # an addition needs a fresh reading
                               # and may not exceed what it justifies
    calibration: bool = True   # the sensor is checked first
    completion: bool = True    # "finish" is tested against a reading
    retries: int = 2           # of an addition which timed out
    stall: int = 3             # stop after additions with no response

policy_checks = Harness()
print(policy_checks)
assert Decision("call", "read").arguments == {}

# Restore the class identities used by Agent.validate.
from harness import Decision, Harness
