"""Chapter 22: listing 1, from the section on beliefs bandits and regret.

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

def choose(method, t, successes, counts, rng, prior=(1.0, 1.0), epsilon=0.1):
    """The arm for every run in round t (t = 1, 2, ...).  successes and
    counts have the shape [runs, arms]."""
    if method not in ("greedy", "eps-greedy", "ucb1", "bayes-ucb", "thompson"):
        raise ValueError("unknown bandit method")
    if t < 1 or not 0 <= epsilon <= 1:
        raise ValueError("require round t >= 1 and epsilon in [0, 1]")
    runs, arms = counts.shape
    a, b = prior[0] + successes, prior[1] + counts - successes
    if method == "thompson":
        score = rng.beta(a, b)
    elif method == "bayes-ucb":
        score = beta.ppf(1 - 1 / t, a, b) if t > 1 else rng.random((runs, arms))
    elif method == "ucb1":
        with np.errstate(divide="ignore", invalid="ignore"):
            score = successes / counts + np.sqrt(2 * np.log(t) / counts)
        score[counts == 0] = np.inf                      # every arm once
    else:                                                # greedy, eps-greedy
        score = a / (a + b)
    # Tiny jitter breaks finite ties. Unvisited UCB1 arms tie at infinity,
    # so argmax initializes them in index order.
    arm = (score + 1e-9 * rng.random((runs, arms))).argmax(axis=1)
    if method == "eps-greedy":
        explore = rng.random(runs) < epsilon
        arm[explore] = rng.integers(0, arms, explore.sum())
    return arm

print("Credible interval", beta.ppf([0.025, 0.975], 8, 4))
wins = np.tile([7, 0], (10000, 1))
pulls = np.tile([10, 0], (10000, 1))
arm = choose("thompson", 11, wins, pulls, np.random.default_rng(7))
# Against an independent uniform draw, P(first wins) = E[theta].
print("First arm", np.mean(arm == 0), "theory", 8 / 12)
