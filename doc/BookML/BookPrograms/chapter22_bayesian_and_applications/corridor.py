"""Posterior mean, posterior sampling and optimism with an uncertain action
(week 8).

A corridor with the positions 0, ..., 7 and the goal at 7 (reward +1).  Two
actions:

    walk   one step forward, cost 0.04.  Known and safe.
    jump   two steps forward with probability p (cost 0.025), otherwise one
           step back (cost 0.18).  The probability p is not known.

The agent carries a Beta posterior for p from episode to episode, starting
from Beta(2, 2), and before every episode it plans (value iteration, week 2)
with one number in place of p. The planner discounts by 0.98. For
comparison with the chapter, report undiscounted goal reward minus costs.

    mean       the posterior mean
    sampling   one sample from the posterior           (Thompson, PSRL)
    optimism   the posterior mean plus 1.8 standard deviations

Two worlds: p = 0.85 (jumping is good) and p = 0.45 (jumping is bad).

Run:  python corridor.py     (prints the numbers quoted on the slides)
"""
import numpy as np

GOAL, GAMMA = 7, 0.98
WALK_COST, JUMP_COST, FAIL_COST = 0.04, 0.025, 0.18


def solve_corridor(p, sweeps=400):
    """Optimal values and policy (0 walk, 1 jump) if the jump succeeds with
    probability p."""
    if not 0 <= p <= 1 or sweeps < 1:
        raise ValueError("require a probability and at least one sweep")
    V = np.zeros(GOAL + 1)
    s = np.arange(GOAL)
    ahead1, ahead2, back = np.minimum(s + 1, GOAL), np.minimum(s + 2, GOAL), np.maximum(s - 1, 0)
    for _ in range(sweeps):
        walk = -WALK_COST + (ahead1 == GOAL) + GAMMA * V[ahead1]
        jump = (p * (-JUMP_COST + (ahead2 == GOAL) + GAMMA * V[ahead2])
                + (1 - p) * (-FAIL_COST + GAMMA * V[back]))
        V[:GOAL] = np.maximum(walk, jump)
    return V, (jump > walk).astype(int)


P_GRID = np.linspace(0, 1, 1001)
POLICIES = np.array([solve_corridor(p)[1] for p in P_GRID])     # planned once


def run_episode(policy, p_true, rng):
    """Return the undiscounted score and the counts of jumps and failures."""
    if not 0 <= p_true <= 1:
        raise ValueError("p_true must be a probability")
    if p_true == 0 and np.any(policy):
        raise ValueError("a jump with p_true=0 would trap this policy forever")
    s, total, jumps, failures = 0, 0.0, 0, 0
    while s < GOAL:
        if policy[s] == 0:
            s, total = s + 1, total - WALK_COST
        else:
            jumps += 1
            if rng.random() < p_true:
                s, total = min(s + 2, GOAL), total - JUMP_COST
            else:
                s, total, failures = max(s - 1, 0), total - FAIL_COST, failures + 1
    return total + 1.0, jumps, failures


def run_method(method, p_true, episodes=200, seed=0, prior=(2.0, 2.0)):
    """Per episode: the return, the jumps, the failed jumps, and the
    posterior mean of p before the episode."""
    if method not in ("mean", "sampling", "optimism"):
        raise ValueError("unknown planning rule")
    if episodes < 1 or not all(0 < x < np.inf for x in prior):
        raise ValueError("require positive episodes and Beta parameters")
    rng = np.random.default_rng(seed)
    a, b = prior
    returns, jumped, failed, means = np.zeros((4, episodes))
    for k in range(episodes):
        mean = a / (a + b)
        std = np.sqrt(a * b / ((a + b)**2 * (a + b + 1)))
        if method == "mean":
            p = mean
        elif method == "sampling":
            p = rng.beta(a, b)
        else:                                            # "optimism"
            p = min(1.0, mean + 1.8 * std)
        policy = POLICIES[int(round(p * 1000))]
        returns[k], jumps, failures = run_episode(policy, p_true, rng)
        a, b = a + jumps - failures, b + failures        # Bayes' rule: counting
        jumped[k], failed[k], means[k] = jumps, failures, mean
    return returns, jumped, failed, means


def known_return(p_true, episodes=20000, seed=1):
    """Undiscounted mean score using the discounted plan at the nearest grid p."""
    if not 0 <= p_true <= 1 or episodes < 1:
        raise ValueError("require a probability and a positive episode count")
    rng = np.random.default_rng(seed)
    policy = POLICIES[int(round(p_true * 1000))]
    return float(np.mean([run_episode(policy, p_true, rng)[0] for _ in range(episodes)]))


def threshold():
    """First grid p at which the discounted policy jumps in at least one state."""
    return float(P_GRID[POLICIES.any(axis=1)].min())


if __name__ == "__main__":
    print(f"Walking only: score {1 - GOAL * WALK_COST:.3f}. First discounted jump"
          f" on the probability grid at p = {threshold():.3f}; the prior mean is 0.5.")
    for p_true in (0.85, 0.45):
        print(f"World with p = {p_true}: score with p known {known_return(p_true):.3f}")
        print("  method       mean score, episodes 1-20 and 21-200; failed jumps in 200")
        print("              episodes (mean, largest); runs which never jumped; final belief")
        for method in ("mean", "sampling", "optimism"):
            runs = [run_method(method, p_true, seed=seed) for seed in range(200)]
            returns = np.array([r[0] for r in runs])
            failed = np.array([r[2] for r in runs]).sum(axis=1)
            never = np.mean([r[1].sum() == 0 for r in runs])
            final = np.mean([(2 + r[1].sum() - r[2].sum()) / (4 + r[1].sum())
                             for r in runs])
            print(f"  {method:10s} {returns[:, :20].mean():.3f}  {returns[:, 20:].mean():.3f}"
                  f"   {failed.mean():6.1f} {failed.max():5.0f}   {100 * never:3.0f}%"
                  f"   {final:.3f}")
