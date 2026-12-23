"""Belief states and the value of information (week 8).

1. Sensing before committing.  A hidden binary state H (left or right) is
   fixed during an episode.  The agent holds the belief b = P(H = right).
   It may commit to one side (reward +1 if correct, -1 if wrong), or pay a
   cost to read a sensor which is right with probability q.  The belief is
   the state of the decision problem, and Bayes' rule is its dynamics.

2. The Bayes-adaptive bandit.  Two Bernoulli arms with independent uniform
   priors and T pulls.  The belief is the four counts (s1, f1, s2, f2); the
   Bellman equation over these belief states,

       V(belief) = max_a [ p_a (1 + V(belief + success of a))
                           + (1 - p_a) V(belief + failure of a) ],
       p_a = (s_a + 1) / (s_a + f_a + 2),

   is solved exactly by dynamic programming.  This is the best that any
   rule can do on average over the prior, and the rules of week 7 can be
   measured against it.

Run:  python belief.py     (prints the numbers quoted on the slides)
"""
from functools import lru_cache

import numpy as np

from bandits import run_bandit


# ------------------------------------------------ 1. sensing before committing
def sense(belief, accuracy):
    """Probability that the sensor says "right", and the two beliefs after
    the reading (Bayes' rule)."""
    if not (0 <= belief <= 1 and 0 <= accuracy <= 1):
        raise ValueError("belief and accuracy must be probabilities")
    p_right = accuracy * belief + (1 - accuracy) * (1 - belief)
    p_left = (1 - accuracy) * belief + accuracy * (1 - belief)
    # The posterior on a zero-probability branch is immaterial to the value.
    after_right = accuracy * belief / p_right if p_right else belief
    after_left = (1 - accuracy) * belief / p_left if p_left else belief
    return p_right, after_right, after_left


@lru_cache(maxsize=None)
def solve_belief(belief, readings, accuracy=0.76, cost=0.08):
    """Value and best action for a belief with `readings` sensor readings
    still allowed: the Bellman equation on the belief."""
    if not (0 <= belief <= 1 and 0 <= accuracy <= 1):
        raise ValueError("belief and accuracy must be probabilities")
    if not isinstance(readings, (int, np.integer)) or readings < 0 or not 0 <= cost < np.inf:
        raise ValueError("require a nonnegative integer budget and a finite nonnegative cost")
    options = {"left": 1 - 2 * belief, "right": 2 * belief - 1}
    if readings > 0:
        p_right, b_right, b_left = sense(belief, accuracy)
        options["sense"] = (-cost
                            + p_right * solve_belief(b_right, readings - 1, accuracy, cost)[0]
                            + (1 - p_right) * solve_belief(b_left, readings - 1, accuracy, cost)[0])
    # Commit on a numerical tie, including when the losses are asymmetric.
    action = max(("left", "right"), key=options.get)
    if readings > 0 and options["sense"] > options[action] + 1e-14:
        action = "sense"
    return options[action], action


def sensing_region(readings, accuracy=0.76, cost=0.08, n=2001):
    """First and last grid points where sensing is strictly preferred."""
    if n < 2:
        raise ValueError("the grid needs at least two points")
    beliefs = np.linspace(0, 1, n)
    senses = np.array([solve_belief(float(b), readings, accuracy, cost)[1] == "sense"
                       for b in beliefs])
    return (float(beliefs[senses].min()), float(beliefs[senses].max())) if senses.any() else None


# ---------------------------------------------- 2. the Bayes-adaptive bandit
def bayes_optimal(horizon, keep=True):
    """Exact solution of the two-armed Bernoulli bandit with uniform priors.
    Returns V and Q as dictionaries: V[n1, n2][s1, s2] is the expected
    number of future successes after n1, n2 pulls with s1, s2 successes;
    Q[n1, n2][a, s1, s2] the same if arm a is pulled first.  With
    keep=False only the levels which are still needed are kept in memory
    (for long horizons), and Q is empty."""
    if not isinstance(horizon, (int, np.integer)) or horizon < 0:
        raise ValueError("horizon must be a nonnegative integer")
    V, Q = {}, {}
    for n in range(horizon, -1, -1):
        for n1 in range(n + 1):
            n2 = n - n1
            s1, s2 = np.arange(n1 + 1)[:, None], np.arange(n2 + 1)[None, :]
            if n == horizon:
                V[n1, n2] = np.zeros((n1 + 1, n2 + 1))
                continue
            p1, p2 = (s1 + 1) / (n1 + 2), (s2 + 1) / (n2 + 2)
            up1, up2 = V[n1 + 1, n2], V[n1, n2 + 1]
            q1 = p1 * (1 + up1[1:, :]) + (1 - p1) * up1[:-1, :]
            q2 = p2 * (1 + up2[:, 1:]) + (1 - p2) * up2[:, :-1]
            V[n1, n2] = np.maximum(q1, q2)
            if keep:
                Q[n1, n2] = np.stack((q1 + 0 * q2, q2 + 0 * q1))
        if not keep:
            for n1 in range(n + 2):                  # level n + 1 is no longer needed
                V.pop((n1, n + 1 - n1), None)
    return V, Q


def greedy_value(horizon):
    """Expected successes of the greedy rule (largest posterior mean, ties
    by a fair coin), by the same recursion without the maximum."""
    if not isinstance(horizon, (int, np.integer)) or horizon < 0:
        raise ValueError("horizon must be a nonnegative integer")
    V = {}
    for n in range(horizon, -1, -1):
        for n1 in range(n + 1):
            n2 = n - n1
            s1, s2 = np.arange(n1 + 1)[:, None], np.arange(n2 + 1)[None, :]
            if n == horizon:
                V[n1, n2] = np.zeros((n1 + 1, n2 + 1))
                continue
            p1, p2 = (s1 + 1) / (n1 + 2), (s2 + 1) / (n2 + 2)
            up1, up2 = V[n1 + 1, n2], V[n1, n2 + 1]
            q1 = p1 * (1 + up1[1:, :]) + (1 - p1) * up1[:-1, :] + 0 * p2
            q2 = p2 * (1 + up2[:, 1:]) + (1 - p2) * up2[:, :-1] + 0 * p1
            V[n1, n2] = np.where(p1 > p2, q1, np.where(p2 > p1, q2, 0.5 * (q1 + q2)))
        for n1 in range(n + 2):
            V.pop((n1, n + 1 - n1), None)
    return float(V[0, 0][0, 0])


def simulated_regret(method, horizon, runs=20000, seed=0):
    """Bayesian regret of a rule of week 7: its regret averaged over bandits
    drawn from the prior, with the standard error."""
    if runs < 2:
        raise ValueError("at least two runs are needed to estimate a standard error")
    probs = np.random.default_rng(seed + 77).random((runs, 2))
    regret = run_bandit(method, probs=probs, horizon=horizon, runs=runs, seed=seed)[0][:, -1]
    return float(regret.mean()), float(regret.std(ddof=1) / np.sqrt(runs))


def preference(Q, s1, f1, s2=0, f2=0):
    """Q(arm 1) - Q(arm 2) of the optimal rule in a belief state."""
    q = Q[s1 + f1, s2 + f2]
    return float(q[0, s1, s2] - q[1, s1, s2])


def indifference(Q, horizon, pulls=(2, 10, 30)):
    """Arm 1 is unknown (no pulls), arm 2 has been pulled n times.  The
    largest posterior mean of arm 2 at which the optimal rule strictly prefers
    the untried arm, or None if no such outcome exists."""
    out = {}
    for n in pulls:
        if n < horizon:
            q = Q[0, n]
            out[n] = max(((s + 1) / (n + 2) for s in range(n + 1)
                          if q[0, 0, s] > q[1, 0, s]), default=None)
    return out


if __name__ == "__main__":
    print("Sensing before committing (sensor correct with probability 0.76, cost 0.08):")
    for readings in (0, 1, 2, 3):
        value, action = solve_belief(0.5, readings)
        region = sensing_region(readings)
        region = "none" if region is None else f"[{region[0]:.4f}, {region[1]:.4f}]"
        print(f"  Reading budget {readings}: value at b = 0.5 is {value:.3f} ({action});"
              f" sensing grid points {region}")
    for b in (0.5, 0.7, 0.9):
        print(f"  net gain from allowing three readings at b = {b}: "
              f"{solve_belief(b, 3)[0] - solve_belief(b, 0)[0]:.3f}")
    for cost in (0.02, 0.2, 0.3):
        solve_belief.cache_clear()
        low, high = sensing_region(3, cost=cost)
        print(f"  cost {cost}: sensing grid points with 3 readings [{low:.4f}, {high:.4f}]")
    solve_belief.cache_clear()
    print("The Bayes-adaptive bandit, two arms, uniform priors.  Bayesian regret")
    print("(expected successes of knowing the best arm, 2T/3, minus those of the rule):")
    for T in (20, 100, 300):
        V, Q = bayes_optimal(T, keep=T <= 100)
        states = sum((n1 + 1) * (n - n1 + 1) for n in range(T + 1) for n1 in range(n + 1))
        line = f"  T = {T:3d} ({states} belief states): optimal {2 * T / 3 - V[0, 0][0, 0]:.3f}," \
               f" greedy {2 * T / 3 - greedy_value(T):.3f}"
        for method in ("thompson", "bayes-ucb", "ucb1"):
            mean, error = simulated_regret(method, T)
            line += f", {method} {mean:.2f} ({error:.2f})"
        print(line)
        if Q:
            print("    untried arm against an arm with n pulls: largest posterior mean of the")
            print("    tested arm at which the optimal rule still pulls the untried one: "
                  + ", ".join(f"n = {n}: {m:.3f}" for n, m in indifference(Q, T).items()))
    V, Q = bayes_optimal(100)
    print("  T = 100, first pull done on arm 1: Q(arm 1) - Q(arm 2) after a success"
          f" {preference(Q, 1, 0):+.3f}, after a failure {preference(Q, 0, 1):+.3f}")
