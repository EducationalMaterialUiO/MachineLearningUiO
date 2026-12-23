"""Is a tool call worth it?  The value of information for an agent (week 11).

A question has two possible answers, A and B.  The model holds the belief
b = P(A).  It can

    answer     commit to the more likely answer: +1 if right, -1 if wrong
    retrieve   look the answer up in a source which is right with
               probability 0.70; cost 0.03; at most twice
    simulate   run a calculation which is right with probability 0.97;
               cost 0.30; at most once

Assume symmetric errors and conditional independence given the answer.
After a tool call the belief is updated by Bayes' rule.  This is the sensing
problem of week 8 with two sensors.  The belief (with the calls which are
left) is the state, and the Bellman equation on beliefs gives the optimal
rule: when to answer, and which tool to call first.

Fixed designs are compared with it: always answer directly, a fixed pipeline
(retrieve once, then answer), and "use every tool".  Finally the model is
made over- or underconfident: it acts on a belief which is not the true
probability.

Run:  python toolcall.py     (prints the numbers quoted on the slides)
"""
from functools import lru_cache

import numpy as np

TOOLS = {"retrieve": (0.70, 0.03), "simulate": (0.97, 0.30)}       # accuracy, cost
BUDGET = (2, 1)                                                    # retrievals, simulations
PRIORS = np.linspace(0.5, 0.99, 50)                                # the questions: P(A) of the model


def bayes(b, accuracy, says_a):
    """The belief in A after a tool reported A (or B)."""
    like_a, like_b = (accuracy, 1 - accuracy) if says_a else (1 - accuracy, accuracy)
    if not (0 <= b <= 1 and 0 <= accuracy <= 1):
        raise ValueError("prior and accuracy must be probabilities")
    mass = like_a * b + like_b * (1 - b)
    # An impossible report has zero weight in the Bellman sum.
    return like_a * b / mass if mass else b


@lru_cache(maxsize=None)
def optimal(b, retrievals=BUDGET[0], simulations=BUDGET[1]):
    """Bellman equation on the belief: (value, best action)."""
    if not 0 <= b <= 1 or any(not isinstance(t, (int, np.integer)) or t < 0
                             for t in (retrievals, simulations)):
        raise ValueError("invalid belief or remaining budget")
    best = (abs(2 * b - 1), "answer")
    for tool, left in (("retrieve", retrievals), ("simulate", simulations)):
        if left == 0:
            continue
        accuracy, cost = TOOLS[tool]
        says_a = accuracy * b + (1 - accuracy) * (1 - b)
        rest = (retrievals - (tool == "retrieve"), simulations - (tool == "simulate"))
        value = -cost + says_a * optimal(round(bayes(b, accuracy, True), 10), *rest)[0] \
            + (1 - says_a) * optimal(round(bayes(b, accuracy, False), 10), *rest)[0]
        if value > best[0] + 1e-12:
            best = (value, tool)
    return best


def optimal_rule(b, retrievals, simulations):
    return optimal(round(b, 10), retrievals, simulations)[1]


def direct(b, retrievals, simulations):
    return "answer"


def pipeline(b, retrievals, simulations):
    return "retrieve" if retrievals == BUDGET[0] else "answer"


def every_tool(b, retrievals, simulations):
    return "retrieve" if retrievals else ("simulate" if simulations else "answer")


def expected(rule, p, b=None, retrievals=BUDGET[0], simulations=BUDGET[1]):
    """Exact outcome of a rule for a question whose answer is A with
    probability p, when the model believes b (default: b = p).  Returns
    (utility, probability of a right answer, cost, number of calls)."""
    b = p if b is None else b
    action = rule(b, retrievals, simulations)
    if action == "answer":
        right = p if b >= 0.5 else 1 - p
        return np.array([2 * right - 1, right, 0.0, 0.0])
    if action not in TOOLS or (action == "retrieve" and retrievals <= 0) or (
            action == "simulate" and simulations <= 0):
        raise ValueError("rule chose an unavailable tool")
    accuracy, cost = TOOLS[action]
    rest = (retrievals - (action == "retrieve"), simulations - (action == "simulate"))
    says_a = accuracy * p + (1 - accuracy) * (1 - p)
    out = says_a * expected(rule, bayes(p, accuracy, True), bayes(b, accuracy, True), *rest) \
        + (1 - says_a) * expected(rule, bayes(p, accuracy, False), bayes(b, accuracy, False), *rest)
    return out + np.array([-cost, 0.0, cost, 1.0])


def miscalibrated(p, k):
    """The belief of a model whose log-odds are k times the true ones:
    k > 1 overconfident, k < 1 underconfident."""
    if not 0 <= p <= 1 or not np.isfinite(k) or k < 0:
        raise ValueError("invalid probability or calibration factor")
    if k == 0:
        return 0.5
    if p in (0, 1):
        return p
    return 1 / (1 + ((1 - p) / p)**k)


def average(rule, k=1.0):
    """Mean over the questions of (utility, accuracy, cost, calls)."""
    return np.mean([expected(rule, p, miscalibrated(p, k)) for p in PRIORS], axis=0)


def regions(retrievals=BUDGET[0], simulations=BUDGET[1], n=5001):
    """First and last grid points for each optimal first action on [0.5, 1]."""
    beliefs = np.linspace(0.5, 1.0, n)
    actions = [optimal_rule(b, retrievals, simulations) for b in beliefs]
    out, start = [], 0
    for i in range(1, n + 1):
        if i == n or actions[i] != actions[start]:
            out.append((actions[start], beliefs[start], beliefs[i - 1]))
            start = i
    return out


if __name__ == "__main__":
    print("Optimal first action by the belief in the more likely answer (both tools available):")
    for action, low, high in regions():
        print(f"  {low:.4f} to {high:.4f}: {action}")
    print("  with no simulation left:", ", ".join(f"{a} {lo:.4f}-{hi:.4f}" for a, lo, hi in regions(2, 0)))
    print("Value at b = 0.5, 0.7, 0.9: answer directly "
          + ", ".join(f"{abs(2 * b - 1):.3f}" for b in (0.5, 0.7, 0.9)) + "; optimal "
          + ", ".join(f"{optimal(b)[0]:.3f}" for b in (0.5, 0.7, 0.9)))
    print("Mean over questions with P(A) from 0.5 to 0.99: utility, right answers, cost, calls")
    for name, rule in (("answer directly", direct), ("retrieve, then answer", pipeline),
                       ("every tool, then answer", every_tool), ("optimal rule", optimal_rule)):
        u, right, cost, calls = average(rule)
        print(f"  {name:24s} {u:.3f}   {100 * right:5.1f}%   {cost:.3f}   {calls:.2f}")
    print("The optimal rule with a miscalibrated belief (log-odds times k):")
    for k in (0.25, 0.5, 1.0, 2.0, 4.0):
        u, right, cost, calls = average(optimal_rule, k)
        print(f"  k = {k:4.2f}: utility {u:.3f}   right {100 * right:5.1f}%   cost {cost:.3f}   calls {calls:.2f}")
