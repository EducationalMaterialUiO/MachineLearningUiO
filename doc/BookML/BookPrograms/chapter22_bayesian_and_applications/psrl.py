"""Uncertainty in the transitions: posterior sampling for an MDP (week 7).

The slippery frozen lake of weeks 2 and 4, but now the agent does not know
the transition probabilities p(s' | s, a).  It knows the map (where the
holes and the goal are) and that a move can only lead to the cell itself or
to one of its neighbors.  For every pair (s, a) the unknown probabilities
of these candidate cells get a Dirichlet prior with all parameters equal to
one; after N(s, a, s') observed transitions the posterior is

    p(. | s, a) ~ Dirichlet(1 + N(s, a, .)).

Three ways to act:

    psrl        posterior sampling: before every episode draw one complete
                model from the posterior, solve it by dynamic programming
                (week 2), and follow its optimal policy for the episode
    mean        plan with the posterior mean of the model (no explicit exploration bonus)
    q-learning  the model-free method of week 4, epsilon-greedy

Run:  python psrl.py     (prints the numbers quoted on the slides)
"""
import numpy as np

from frozenlake import lake_model, backward_recursion

HORIZON = 100
P_TRUE, R_TRUE, TERMINAL = lake_model()
GOAL = 15


def candidates():
    """mask[s, s'] = True if s' is the cell s or one of its neighbors."""
    mask = np.zeros((16, 16), dtype=bool)
    for s in range(16):
        row, col = divmod(s, 4)
        for dr, dc in ((0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)):
            if 0 <= row + dr < 4 and 0 <= col + dc < 4:
                mask[s, (row + dr) * 4 + col + dc] = True
    return mask


CANDIDATES = candidates()


def model_from(weights):
    """Normalize weights [s, a, s'] to a model P, R.  Terminal states have
    no transitions, and the reward is the probability of reaching the goal."""
    totals = weights.sum(axis=2, keepdims=True)
    if np.any(totals[~TERMINAL] <= 0):
        raise ValueError("each nonterminal transition row needs positive mass")
    P = weights / np.where(totals > 0, totals, 1.)
    P[TERMINAL] = 0.0
    return P, P[:, :, GOAL].copy()


def sample_model(counts, rng, prior=1.0):
    """One model from the Dirichlet posterior (normalized gamma variables)."""
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError("prior must be a positive scalar")
    shape = (counts + prior) * CANDIDATES[:, None, :]
    return model_from(rng.gamma(np.where(shape > 0, shape, 1.0)) * (shape > 0))


def mean_model(counts, prior=1.0):
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError("prior must be a positive scalar")
    return model_from((counts + prior) * CANDIDATES[:, None, :])


def episode(policy, rng, counts=None):
    """One episode with a time-dependent policy [t, s].  Returns 1 if the
    goal is reached; adds the observed transitions to `counts`."""
    s = 0
    for t in range(HORIZON):
        a = policy[t, s]
        s_next = min(int(np.searchsorted(CUMULATIVE[s, a], rng.random(), side="right")), 15)
        if counts is not None:
            counts[s, a, s_next] += 1
        s = s_next
        if TERMINAL[s]:
            break
    return float(s == GOAL)


CUMULATIVE = np.cumsum(P_TRUE, axis=2)


def run_model_based(method="psrl", episodes=1000, seed=0):
    """Success (0 or 1) of every episode, and the counts at the end."""
    if method not in ("psrl", "mean"):
        raise ValueError("method must be psrl or mean")
    rng = np.random.default_rng(seed)
    counts = np.zeros((16, 4, 16))
    success = np.zeros(episodes)
    for k in range(episodes):
        P, R = sample_model(counts, rng) if method == "psrl" else mean_model(counts)
        _, policy = backward_recursion(P, R, HORIZON)
        success[k] = episode(policy, rng, counts)
    return success, counts


def run_q_learning(episodes=1000, seed=0, alpha=0.1, epsilon=0.1):
    """Stationary Q-learning with epsilon-greedy actions and gamma = 1.
    Only terminal cells stop bootstrapping. The 100-step limit truncates
    each rollout. The table has no clock, unlike the planning policies.
    Returns successes during exploration, with epsilon held fixed."""
    if not 0 <= epsilon <= 1 or not 0 < alpha <= 1:
        raise ValueError("require 0 <= epsilon <= 1 and 0 < alpha <= 1")
    rng = np.random.default_rng(seed)
    Q = np.zeros((16, 4))
    success = np.zeros(episodes)
    for k in range(episodes):
        s = 0
        for t in range(HORIZON):
            if rng.random() < epsilon:
                a = int(rng.integers(4))
            else:
                a = int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s_next = min(int(np.searchsorted(CUMULATIVE[s, a], rng.random(), side="right")), 15)
            reward = float(s_next == GOAL)
            target = reward + (0.0 if TERMINAL[s_next] else Q[s_next].max())
            Q[s, a] += alpha * (target - Q[s, a])
            s = s_next
            if TERMINAL[s]:
                break
        success[k] = float(s == GOAL)
    return success


def model_error(counts):
    """Mean row L1 error of the posterior-mean probabilities, for the
    pairs (s, a) of the non-terminal states."""
    P, _ = mean_model(counts)
    return float(np.abs(P - P_TRUE)[~TERMINAL].sum(axis=2).mean())


if __name__ == "__main__":
    V, _ = backward_recursion(P_TRUE, R_TRUE, HORIZON)
    best = V[0, 0]
    print(f"Best probability of reaching the goal in {HORIZON} steps (known model): {best:.4f}")
    print("Share of successful episodes in episodes 1-100, 101-300, 301-1000, and")
    print("the shortfall (best probability minus success, summed over 1000 episodes);")
    print("mean of 20 seeds, with the smallest and largest regret")
    for name, run in (("posterior sampling", lambda s: run_model_based("psrl", seed=s)[0]),
                      ("posterior mean", lambda s: run_model_based("mean", seed=s)[0]),
                      ("Q-learning", lambda s: run_q_learning(seed=s))):
        success = np.array([run(seed) for seed in range(20)])
        regret = (best - success).sum(axis=1)
        print(f"  {name:19s} {success[:, :100].mean():.3f}  {success[:, 100:300].mean():.3f}"
              f"  {success[:, 300:].mean():.3f}   regret {regret.mean():6.1f}"
              f"  ({regret.min():.0f}, {regret.max():.0f})")
    for method in ("psrl", "mean"):
        counts = run_model_based(method, seed=0)[1]
        visited = (counts.sum(axis=2)[~TERMINAL] > 0).mean()
        print(f"  {method:5s} seed 0: {100 * visited:.0f}% of the pairs (s, a) tried,"
              f" error of the model {model_error(counts):.3f}")
