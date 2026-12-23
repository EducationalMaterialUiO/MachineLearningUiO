"""Bayesian inference for one unknown probability, and exploration in a
multi-armed bandit (week 7).

A Bernoulli reward with unknown success probability theta and a Beta prior:

    theta ~ Beta(a0, b0),   R | theta ~ Bernoulli(theta)
    theta | s successes, f failures ~ Beta(a0 + s, b0 + f).

A bandit has K such arms with unknown probabilities mu_1, ..., mu_K.  In
every round the agent pulls one arm and sees one reward.  The cost of
learning is the (pseudo-)regret

    Regret_T = sum_{t=1}^{T} (mu* - mu_{A_t}),      mu* = max_a mu_a.

Five rules for choosing the arm, all run on many independent bandits at once
(the arrays have one row per run):

    greedy       the arm with the largest posterior mean
    eps-greedy   the same, but a random arm with probability eps
    ucb1         empirical mean + sqrt(2 ln t / N_a)        (optimism)
    bayes-ucb    the (1 - 1/t) quantile of the posterior    (optimism)
    thompson     one sample from every posterior, largest wins

Run:  python bandits.py     (prints the numbers quoted on the slides)
"""
import numpy as np
from scipy.stats import beta
from scipy.special import rel_entr

PROBS = np.array([0.15, 0.30, 0.45, 0.55, 0.60])     # the arms of the lecture


# ------------------------------------------------- one unknown probability
def posterior(successes, failures, prior=(1.0, 1.0)):
    """Parameters (a, b) of the Beta posterior."""
    return prior[0] + successes, prior[1] + failures


def summary(a, b, level=0.95):
    """Mean, standard deviation and central credible interval of Beta(a, b)."""
    tail = (1 - level) / 2
    return dict(mean=a / (a + b), std=np.sqrt(a * b / ((a + b)**2 * (a + b + 1))),
                interval=(beta.ppf(tail, a, b), beta.ppf(1 - tail, a, b)))


# ------------------------------------------------------------- the bandit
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


def run_bandit(method, probs=PROBS, horizon=5000, runs=1000, seed=0, **options):
    """Play `runs` independent bandits for `horizon` rounds.  Returns the
    cumulative regret of every run [runs, horizon], and the number of pulls
    and of successes of every arm at the end [runs, arms]."""
    rng = np.random.default_rng(seed)
    probs = np.asarray(probs, dtype=float)
    if probs.ndim not in (1, 2) or probs.shape[-1] == 0 or runs < 1 or horizon < 1:
        raise ValueError("supply nonempty arms, a positive horizon and positive runs")
    if not np.all((0 <= probs) & (probs <= 1)):
        raise ValueError("success probabilities must be in [0, 1]")
    if not all(np.all(np.asarray(x) > 0) for x in options.get("prior", (1, 1))):
        raise ValueError("Beta parameters must be positive")
    probs = np.broadcast_to(probs, (runs, probs.shape[-1]))
    successes, counts = np.zeros(probs.shape), np.zeros(probs.shape)
    regret = np.zeros((runs, horizon))
    rows = np.arange(runs)
    for t in range(1, horizon + 1):
        arm = choose(method, t, successes, counts, rng, **options)
        reward = rng.random(runs) < probs[rows, arm]
        successes[rows, arm] += reward
        counts[rows, arm] += 1
        regret[:, t - 1] = probs.max(axis=1) - probs[rows, arm]
    return np.cumsum(regret, axis=1), counts, successes


def kl_bernoulli(p, q):
    """Kullback-Leibler divergence between Bernoulli(p) and Bernoulli(q)."""
    p, q = np.asarray(p), np.asarray(q)
    if not np.all((0 <= p) & (p <= 1) & (0 <= q) & (q <= 1)):
        raise ValueError("Bernoulli probabilities must be in [0, 1]")
    return rel_entr(p, q) + rel_entr(1 - p, 1 - q)


def lai_robbins(probs=PROBS):
    """Coefficient in the asymptotic expected regret lower bound for
    uniformly efficient policies on Bernoulli bandits with interior means."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 1 or not probs.size or not np.all((probs > 0) & (probs < 1)):
        raise ValueError("supply a vector of Bernoulli means in (0, 1)")
    best = probs.max()
    worse = probs[probs < best]
    return float(np.sum((best - worse) / kl_bernoulli(worse, best)))


if __name__ == "__main__":
    data = np.array([1, 0, 1, 1, 0, 1, 1, 1, 0, 1])
    print("Ten observations with 7 successes, three priors:")
    for name, prior in (("uniform Beta(1, 1)", (1, 1)), ("optimistic Beta(8, 2)", (8, 2)),
                        ("skeptical Beta(2, 8)", (2, 8))):
        s = summary(*posterior(data.sum(), len(data) - data.sum(), prior))
        print(f"  {name:22s} mean {s['mean']:.3f}, std {s['std']:.3f},"
              f" 95% interval [{s['interval'][0]:.3f}, {s['interval'][1]:.3f}]")
    for n in (100, 1000):
        s = summary(*posterior(0.7 * n, 0.3 * n))
        print(f"  uniform prior, {n:4d} observations with 70% successes: std {s['std']:.4f}")
    c = lai_robbins()
    print(f"Five arms {PROBS}: Lai-Robbins constant c = {c:.2f}")
    print("Regret after 100, 1000 and 5000 rounds, mean of 1000 runs; the share of")
    print("the pulls on the best arm; the largest regret of a single run")
    for method in ("greedy", "eps-greedy", "ucb1", "bayes-ucb", "thompson"):
        regret, counts, _ = run_bandit(method)
        m = regret.mean(axis=0)
        print(f"  {method:11s} {m[99]:6.1f} {m[999]:7.1f} {m[4999]:7.1f}"
              f"   {100 * counts[:, -1].mean() / 5000:5.1f}%   {regret[:, -1].max():7.1f}")
    print(f"  c ln T      {c * np.log(100):6.1f} {c * np.log(1000):7.1f} {c * np.log(5000):7.1f}")
    regret, counts, _ = run_bandit("greedy")
    stuck = (counts.argmax(axis=1) != len(PROBS) - 1).mean()
    print(f"greedy: {100 * stuck:.0f}% of runs pulled a suboptimal arm most often")
