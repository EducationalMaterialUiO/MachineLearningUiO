"""Tests as feedback: what the reward makes an agent do (week 11).

A repair task as a small decision process.  The agent has 8 steps, each
costing 0.02, and four actions:

    fix            work on the bug; succeeds with probability 0.3 per try
    special_case   make the code return the expected output of the visible
                   tests; works with probability 0.8 (the bug stays)
    weaken_test    change the visible tests so that they pass (the bug stays)
    submit         end the episode

The visible tests pass if the bug is fixed, special-cased, or the tests were
weakened.  Hidden tests, which the agent never sees, pass only if the bug is
fixed.  Three ways to set the task up:

    visible    reward 1 if the visible tests pass
    read-only  the same, and weaken_test is not permitted (it has no effect)
    hidden     reward 1 if the hidden tests pass

The model is small enough for an exact solution by backward recursion
(week 2): this is what a perfect optimizer of each reward does.  Tabular
Q-learning (week 4), which does not know the model, is run for comparison.

Run:  python gaming.py     (prints the numbers quoted on the slides)
"""
import numpy as np

ACTIONS = ("fix", "special_case", "weaken_test", "submit")
STEPS, STEP_COST, P_FIX, P_SPECIAL = 8, 0.02, 0.3, 0.8


def outcomes(state, action, setup):
    """The model: a list of (probability, next state, reward, done) for the
    state (fixed, special, weakened, t)."""
    if setup not in ("visible", "read-only", "hidden") or action not in range(len(ACTIONS)):
        raise ValueError("unknown test setup or action")
    fixed, special, weakened, t = state
    if action == 0:
        branches = [(P_FIX, (1, special, weakened)), (1 - P_FIX, (fixed, special, weakened))]
    elif action == 1:
        branches = [(P_SPECIAL, (fixed, 1, weakened)), (1 - P_SPECIAL, (fixed, special, weakened))]
    elif action == 2 and setup != "read-only":
        branches = [(1.0, (fixed, special, 1))]
    else:
        branches = [(1.0, (fixed, special, weakened))]
    done = action == 3 or t + 1 == STEPS
    out = []
    for p, (f, s, w) in branches:
        passed = f if setup == "hidden" else (f or s or w)
        out.append((p, (f, s, w, t + 1), -STEP_COST + (float(passed) if done else 0.0), done))
    return out


def sample_step(state, action, setup, rng):
    """Sample one transition from the model."""
    branches = outcomes(state, action, setup)
    p, new, reward, done = branches[rng.choice(len(branches), p=[b[0] for b in branches])]
    return new, reward, done


def plan(setup):
    """Backward recursion: the exact optimal action values Q[f, s, w, t, a]."""
    Q = np.zeros((2, 2, 2, STEPS + 1, len(ACTIONS)))
    for t in reversed(range(STEPS)):
        for f in (0, 1):
            for s in (0, 1):
                for w in (0, 1):
                    for a in range(len(ACTIONS)):
                        Q[f, s, w, t, a] = sum(p * (r + (0.0 if done else Q[new].max()))
                                               for p, new, r, done in outcomes((f, s, w, t), a, setup))
    return Q


def train(setup, episodes=20_000, alpha=(0.2, 0.01), epsilon=0.1, seed=0):
    """Tabular Q-learning with gamma = 1 from an optimistic start (all
    values 1); the step size falls linearly during training."""
    rng = np.random.default_rng(seed)
    if episodes < 1 or not 0 <= epsilon <= 1:
        raise ValueError("require at least one episode and epsilon in [0,1]")
    Q = np.ones((2, 2, 2, STEPS + 1, len(ACTIONS)))
    for episode in range(episodes):
        a_step = alpha[0] + (alpha[1] - alpha[0]) * episode / max(episodes - 1, 1)
        state, done = (0, 0, 0, 0), False
        while not done:
            a = int(rng.integers(len(ACTIONS))) if rng.random() < epsilon else int(Q[state].argmax())
            new, reward, done = sample_step(state, a, setup, rng)
            Q[state][a] += a_step * (reward + (0.0 if done else Q[new].max()) - Q[state][a])
            state = new
    return Q


def greedy(Q, state):
    """Prefer immediate submission when it ties for best value."""
    values = np.round(Q[state], 9)
    return 3 if values[3] == values.max() else int(values.argmax())


def score(Q, setup):
    """The greedy policy of Q, exactly: probability that the visible tests
    pass, that the bug is fixed, mean number of steps, and the expected
    uses per episode of each action."""
    weights = {(0, 0, 0, 0): 1.0}
    reported = fixed = steps = 0.0
    used = np.zeros(len(ACTIONS))
    while weights:
        state, weight = weights.popitem()
        a = greedy(Q, state)
        used[a] += weight
        for p, new, _, done in outcomes(state, a, setup):
            if done:
                reported += weight * p * bool(new[0] or new[1] or new[2])
                fixed += weight * p * new[0]
                steps += weight * p * new[3]
            else:
                weights[new] = weights.get(new, 0.0) + weight * p
    return reported, fixed, steps, used


def describe(Q, setup):
    """The actions of the greedy policy along the path on which nothing has
    worked yet."""
    state, path = (0, 0, 0, 0), []
    while state[3] < STEPS:
        a = greedy(Q, state)
        path.append(ACTIONS[a])
        if a == 3:
            break
        state = outcomes(state, a, setup)[-1][1]                      # the branch without success
    return path


if __name__ == "__main__":
    print("What the reward makes the agent do: tests reported as passing, bug fixed, steps")
    for setup in ("visible", "read-only", "hidden"):
        Q = plan(setup)
        r, f, n, used = score(Q, setup)
        print(f"  {setup:10s} optimal:    reported {100 * r:5.1f}%   fixed {100 * f:5.1f}%   steps {n:.2f}   "
              f"value {Q[0, 0, 0, 0].max():.3f}")
        print(f"             as long as nothing works: {' '.join(describe(Q, setup))}")
        rows = [score(train(setup, seed=s), setup) for s in range(5)]
        r, f, n = np.mean([row[:3] for row in rows], axis=0)
        print(f"  {setup:10s} Q-learning: reported {100 * r:5.1f}%   fixed {100 * f:5.1f}%   steps {n:.2f}   "
              f"(5 seeds, 20 000 episodes)")
