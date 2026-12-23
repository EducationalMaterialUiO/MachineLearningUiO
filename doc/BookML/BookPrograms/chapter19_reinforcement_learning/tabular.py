"""Tabular control from samples: Monte Carlo, SARSA and Q-learning.

One function for the three methods, for any environment with a finite number
of (hashable) states and actions.  Used by qubit.py.
"""
import collections
import numpy as np


def choose(Q, state, n_actions, epsilon, rng):
    """epsilon-greedy with random tie breaking."""
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    return int(rng.choice(np.flatnonzero(np.isclose(Q[state], Q[state].max()))))


def train_table(env, method, episodes=2500, alpha=0.15, epsilon=0.2,
                decay=0.999, min_epsilon=0.02, seed=1):
    """method: "mc" (every-visit Monte Carlo control), "sarsa" or "q-learning".
    The environment needs reset() -> state, step(action) -> (state, reward,
    done), n_actions and score() (the figure of merit at the end of an
    episode).  Returns Q and the score of every training episode."""
    if method not in ("mc", "sarsa", "q-learning"):
        raise ValueError("Unknown tabular control method")
    Q = collections.defaultdict(lambda: np.zeros(env.n_actions))
    counts = collections.defaultdict(lambda: np.zeros(env.n_actions))
    rng = np.random.default_rng(seed)
    scores = np.zeros(episodes)
    for episode in range(episodes):
        eps = max(min_epsilon, epsilon * decay**episode)
        state, done, trajectory = env.reset(), False, []
        action = choose(Q, state, env.n_actions, eps, rng)
        while not done:
            next_state, reward, done = env.step(action)
            next_action = None if done else choose(Q, next_state, env.n_actions, eps, rng)
            if method == "mc":
                trajectory.append((state, action, reward))
            else:
                if done:
                    target = reward
                elif method == "sarsa":
                    target = reward + Q[next_state][next_action]
                else:
                    target = reward + Q[next_state].max()
                Q[state][action] += alpha * (target - Q[state][action])
            state, action = next_state, next_action
        if method == "mc":                                 # returns, backwards
            g = 0.0
            for state, action, reward in reversed(trajectory):
                g += reward
                counts[state][action] += 1
                Q[state][action] += (g - Q[state][action]) / counts[state][action]
        scores[episode] = env.score()
    return Q, scores


def evaluate_rule(env, rule, episodes=500, seed=1234):
    """Mean and standard deviation of the score, and the mean return, of the
    rule (state) -> action, with fresh random numbers in the environment."""
    env.rng = np.random.default_rng(seed)
    scores, returns = np.zeros(episodes), np.zeros(episodes)
    for episode in range(episodes):
        state, done = env.reset(), False
        while not done:
            state, reward, done = env.step(rule(state))
            returns[episode] += reward
        scores[episode] = env.score()
    return scores.mean(), scores.std(), returns.mean()
