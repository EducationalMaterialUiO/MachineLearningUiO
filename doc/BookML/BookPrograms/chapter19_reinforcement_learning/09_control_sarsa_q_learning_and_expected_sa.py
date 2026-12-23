"""Chapter 19: listing 9, from the section on control sarsa q learning and expected sa.

Extracted from doc/BookML/chapter19.tex.
"""

from pathlib import Path
import sys
import numpy as np

folder = "BookPrograms/chapter19_reinforcement_learning"
root = Path.cwd()
programs = next(base / folder
                for parent in (root, *root.parents)
                for base in (parent, parent / "BookML")
                if (base / folder / "verify_rl.py").is_file())
sys.path.insert(0, str(programs))
from oscillator import DT, DAMPING, HORIZON, FORCES
from oscillator import TEST_BANK_SEED, initial_bank
from gridworld import GAMMA, build_model
from frozenlake import lake_model
from dp_oscillator import Grid, linear_model, prefix_bound
from td_control import CliffWalk

def epsilon_greedy(Q, state, epsilon, rng):
    """A random action with probability epsilon, else a greedy one
    (ties are broken at random)."""
    if rng.random() < epsilon:
        return int(rng.integers(Q.shape[1]))
    best = np.flatnonzero(Q[state] == Q[state].max())
    return int(rng.choice(best))


def td_control(env, method, episodes=500, alpha=0.5, gamma=1.0,
               epsilon=0.1, seed=0):
    """Tabular TD control.  Returns Q and the sum of rewards of every
    episode."""
    if method not in ("sarsa", "q-learning", "expected sarsa"):
        raise ValueError("Unknown control method")
    rng = np.random.default_rng(seed)
    n_actions = env.n_actions
    Q = np.zeros((env.n_states, n_actions))
    episode_rewards = np.zeros(episodes)
    for episode in range(episodes):
        state = env.reset()
        action = epsilon_greedy(Q, state, epsilon, rng)
        done = False
        while not done:
            next_state, reward, done = env.step(action)
            next_action = epsilon_greedy(Q, next_state, epsilon, rng)
            if done:
                future = 0.0               # nothing after the goal
            elif method == "sarsa":
                future = Q[next_state, next_action]
            elif method == "q-learning":
                future = Q[next_state].max()
            elif method == "expected sarsa":
                probs = np.full(n_actions, epsilon / n_actions)
                probs[Q[next_state].argmax()] += 1 - epsilon
                future = probs @ Q[next_state]
            delta = reward + gamma * future - Q[state, action]
            Q[state, action] += alpha * delta
            state, action = next_state, next_action
            episode_rewards[episode] += reward
    return Q, episode_rewards

for method in ("sarsa", "q-learning", "expected sarsa"):
    Q, scores = td_control(CliffWalk(), method, episodes=100)
    print(method, scores[-20:].mean())
