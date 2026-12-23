"""Monte Carlo, TD(0) and n-step TD prediction.

The task is prediction: estimate v_pi of the uniform random policy on the
slippery frozen lake from sampled experience only.  The exact answer follows
from the Bellman expectation equation, so that the error of every method
can be measured.  All methods have the form

    V(S_t) <- V(S_t) + alpha [ target - V(S_t) ]

and differ in the target:

    Monte Carlo   G_t                                    (after the episode)
    TD(0)         R_{t+1} + gamma V(S_{t+1})             (after each step)
    n-step TD     R_{t+1} + ... + gamma^{n-1} R_{t+n} + gamma^n V(S_{t+n})

Run:  python td_prediction.py
"""
import numpy as np
from frozenlake import Lake


def mc_update(V, episode, alpha, gamma=1.0):
    """Every-visit Monte Carlo with a constant step size."""
    states, rewards, _ = episode
    g = 0.0
    for state, reward in zip(reversed(states), reversed(rewards)):
        g = reward + gamma * g
        V[state] += alpha * (g - V[state])


def td_update(V, episode, alpha, gamma=1.0):
    """TD(0): one update per transition, in the order of the episode.
    V of a terminal state is zero and is never changed."""
    states, rewards, last = episode
    successors = states[1:] + [last]
    for state, reward, successor in zip(states, rewards, successors):
        delta = reward + gamma * V[successor] - V[state]   # TD error
        V[state] += alpha * delta


def nstep_update(V, episode, alpha, n, gamma=1.0):
    """n-step TD: n rewards, then the estimate n steps ahead.
    n = 1 is TD(0); n longer than the episode is Monte Carlo."""
    states, rewards, last = episode
    T = len(states)
    successors = states[1:] + [last]
    for t in range(T):
        end = min(t + n, T)
        g = sum(gamma**(k - t) * rewards[k] for k in range(t, end))
        g += gamma**(end - t) * V[successors[end - 1]]       # zero if terminal
        V[states[t]] += alpha * (g - V[states[t]])


def td_error_identity(lake, gamma=0.9, episodes=1000, seed=0):
    """Largest violation of G_t - V(S_t) = sum_k gamma^k delta_{t+k} over
    all time steps of sampled episodes, for an arbitrary fixed table V."""
    rng = np.random.default_rng(seed)
    V = rng.normal(size=16)
    V[lake.terminal] = 0.0
    worst = 0.0
    for _ in range(episodes):
        states, rewards, last = lake.random_episode(rng)
        successors = states[1:] + [last]
        delta = np.array([r + gamma * V[s2] - V[s]
                          for s, r, s2 in zip(states, rewards, successors)])
        g = 0.0
        for t in reversed(range(len(states))):
            g = rewards[t] + gamma * g
            k = np.arange(len(states) - t)
            worst = max(worst, abs(g - V[states[t]] - gamma**k @ delta[t:]))
    return worst


def learning_curve(lake, update, alpha, episodes=2000, runs=20, seed=0):
    """RMS error over the non-terminal states after each episode, averaged
    over independent runs."""
    v_exact, live = lake.exact_values(), ~lake.terminal
    errors = np.zeros((runs, episodes))
    for run in range(runs):
        rng = np.random.default_rng(seed + run)
        V = np.zeros(16)
        for episode in range(episodes):
            update(V, lake.random_episode(rng), alpha)
            errors[run, episode] = np.sqrt(np.mean((V - v_exact)[live]**2))
    return errors.mean(axis=0)


def nstep_scan(lake, ns=(1, 2, 4, 8, 1000), alphas=(0.01, 0.02, 0.05, 0.1, 0.2),
               episodes=500, runs=20):
    """Mean RMS error over the first episodes, for every n and step size."""
    table = np.zeros((len(ns), len(alphas)))
    for i, n in enumerate(ns):
        for j, alpha in enumerate(alphas):
            update = lambda V, episode, a, n=n: nstep_update(V, episode, a, n)
            table[i, j] = learning_curve(lake, update, alpha, episodes, runs).mean()
    return table


if __name__ == "__main__":
    lake = Lake()
    print("largest violation of the TD-error identity:",
          f"{td_error_identity(lake):.1e}")
    for name, update, alpha in (("Monte Carlo", mc_update, 0.01),
                                ("TD(0)", td_update, 0.02)):
        curve = learning_curve(lake, update, alpha)
        print(f"  {name:11s} alpha = {alpha:4.2f}:  RMS error after 2000 episodes"
              f" {curve[-1]:.4f}")
