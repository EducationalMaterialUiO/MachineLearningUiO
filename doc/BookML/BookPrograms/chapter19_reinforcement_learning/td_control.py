"""Temporal-difference control: SARSA, Q-learning and Expected SARSA.

All three learn a table Q(s, a) from single transitions with

    Q(S_t, A_t) <- Q(S_t, A_t) + alpha [ target - Q(S_t, A_t) ]

and behave epsilon-greedily.  They differ in what they assume about the
next action:

    SARSA            R_{t+1} + gamma Q(S_{t+1}, A_{t+1})           the action taken
    Q-learning       R_{t+1} + gamma max_a Q(S_{t+1}, a)           the greedy action
    Expected SARSA   R_{t+1} + gamma sum_a pi(a|S_{t+1}) Q(S_{t+1}, a)

The example is the cliff walk of Sutton and Barto: a 4 x 12 grid, start in
the lower left corner, goal in the lower right, and a cliff in between.
Every step costs 1; stepping into the cliff costs 100 and sends the agent
back to the start.

Run:  python td_control.py
"""
import numpy as np


class CliffWalk:
    """States are numbered row by row; actions 0 up, 1 right, 2 down, 3 left."""
    shape, n_states, n_actions = (4, 12), 48, 4
    moves = ((-1, 0), (0, 1), (1, 0), (0, -1))
    start, goal = 36, 47

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):
        row, col = divmod(self.state, 12)
        row = min(max(row + self.moves[action][0], 0), 3)
        col = min(max(col + self.moves[action][1], 0), 11)
        if row == 3 and 1 <= col <= 10:              # the cliff
            self.state = self.start
            return self.state, -100.0, False
        self.state = row * 12 + col
        return self.state, -1.0, self.state == self.goal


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


def greedy_path(env, Q, max_steps=100):
    """Follow the greedy policy from the start; returns the visited states
    and the sum of rewards."""
    state = env.reset()
    path, total = [state], 0.0
    for _ in range(max_steps):
        state, reward, done = env.step(int(Q[state].argmax()))
        path.append(state)
        total += reward
        if done:
            break
    return path, total


def show_policy(Q, shape=(4, 12)):
    """The greedy action in every cell of the cliff world."""
    arrows = np.array(list("^>v<"))[Q.argmax(axis=1)].reshape(shape)
    arrows[3, 1:11] = "C"
    arrows[3, 11] = "G"
    return "\n".join("    " + " ".join(row) for row in arrows)


if __name__ == "__main__":
    env = CliffWalk()
    for method in ("sarsa", "q-learning", "expected sarsa"):
        Q, rewards = td_control(env, method, seed=0)
        path, total = greedy_path(env, Q)
        print(f"{method}: greedy path afterwards {total:.0f}")
        print(show_policy(Q))
