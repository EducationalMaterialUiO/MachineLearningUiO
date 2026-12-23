"""The slippery frozen lake as a tabular Markov decision process.

A 4 x 4 grid: the agent starts in the upper left corner (S), walks on frozen
cells (F), and an episode ends in a hole (H) or at the goal (G), with reward
1 for reaching the goal and 0 otherwise,

    S F F F
    F H F H
    F F F H
    H F F G

The ice is slippery: the agent moves in the chosen direction with
probability 1/3 and in each of the two perpendicular directions with
probability 1/3.  A move against the edge leaves the agent where it is.
The model is written out by hand as the two arrays

    P[s, a, s']  probability of landing in s' after action a in state s,
    R[s, a]      expected reward of that step,

with the states numbered row by row and the actions 0 left, 1 down, 2 right,
3 up. Terminal rows are zero. This episodic convention gives the same
pre-terminal dynamics as the slippery 4 x 4 map of FrozenLake-v1.

Run:  python frozenlake.py
"""
import numpy as np

MAP = ("SFFF", "FHFH", "FFFH", "HFFG")
MOVES = ((0, -1), (1, 0), (0, 1), (-1, 0))          # left, down, right, up
ARROWS = np.array(list("<v>^"))                    # left, down, right, up


def lake_model(slippery=True):
    """P[s, a, s'], R[s, a] and the mask of terminal states."""
    n = len(MAP)
    P, R = np.zeros((n * n, 4, n * n)), np.zeros((n * n, 4))
    terminal = np.array([cell in "HG" for row in MAP for cell in row])
    for s in np.flatnonzero(~terminal):      # nothing happens after the end
        row, col = divmod(int(s), n)
        for a in range(4):
            directions = ((a - 1) % 4, a, (a + 1) % 4) if slippery else (a,)
            for b in directions:
                row2 = min(max(row + MOVES[b][0], 0), n - 1)
                col2 = min(max(col + MOVES[b][1], 0), n - 1)
                P[s, a, row2 * n + col2] += 1.0 / len(directions)
                R[s, a] += (MAP[row2][col2] == "G") / len(directions)
    return P, R, terminal


def backward_recursion(P, R, horizon):
    """Finite-horizon Bellman optimality equation with gamma = 1,

        Q_t(s, a) = R(s, a) + sum_s' P(s, a, s') V_{t+1}(s'),
        V_t(s) = max_a Q_t(s, a).

    Returns V [H+1, S] and the time-dependent greedy policy [H, S].
    """
    V = np.zeros((horizon + 1, R.shape[0]))
    policy = np.zeros((horizon, R.shape[0]), dtype=int)
    for t in range(horizon - 1, -1, -1):
        q = R + P @ V[t + 1]
        V[t], policy[t] = q.max(axis=1), q.argmax(axis=1)
    return V, policy


class Lake:
    """Samples transitions of the lake.  The learning methods of
    td_prediction.py only see the sampled states and rewards, never the
    arrays P and R."""

    def __init__(self):
        self.P, self.R, self.terminal = lake_model()
        self.cumulative = np.cumsum(self.P, axis=2)
        self.starts = np.flatnonzero(~self.terminal)

    def exact_values(self, gamma=1.0):
        """v_pi of the uniform random policy from the linear system
        (I - gamma P_pi) v = r_pi on the non-terminal states."""
        live = ~self.terminal
        P_pi, r_pi = self.P.mean(axis=1), self.R.mean(axis=1)
        v = np.zeros(len(r_pi))
        v[live] = np.linalg.solve(
            np.eye(live.sum()) - gamma * P_pi[np.ix_(live, live)], r_pi[live])
        return v

    def random_episode(self, rng):
        """One episode of the uniform random policy from a random cell.
        Returns S_0..S_{T-1}, R_1..R_T and the terminal state S_T."""
        s = int(rng.choice(self.starts))
        states, rewards = [], []
        while not self.terminal[s]:
            a = rng.integers(4)
            s_next = min(int(np.searchsorted(self.cumulative[s, a],
                                             rng.random(), side="right")), 15)
            states.append(s)
            rewards.append(float(s_next == 15))   # 1 on reaching the goal
            s = s_next
        return states, rewards, s


if __name__ == "__main__":
    P, R, terminal = lake_model()
    print("p(s' | s = 14, a = right):",
          {int(s2): round(float(p), 3) for s2, p in enumerate(P[14, 2]) if p})
    for H in (10, 20, 50, 100, 200, 1000):
        V, policy = backward_recursion(P, R, H)
        print(f"  H = {H:4d}: best probability of reaching the goal {V[0, 0]:.4f}")
    V, policy = backward_recursion(P, R, 100)
    print("Optimal action in every cell, 100 steps left:")
    print("\n".join("  " + " ".join(row) for row in ARROWS[policy[0]].reshape(4, 4)))
    print("Uniform random policy, exact v_pi:")
    print(Lake().exact_values().reshape(4, 4).round(4))
