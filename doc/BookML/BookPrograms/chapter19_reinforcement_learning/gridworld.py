"""Bellman equations and dynamic programming on a small grid world.

A 5 x 5 grid with obstacles and one goal cell.  Every move costs 0.04, the
move which enters the goal pays +1 and ends the episode, and a move into a
wall or an obstacle leaves the agent where it is.  The discount factor is
gamma = 0.95.  The model is stored as two arrays,

    P[s, a, s']  probability of landing in s' after action a in state s,
    R[s, a]      expected reward of that step,

which is all dynamic programming needs.

Run:  python gridworld.py
"""
import numpy as np

GRID = np.array([[0,  0, 0,  0, 1],
                 [0, -1, 0, -1, 0],
                 [0, -1, 0,  0, 0],
                 [0,  0, 0, -1, 0],
                 [0, -1, 0,  0, 0]])      # 0 free, -1 obstacle, 1 goal
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ARROWS = {"up": "^", "down": "v", "left": "<", "right": ">"}
GAMMA, STEP_REWARD, GOAL_REWARD = 0.95, -0.04, 1.0
N_ROWS, N_COLS = GRID.shape
GOAL = (0, 4)


def is_free(cell):
    row, col = cell
    return 0 <= row < N_ROWS and 0 <= col < N_COLS and GRID[row, col] != -1


def grid_step(state, action_name):
    """The environment as a function: (next_state, reward, done)."""
    if state == GOAL:
        return state, 0.0, True
    d_row, d_col = ACTIONS[action_name]
    proposed = (state[0] + d_row, state[1] + d_col)
    next_state = proposed if is_free(proposed) else state
    if next_state == GOAL:
        return next_state, GOAL_REWARD, True
    return next_state, STEP_REWARD, False


def build_model():
    """Tabulate the model: states are numbered row * N_COLS + col."""
    n_s, n_a = GRID.size, len(ACTIONS)
    P, R = np.zeros((n_s, n_a, n_s)), np.zeros((n_s, n_a))
    for row in range(N_ROWS):
        for col in range(N_COLS):
            s = row * N_COLS + col
            if not is_free((row, col)) or (row, col) == GOAL:
                continue                      # no transitions out of these
            for a, name in enumerate(ACTIONS):
                (r2, c2), reward, done = grid_step((row, col), name)
                R[s, a] = reward
                if not done:                  # the goal is terminal: value 0
                    P[s, a, r2 * N_COLS + c2] = 1.0
    return P, R


def evaluate_policy_exact(P, R, pi, gamma=GAMMA):
    """Solve the Bellman equation v = r_pi + gamma P_pi v."""
    r_pi = (pi * R).sum(axis=1)
    P_pi = np.einsum("sa,sat->st", pi, P)
    return np.linalg.solve(np.eye(len(r_pi)) - gamma * P_pi, r_pi)


def evaluate_policy_iteratively(P, R, pi, gamma=GAMMA, tol=1e-10):
    """v_{k+1} = r_pi + gamma P_pi v_k from v_0 = 0; returns all iterates."""
    r_pi = (pi * R).sum(axis=1)
    P_pi = np.einsum("sa,sat->st", pi, P)
    v, iterates = np.zeros(len(r_pi)), []
    while True:
        iterates.append(v)
        v_new = r_pi + gamma * P_pi @ v
        if np.abs(v_new - v).max() < tol:
            return np.array(iterates + [v_new])
        v = v_new


def greedy(P, R, v, gamma=GAMMA):
    """The deterministic policy which is greedy with respect to v."""
    q = R + gamma * P @ v
    pi = np.zeros_like(R)
    pi[np.arange(len(v)), q.argmax(axis=1)] = 1.0
    return pi


def policy_iteration(P, R, gamma=GAMMA):
    """Evaluate exactly, improve greedily, repeat until stable."""
    pi = np.full(R.shape, 1.0 / R.shape[1])      # uniform random
    history = []
    while True:
        v = evaluate_policy_exact(P, R, pi, gamma)
        history.append(v)
        new_pi = greedy(P, R, v, gamma)
        if np.array_equal(new_pi, pi):
            return pi, v, history
        pi = new_pi


def value_iteration(P, R, gamma=GAMMA, tol=1e-6):
    """Iterate v(s) <- max_a [R(s,a) + gamma sum_s' P(s,a,s') v(s')]
    from v = 0 until the largest change is below tol."""
    v, history = np.zeros(R.shape[0]), []
    while True:
        history.append(v)
        v_new = (R + gamma * P @ v).max(axis=1)
        if np.abs(v_new - v).max() < tol:
            return v_new, history + [v_new]
        v = v_new


def show_grid(v, pi=None):
    """Print the values (and the greedy arrows) as a grid."""
    names = list(ACTIONS)
    for row in range(N_ROWS):
        cells = []
        for col in range(N_COLS):
            s = row * N_COLS + col
            if (row, col) == GOAL:
                cells.append("   G   ")
            elif GRID[row, col] == -1:
                cells.append("  ###  ")
            else:
                arrow = ARROWS[names[pi[s].argmax()]] if pi is not None else " "
                cells.append(f"{v[s]:5.2f} {arrow}")
        print("  " + " | ".join(cells))


def grid_rollout(pi, start=(4, 0), gamma=GAMMA, max_steps=30):
    """Follow the deterministic policy pi; returns the path and the return."""
    names, state, path, g, discount = list(ACTIONS), start, [start], 0.0, 1.0
    for _ in range(max_steps):
        state, reward, done = grid_step(state, names[pi[state[0] * N_COLS + state[1]].argmax()])
        path.append(state)
        g += discount * reward
        discount *= gamma
        if done:
            break
    return path, g


if __name__ == "__main__":
    P, R = build_model()
    uniform = np.full(R.shape, 0.25)
    v_exact = evaluate_policy_exact(P, R, uniform)
    iterates = evaluate_policy_iteratively(P, R, uniform)
    print("Uniform random policy, v_pi (linear solve):")
    show_grid(v_exact)
    print(f"  iterative evaluation: {len(iterates) - 1} sweeps to 1e-10;",
          "error after 10, 50, 100 sweeps:",
          [f"{np.abs(iterates[k] - v_exact).max():.1e}" for k in (10, 50, 100)])
    pi, v, history = policy_iteration(P, R)
    print(f"Policy iteration: {len(history)} evaluations.  Optimal values and policy:")
    show_grid(v, pi)
    v_vi, hist_vi = value_iteration(P, R)
    print(f"Value iteration: {len(hist_vi) - 1} sweeps to 1e-6;",
          f"max difference from policy iteration {np.abs(v_vi - v).max():.1e}")
    path, g = grid_rollout(pi)
    print("Greedy rollout from (4, 0):", path, f" return {g:.3f}")
