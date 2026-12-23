"""Dynamic programming for the controlled oscillator.

The model is known (it is the function `step` of oscillator.py), the horizon
is finite (H = 80) and gamma = 1, so the Bellman optimality equation is a
backward recursion in the time index,

    V_H(s) = 0,
    Q_t(s, a) = r(s, a) + V_{t+1}(s'(s, a)),      s' = next state,
    V_t(s) = max_a Q_t(s, a),

and the same recursion with an average over the actions of a fixed policy
instead of the maximum evaluates that policy.  The state (x, v) is continuous:
we store V_t on a grid and interpolate bilinearly at the next state.

Run:  python dp_oscillator.py
"""
import numpy as np
from oscillator import (HORIZON, DT, DAMPING, FORCES, TEST_BANK_SEED, step, initial_bank,
                        rollout, evaluate, POLICIES)


class Grid:
    """A uniform grid on [-L, L] x [-L, L] with bilinear interpolation."""

    def __init__(self, n=321, L=4.0):
        self.n, self.L = n, L
        self.axis = np.linspace(-L, L, n)
        self.h = self.axis[1] - self.axis[0]
        self.X, self.V = np.meshgrid(self.axis, self.axis, indexing="ij")

    def interpolate(self, table, x, v):
        """Value of the table at the points (x, v); points outside the grid
        are moved to its edge."""
        i = np.clip((np.asarray(x) + self.L) / self.h, 0, self.n - 1 - 1e-9)
        j = np.clip((np.asarray(v) + self.L) / self.h, 0, self.n - 1 - 1e-9)
        i0, j0 = i.astype(int), j.astype(int)
        a, b = i - i0, j - j0
        return ((1 - a) * (1 - b) * table[i0, j0] + a * (1 - b) * table[i0 + 1, j0]
                + (1 - a) * b * table[i0, j0 + 1] + a * b * table[i0 + 1, j0 + 1])


def action_values(grid, V_next, x, v):
    """Q_t(s, a) = r(s, a) + V_{t+1}(s') for the three forces at the
    points (x, v); V_{t+1} is interpolated on the grid."""
    q = []
    for f in FORCES:
        x1, v1, r = step(x, v, f)
        q.append(r + grid.interpolate(V_next, x1, v1))
    return np.stack(q, axis=-1)


def optimal_values(grid, horizon=HORIZON):
    """Backward recursion of the Bellman optimality equation.

    Returns V of shape [H+1, n, n]; V[t] is the best return obtainable
    from decision t on, and V[H] = 0.
    """
    V = np.zeros((horizon + 1, grid.n, grid.n))
    for t in range(horizon - 1, -1, -1):
        q = action_values(grid, V[t + 1], grid.X, grid.V)
        V[t] = q.max(axis=-1)
    return V


def policy_values(grid, probabilities, horizon=HORIZON):
    """Backward recursion of the Bellman expectation equation for a policy
    which chooses action a with probability probabilities(x, v, t)[..., a]."""
    V = np.zeros((horizon + 1, grid.n, grid.n))
    for t in range(horizon - 1, -1, -1):
        q = action_values(grid, V[t + 1], grid.X, grid.V)
        V[t] = (probabilities(grid.X, grid.V, t) * q).sum(axis=-1)
    return V


def greedy_policy(grid, V):
    """The time-dependent policy which is greedy with respect to V."""
    def policy(x, v, t, rng):
        return action_values(grid, V[t + 1], x, v).argmax(axis=-1)
    return policy


def uniform_probabilities(x, v, t):
    return np.full(np.shape(x) + (3,), 1.0 / 3.0)


# ------------------------------------------------ exact results (no grid)
# The dynamics are linear, s' = A s + B f with s = (x, v), and the cost of a
# step is quadratic, dt (s'^T W s' + 0.02 f^2).  Two value functions are then
# quadratic forms which can be computed without a grid.

def linear_model():
    A = np.array([[1 - DT**2, DT * (1 - DAMPING * DT)],
                  [-DT, 1 - DAMPING * DT]])
    B = np.array([DT**2, DT])
    W = np.diag([1.0, 0.1])
    return A, B, W


def random_policy_value(horizon=HORIZON):
    """v_pi(s) = -(s^T P s + c) at t = 0 for the uniform random policy.

    With E[f] = 0 and E[f^2] = 8/3 the Bellman expectation equation gives
    P_t = A^T (dt W + P_{t+1}) A and
    c_t = c_{t+1} + (8/3) (B^T (dt W + P_{t+1}) B + 0.02 dt).
    """
    A, B, W = linear_model()
    P, c = np.zeros((2, 2)), 0.0
    for t in range(horizon):
        M = DT * W + P
        c += (8.0 / 3.0) * (B @ M @ B + 0.02 * DT)
        P = A.T @ M @ A
    return P, c


def lqr(horizon=HORIZON):
    """The linear-quadratic regulator: the optimum if any real force
    were allowed.  Returns the gains K[t] (f_t = -K[t] @ s_t) and P_0,
    with the optimal return -(s^T P_0 s)."""
    A, B, W = linear_model()
    P, gains = np.zeros((2, 2)), []
    for t in range(horizon):             # backwards from t = H - 1
        M = DT * W + P
        K = (B @ M @ A) / (0.02 * DT + B @ M @ B)
        P = A.T @ M @ A - np.outer(K, B @ M @ A)
        gains.append(K)
    return np.array(gains[::-1]), P


def prefix_bound(bank, depth=6, horizon=HORIZON):
    """Upper bound per start. Restrict the first depth forces, relax the rest.

    Enumerates 3**depth prefixes. Use small depths for this teaching example.
    """
    if not 0 <= depth <= horizon:
        raise ValueError("Require 0 <= depth <= horizon")
    _, P = lqr(horizon - depth)
    x, v = np.asarray(bank, dtype=float).T
    x, v = x[:, None], v[:, None]
    total = np.zeros_like(x)
    for _ in range(depth):
        x, v, r = step(x[..., None], v[..., None], FORCES)
        total = (total[..., None] + r).reshape(len(bank), -1)
        x, v = x.reshape(total.shape), v.reshape(total.shape)
    cost = P[0, 0]*x*x + (P[0, 1] + P[1, 0])*x*v + P[1, 1]*v*v
    return (total - cost).max(axis=1)


def quantized_lqr_policy(gains):
    """The allowed force which is closest to the optimal linear feedback."""
    def policy(x, v, t, rng):
        desired = -(gains[t, 0] * np.atleast_1d(x) + gains[t, 1] * np.atleast_1d(v))
        return np.abs(desired[:, None] - FORCES).argmin(axis=1)
    return policy


if __name__ == "__main__":
    bank = initial_bank(256, TEST_BANK_SEED)
    print("Grid refinement (L = 4): mean of V_0 on the test starts, and the")
    print("return of the greedy policy simulated from the same starts")
    for n in (81, 161, 321, 641):
        grid = Grid(n)
        V = optimal_values(grid)
        v0 = grid.interpolate(V[0], bank[:, 0], bank[:, 1]).mean()
        e = evaluate(greedy_policy(grid, V), bank)
        print(f"  n = {n:4d}  h = {grid.h:.4f}  <V_0> = {v0:.4f}"
              f"  simulated = {e['mean_return']:.4f} ({e['stderr']:.4f})"
              f"  radius = {e['final_radius']:.3f}")
    grid = Grid(321)
    V = optimal_values(grid)
    print("Fixed policies on the same starts:")
    for name, policy in POLICIES.items():
        e = evaluate(policy, bank)
        print(f"  {name:20s} {e['mean_return']:.3f}")
    print("Action values Q_0((1, 0), a) with grid continuation:")
    q = action_values(grid, V[1], np.array([1.0]), np.array([0.0]))[0]
    for f, qa in zip(FORCES, q):
        print(f"  f = {f:+.0f}:  {qa:.4f}")
    print("... and with one decision left (t = 79):",
          np.round(action_values(grid, V[80], np.array([1.0]), np.array([0.0]))[0], 5))
    Vr = policy_values(grid, uniform_probabilities)
    print("Uniform random policy: mean of V_0 on the test starts",
          round(grid.interpolate(Vr[0], bank[:, 0], bank[:, 1]).mean(), 4),
          " at (1, 0):", round(float(grid.interpolate(Vr[0], 1.0, 0.0)), 4))
    print("Grid estimate: V_0(1, 0) =", round(float(grid.interpolate(V[0], 1.0, 0.0)), 4))
    P, c = random_policy_value()
    print("  exact (quadratic form): at (1, 0):", round(-(P[0, 0] + c), 4),
          " mean on the test starts:",
          round(-(np.einsum("ni,ij,nj->n", bank, P, bank).mean() + c), 4))
    gains, P0 = lqr()
    print("LQR (any real force): mean optimal return on the test starts",
          round(-np.einsum("ni,ij,nj->n", bank, P0, bank).mean(), 4),
          " gains at t = 0:", np.round(gains[0], 3), " at t = 79:", np.round(gains[-1], 3))
    e = evaluate(quantized_lqr_policy(gains), bank)
    print("Quantized LQR policy:", round(e["mean_return"], 4), "radius", round(e["final_radius"], 3))
