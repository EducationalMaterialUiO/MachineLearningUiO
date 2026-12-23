"""Control of a heated rod: a PDE as the environment (week 10).

The temperature u(x, t) of a rod of length 1 follows the heat equation

    du/dt = kappa d2u/dx2 + b(x) a(t),      u(0, t) = u(1, t) = 0,

with a heater around x = 0.2 whose power a(t) is the action.  The rod starts
cold.  The target u*(x) is the steady profile for the power a = 1, with its
peak normalized to 1.  The cost of an episode of 100 steps is

    J = sum_t dt [ integral (u - u*)^2 dx + LAMBDA (a_t - 1)^2 ].

The "truth" is a finite-difference solver with 39 interior grid points.  The agent
sees five sensors.  We compare

    hold        the constant power a = 1 (open loop)
    lqr         full-field Riccati feedback clipped to the power bounds
    surrogate   a linear model of the five sensor readings, fitted to a few
                episodes of data, and the optimal feedback for that model
    search      a Gaussian search over feedback gains, with the solver as the
                environment (model-free)

and a one-step temperature filter based on a noisy sensor model.

Run:  python rod.py     (prints the numbers quoted on the slides)
"""
import numpy as np

N, KAPPA, DT, STEPS, LAMBDA = 39, 0.1, 0.02, 100, 0.01
A_MAX, U_MAX = 4.0, 1.05
X_ROD = np.arange(1, N + 1) / (N + 1)
DX = 1.0 / (N + 1)
SENSORS = np.array([3, 7, 15, 23, 31])                   # x = 0.1, 0.2, 0.4, 0.6, 0.8
HEATER = 1                                               # the sensor at the heater
SENSOR_WEIGHTS = np.array([0.15, 0.15, 0.2, 0.2, 0.3])   # lengths of rod per sensor


def solver(kappa=KAPPA, n=N):
    """One implicit Euler step u' = A u + B a, and the target profile."""
    if not np.isfinite(kappa) or kappa <= 0 or n < 1:
        raise ValueError("positive conductivity and interior grid size required")
    x = np.arange(1, n + 1) / (n + 1)
    lap = (np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1) + np.diag(np.ones(n - 1), -1)) * (n + 1)**2
    b = np.exp(-0.5 * ((x - 0.2) / 0.05)**2)
    steady = np.linalg.solve(-kappa * lap, b)
    b = b / steady.max()                                 # the power a = 1 gives a peak of 1
    A = np.linalg.solve(np.eye(n) - DT * kappa * lap, np.eye(n))
    return A, A @ b * DT, steady / steady.max()


A_TRUE, B_TRUE, TARGET = solver()


def simulate(policy, rng=None, noise=0.005, record=False):
    """One episode on the solver.  policy(t, y, u) returns the power; y are
    the sensor readings (with noise), u the full field (for the reference
    only).  Returns the cost and the highest temperature reached."""
    rng = rng or np.random.default_rng(0)
    u, cost, peak, history = np.zeros(N), 0.0, 0.0, []
    for t in range(STEPS):
        y = u[SENSORS] + noise * rng.standard_normal(len(SENSORS))
        a = float(np.clip(policy(t, y, u), 0.0, A_MAX))
        u = A_TRUE @ u + B_TRUE * a
        cost += DT * (DX * np.sum((u - TARGET)**2) + LAMBDA * (a - 1.0)**2)
        peak = max(peak, u.max())
        history.append((y, a, u.copy()))
    return (cost, peak, history) if record else (cost, peak)


def riccati(A, B, Q, steps=STEPS):
    """Finite-horizon LQR for z' = A z + B a with the cost
    sum_t DT [z_{t+1}^T Q z_{t+1} + LAMBDA a_t^2]: the gains K_t (a_t = -K_t z_t)."""
    P, gains = np.zeros_like(Q), []
    for _ in range(steps):
        S = Q + P                                        # cost of the next state, DT divided out
        K = (B @ S @ A) / (LAMBDA + B @ S @ B)
        gains.append(K)
        closed = A - np.outer(B, K)
        P = closed.T @ S @ closed + LAMBDA * np.outer(K, K)
    return gains[::-1]


def lqr_policy():
    """Full-state unconstrained LQR. simulate clips the proposed power."""
    gains = riccati(A_TRUE, B_TRUE, DX * np.eye(N))
    return lambda t, y, u: 1.0 - gains[t] @ (u - TARGET)


def box_reference():
    """Verify the optimum with only power bounds for this cold-start rod.

    Stack the post-step fields as M @ actions. Use the saturated steps
    of the clipped LQR trajectory to propose an active set, solve the
    free equations, then check the KKT conditions independently.
    """
    response = np.zeros((STEPS, N, STEPS))
    for t in range(STEPS):
        if t:
            response[t] = A_TRUE @ response[t - 1]
        response[t, :, t] = B_TRUE
    M = response.reshape(-1, STEPS)
    goal = np.tile(TARGET, STEPS)
    H = DX * (M.T @ M) + LAMBDA * np.eye(STEPS)
    b = DX * (M.T @ goal) + LAMBDA

    def cost(a):
        return float(DT * (DX * np.sum((M @ a - goal)**2)
                           + LAMBDA * np.sum((a - 1.0)**2)))

    relaxed = np.linalg.solve(H, b)
    history = simulate(lqr_policy(), record=True)[2]
    clipped = np.array([row[1] for row in history])
    free = (clipped > 0.0) & (clipped < A_MAX)
    a = clipped.copy()
    rhs = b[free] - H[np.ix_(free, ~free)] @ a[~free]
    a[free] = np.linalg.solve(H[np.ix_(free, free)], rhs)
    gradient = H @ a - b                     # gradient divided by 2 DT
    residual = float(np.max(np.abs(a - np.clip(a - gradient, 0.0, A_MAX))))
    if residual > 1e-10 or not np.allclose(a, clipped, atol=1e-10, rtol=0):
        raise ValueError("Clipped LQR failed the power-constrained optimality check")
    return cost(relaxed), cost(a), a, residual


def excitation(rng):
    """A random power, constant over random stretches: data for the surrogate."""
    levels = np.repeat(rng.uniform(0.0, 3.0, STEPS), rng.integers(3, 12, STEPS))[:STEPS]
    return lambda t, y, u: levels[t]


def fit_surrogate(episodes, seed=0):
    """Least squares for z' = A z + B (a - 1) in the sensor readings
    z = y - y*, from `episodes` episodes with random power."""
    if episodes < 1:
        raise ValueError("at least one excitation episode required")
    rng = np.random.default_rng(seed)
    rows, targets = [], []
    for _ in range(episodes):
        history = simulate(excitation(rng), rng, record=True)[2]
        for (y, a, _), (y_next, _, _) in zip(history[:-1], history[1:]):
            rows.append(np.r_[y - TARGET[SENSORS], a - 1.0])
            targets.append(y_next - TARGET[SENSORS])
    theta = np.linalg.lstsq(np.array(rows), np.array(targets), rcond=None)[0]
    return theta[:-1].T, theta[-1]


def power_limit(model, z, margin=0.0):
    """The largest power for which the model predicts a temperature of at
    most U_MAX - margin at the heater after the next step."""
    A, B = model
    if not np.isfinite(B[HEATER]) or B[HEATER] <= 0:
        raise ValueError("power cap assumes a positive heater response")
    # A negative cap means that even zero power cannot meet the prediction.
    return 1.0 + (U_MAX - margin - TARGET[SENSORS][HEATER] - A[HEATER] @ z) / B[HEATER]


def surrogate_policy(model, safe=False, margin=0.0):
    """Riccati feedback for the surrogate (A, B).  With safe=True the power
    is cut back whenever the surrogate predicts a temperature above the
    limit: a safety filter."""
    gains = riccati(model[0], model[1], np.diag(SENSOR_WEIGHTS))

    def policy(t, y, u):
        z = y - TARGET[SENSORS]
        a = 1.0 - gains[t] @ z
        return min(a, power_limit(model, z, margin)) if safe else a
    return policy


def gain_policy(K, model=None, margin=0.0):
    """A constant feedback gain on the five sensors, with the safety filter
    if a model is given."""
    def policy(t, y, u):
        z = y - TARGET[SENSORS]
        a = 1.0 - K @ z
        return a if model is None else min(a, power_limit(model, z, margin))
    return policy


def policy_search(updates=40, batch=16, alpha=0.2, sigma=(1.0, 0.1), penalty=0.0, model=None,
                  margin=0.0, seed=0):
    """Gaussian search over a constant gain K. Standardizing costs in the
    same batch makes this a scaled search direction. Every cost comes
    from one episode on the solver.  `penalty` charges
    for a peak temperature above the limit.  Returns K, the cost and the
    peak of the mean after every update, and the number of training
    episodes in which the limit was exceeded."""
    rng = np.random.default_rng(seed)
    mu, curve, unsafe = np.zeros(len(SENSORS)), [], 0
    for k in range(updates):
        s = sigma[0] * (sigma[1] / sigma[0])**(k / max(updates - 1, 1))
        noise = rng.standard_normal((batch, len(mu)))
        runs = np.array([simulate(gain_policy(mu + s * e, model, margin), rng) for e in noise])
        unsafe += int(np.sum(runs[:, 1] > U_MAX))
        costs = runs[:, 0] + penalty * np.maximum(runs[:, 1] - U_MAX, 0.0)
        z = -(costs - costs.mean()) / (costs.std() + 1e-12)
        mu = mu + alpha * s * (z[:, None] * noise).mean(axis=0) * np.sqrt(batch)
        curve.append(simulate(gain_policy(mu, model, margin)))
    return mu, np.array(curve), unsafe


if __name__ == "__main__":
    relaxed, boxed, a, residual = box_reference()
    print(f"Unrestricted cost {relaxed:.8f}, power-bounded cost {boxed:.8f}, "
          f"KKT residual {residual:.2g}, first four powers {a[:4]}")
    hold = simulate(lambda t, y, u: 1.0)
    best = simulate(lqr_policy())
    print(f"Cost of an episode and highest temperature (limit {U_MAX}):")
    print(f"  hold a = 1                     cost {hold[0]:.4f}   peak {hold[1]:.3f}")
    print(f"  clipped LQR, full field    cost {best[0]:.4f}   peak {best[1]:.3f}")
    print("Surrogate fitted to n episodes of data (20 data sets): cost and peak without filter;")
    print("with the safety filter and a margin of 0, 0.03: cost, highest peak, data sets with the")
    print("limit exceeded")
    for n in (1, 2, 5, 20):
        rows = []
        for seed in range(20):
            model = fit_surrogate(n, seed)
            rows.append(simulate(surrogate_policy(model)) + simulate(surrogate_policy(model, True))
                        + simulate(surrogate_policy(model, True, 0.03)))
        r = np.array(rows)
        print(f"  n = {n:2d}: {r[:, 0].mean():.4f} {r[:, 1].mean():.3f} | margin 0: {r[:, 2].mean():.4f} "
              f"{r[:, 3].max():.3f} {np.sum(r[:, 3] > U_MAX):2d} of 20 | margin 0.03: {r[:, 4].mean():.4f} "
              f"{r[:, 5].max():.3f} {np.sum(r[:, 5] > U_MAX):2d} of 20")
    model = fit_surrogate(5, 0)
    history = simulate(surrogate_policy(model, True), record=True)[2]
    fields = np.array([h[2] for h in history])
    t = int(fields.max(axis=1).argmax())
    print(f"  margin 0, n = 5: the peak {fields.max():.3f} is at x = {X_ROD[fields[t].argmax()]:.3f}; the "
          f"true field at x = {X_ROD[SENSORS[HEATER]]:.1f} reaches {fields[:, SENSORS[HEATER]].max():.3f}")
    print("Model-free search for a constant gain (5 seeds, 40 updates of 16 episodes): cost after")
    print("5, 10, 20, 40 updates; peak at the end; training episodes above the limit (of 640)")
    for label, kwargs in (("no constraint", {}), ("penalty 10", dict(penalty=10.0)),
                          ("filter, margin 0.03", dict(model=model, margin=0.03)),
                          ("filter, margin 0.05", dict(model=model, margin=0.05))):
        runs = [policy_search(seed=s, **kwargs) for s in range(5)]
        curves = np.array([r[1] for r in runs])
        print(f"  {label:20s} " + " ".join(f"{curves[:, i, 0].mean():.4f}" for i in (4, 9, 19, 39))
              + f"   peak {curves[:, -1, 1].mean():.3f}   unsafe {np.mean([r[2] for r in runs]):.0f}")
