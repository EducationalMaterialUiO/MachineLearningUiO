"""A Gaussian process as a surrogate with an uncertainty, and the choice of
the next experiment (week 8, exercise 5).

An unknown response f(x) can be measured, with noise, at points which we
choose; every measurement is expensive.  A Gaussian process with the kernel
k(x, x') = exp(-(x - x')^2 / (2 l^2)) gives, for inputs X with observations
y, the posterior mean and variance at a new point x*,

    mu(x*)      = k*^T (K + s^2 I)^{-1} y,
    sigma^2(x*) = k(x*, x*) - k*^T (K + s^2 I)^{-1} k*.

Uncertainty sampling measures next where sigma is largest.  This is active
learning: an action chosen for the information which it gives.

Run:  python gp.py
"""
import numpy as np

NOISE = 0.08


def response(x):
    """The function which the experiment measures (unknown to the agent)."""
    return np.sin(2.8 * np.asarray(x)) + 0.18 * np.asarray(x)


def rbf_kernel(a, b, length=0.48):
    return np.exp(-0.5 * ((np.asarray(a)[:, None] - np.asarray(b)[None, :]) / length)**2)


def gp_predict(x_obs, y_obs, x_query, noise=NOISE):
    """Posterior mean and standard deviation at the query points."""
    K = rbf_kernel(x_obs, x_obs) + noise**2 * np.eye(len(x_obs))
    k_star = rbf_kernel(x_obs, x_query)
    mean = k_star.T @ np.linalg.solve(K, y_obs)
    variance = 1.0 - np.sum(k_star * np.linalg.solve(K, k_star), axis=0)
    return mean, np.sqrt(np.maximum(variance, 1e-12))


def design(rule, n_points=12, seed=0, grid=np.linspace(-2.2, 2.2, 441), return_data=False):
    """Choose n_points measurements by a rule and return the points and the
    RMS error of the posterior mean on the grid after each of them.
    With return_data=True also return the actual noisy measurements.

    "uncertainty"  the next point is where the posterior std is largest
    "uniform"      equally spaced points, measured from left to right
    "random"       points drawn uniformly at random"""
    if rule not in ("uniform", "random", "uncertainty") or n_points < 1:
        raise ValueError("choose a valid design and a positive measurement count")
    rng = np.random.default_rng(seed)
    planned = {"uniform": np.linspace(grid[0], grid[-1], n_points),
               "random": rng.uniform(grid[0], grid[-1], n_points)}
    x_obs, y_obs, errors = np.array([0.0]), None, []
    for k in range(n_points):
        if rule in planned:
            x_new = planned[rule][k]
        elif k == 0:
            x_new = 0.0
        else:
            x_new = grid[gp_predict(x_obs, y_obs, grid)[1].argmax()]
        x_obs = np.array([x_new]) if k == 0 else np.append(x_obs, x_new)
        y_new = response(x_new) + NOISE * rng.normal()
        y_obs = np.array([y_new]) if k == 0 else np.append(y_obs, y_new)
        mean, _ = gp_predict(x_obs, y_obs, grid)
        errors.append(float(np.sqrt(np.mean((mean - response(grid))**2))))
    if return_data:
        return x_obs, np.array(errors), y_obs
    return x_obs, np.array(errors)


if __name__ == "__main__":
    print("RMS error of the surrogate after 4, 8 and 12 measurements, mean of 50 seeds:")
    for rule in ("uncertainty", "uniform", "random"):
        e = np.mean([design(rule, seed=s)[1] for s in range(50)], axis=0)
        print(f"  {rule:12s} {e[3]:.3f}  {e[7]:.3f}  {e[11]:.3f}")
