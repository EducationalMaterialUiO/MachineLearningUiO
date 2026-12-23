"""Chapter 5: listing 4, from the section on optimising the cross entropy.

Extracted from doc/BookML/chapter5.tex.
"""

import numpy as np

def sigmoid(z):
    """Numerically stable logistic function, Eq. (5.3)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z, dtype=float)
    pos, neg = z >= 0, z < 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[neg])                       # avoids overflow for z << 0
    out[neg] = ez / (1.0 + ez)
    return out


def logreg_newton(X, y, n_iter=50, tol=1e-10, ridge=0.0, damping=1e-8):
    """Summed loss plus ridge/2 times the squared slope norm.
    X includes an initial column of ones. Damping affects only the solve.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    n, p = X.shape
    if len(y) != n or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected both binary classes and one label per row")
    if ridge < 0 or damping < 0 or not np.all(X[:, 0] == 1):
        raise ValueError("Check intercept, ridge and damping")
    penalty = np.r_[0., np.full(p-1, ridge)]
    def objective(w):
        return np.logaddexp(0., (1-2*y)*(X @ w)).sum() + (penalty*w) @ w/2
    theta = np.zeros(p)
    for it in range(n_iter):
        prob = sigmoid(X @ theta)
        g = X.T @ (prob - y) + penalty * theta
        W = prob * (1.0 - prob)
        H = X.T @ (W[:, None] * X) + np.diag(penalty + damping)
        step = np.linalg.solve(H, g)
        if np.linalg.norm(step) < tol:
            return theta, it + 1
        scale = 1.0
        while objective(theta-scale*step) > objective(theta)-1e-4*scale*(g @ step):
            scale *= 0.5
            if scale < 1e-12:
                raise RuntimeError("Line search failed")
        theta -= scale * step
    raise RuntimeError("Iteration limit reached. Check for separation.")
