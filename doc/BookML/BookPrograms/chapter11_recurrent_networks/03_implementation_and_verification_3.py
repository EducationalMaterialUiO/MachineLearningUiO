"""Chapter 11: listing 3, from the section on implementation and verification.

Extracted from doc/BookML/chapter11.tex.
"""

import numpy as np

def init_rnn(n_in, n_h, n_out, rng=None, scale=None):
    """Fan-in scaling; scale overrides the recurrent one."""
    rng = np.random.default_rng(0) if rng is None else rng
    s = np.sqrt(1.0 / n_h) if scale is None else scale
    return {"U": rng.normal(0, np.sqrt(1.0 / n_in), (n_h, n_in)),
            "W": rng.normal(0, s, (n_h, n_h)),
            "V": rng.normal(0, np.sqrt(1.0 / n_h), (n_out, n_h)),
            "b": np.zeros(n_h), "c": np.zeros(n_out)}


def forward(p, X, h0=None):
    """X has shape (T, n_in).  Returns outputs (T, n_out) and the cache.

    a_t = U x_t + W h_{t-1} + b,   h_t = tanh(a_t),   yhat_t = V h_t + c
    """
    T = X.shape[0]
    n_h = p["W"].shape[0]
    H = np.zeros((T + 1, n_h))              # H[0] is the initial state h^(0)
    if h0 is not None:
        H[0] = h0
    A = np.zeros((T, n_h))
    Y = np.zeros((T, p["V"].shape[0]))
    for t in range(T):
        A[t] = p["U"] @ X[t] + p["W"] @ H[t] + p["b"]
        H[t + 1] = np.tanh(A[t])
        Y[t] = p["V"] @ H[t + 1] + p["c"]
    return Y, (X, A, H)


def mse(Y, target):
    if target.shape != Y.shape:
        raise ValueError("Targets must have shape (T, n_out)")
    return 0.5 * np.mean(np.sum((Y - target) ** 2, axis=1))

def bptt(p, cache, Y, target, return_norms=False):
    """Gradients of Eq. (11.5) by the recursion (11.20)."""
    X, A, H = cache
    T = X.shape[0]
    g = {k: np.zeros_like(v) for k, v in p.items()}
    if target.shape != Y.shape:
        raise ValueError("Targets must have shape (T, n_out)")
    dY = (Y - target) / T                    # dL/dyhat_t for the cost (11.5)
    dh_next = np.zeros(p["W"].shape[0])
    norms = []
    for t in reversed(range(T)):
        g["V"] += np.outer(dY[t], H[t + 1])
        g["c"] += dY[t]
        dh = p["V"].T @ dY[t] + dh_next      # Eq. (11.20)
        da = (1.0 - H[t + 1] ** 2) * dh      # through tanh
        g["U"] += np.outer(da, X[t])
        g["W"] += np.outer(da, H[t])
        g["b"] += da
        dh_next = p["W"].T @ da
        if return_norms:
            norms.append(np.linalg.norm(dh))
    return (g, norms[::-1]) if return_norms else g

def clip(g, theta):
    """Rescale the whole gradient if its norm exceeds theta."""
    if theta <= 0:
        raise ValueError("The clipping threshold must be positive")
    n = np.sqrt(sum(np.sum(v ** 2) for v in g.values()))
    if n > theta:
        for k in g:
            g[k] *= theta / n
    return g, n


rng = np.random.default_rng(11)
p = init_rnn(2, 4, 1, rng)
X = rng.normal(size=(6, 2))
target = rng.normal(size=(6, 1))
Y, cache = forward(p, X)
grad = bptt(p, cache, Y, target)

# Perturb a shared weight at every time step.
def loss_at(delta):
    W = p["W"].copy()
    W[0, 1] += delta
    return mse(forward(dict(p, W=W), X)[0], target)

eps = 1.e-5
fd = (loss_at(eps) - loss_at(-eps)) / (2 * eps)
np.testing.assert_allclose(fd, grad["W"][0, 1], atol=1.e-8)
clipped, before = clip(grad, 0.1)
after = np.sqrt(sum(np.sum(v**2) for v in clipped.values()))
np.testing.assert_allclose(after, min(before, 0.1))
print("Gradient norms before and after clipping:", before, after)
