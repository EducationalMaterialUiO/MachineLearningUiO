"""Chapter 11: listing 1, from the section on implementation and verification.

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
