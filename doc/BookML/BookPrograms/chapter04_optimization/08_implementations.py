"""Chapter 4: listing 8, from the section on implementations.

Extracted from doc/BookML/chapter4.tex.
"""

import numpy as np

def make_batches(n, batch_size, rng):
    """Shuffle the indices and split them into minibatches."""
    idx = rng.permutation(n)
    return [idx[i:i + batch_size] for i in range(0, n, batch_size)]

def sgd_adaptive(X, y, method="adam", n_epochs=100, batch_size=10,
                 gamma=0.01, beta=0.9, rho=0.99,
                 beta1=0.9, beta2=0.999, eps=1e-8, rng=None):
    """Stochastic gradient descent with the optimisers of this chapter.

    method is one of "plain", "momentum", "adagrad", "rmsprop", "adam".
    """
    rng = np.random.default_rng() if rng is None else rng
    n, p = X.shape
    if n == 0 or batch_size <= 0:
        raise ValueError("Need data and a positive batch size")
    y = np.asarray(y).reshape(n, 1)
    theta = rng.normal(size=(p, 1))

    change = np.zeros((p, 1))          # momentum velocity, Eq. (4.28)
    r = np.zeros((p, 1))               # accumulated second moment
    m = np.zeros((p, 1))               # first moment, Eq. (4.67)
    t = 0

    for epoch in range(n_epochs):
        for batch in make_batches(n, batch_size, rng):
            t += 1
            Xb, yb = X[batch], y[batch]
            g = (2.0 / len(batch)) * Xb.T @ (Xb @ theta - yb)

            if method == "plain":
                update = gamma * g
            elif method == "momentum":
                change = gamma * g + beta * change
                update = change
            elif method == "adagrad":
                r += g * g                                   # Eq. (4.58)
                update = gamma * g / (np.sqrt(r) + eps)        # Eq. (4.61)
            elif method == "rmsprop":
                r = rho * r + (1 - rho) * g * g              # Eq. (4.63)
                update = gamma * g / (np.sqrt(r) + eps)        # Eq. (4.64)
            elif method == "adam":
                m = beta1 * m + (1 - beta1) * g              # Eq. (4.67)
                r = beta2 * r + (1 - beta2) * g * g          # Eq. (4.68)
                m_hat = m / (1 - beta1**t)                   # Eq. (4.70)
                r_hat = r / (1 - beta2**t)
                update = gamma * m_hat / (np.sqrt(r_hat) + eps)
            else:
                raise ValueError(f"unknown method {method}")

            theta -= update

    return theta

n = 100
rng = np.random.default_rng(2024)
x = 2.0 * rng.random((n, 1))
y = 4.0 + 3.0 * x + rng.normal(size=(n, 1))
X = np.c_[np.ones((n, 1)), x]
for method in ("plain", "momentum", "adagrad", "rmsprop", "adam"):
    costs = []
    for rate in (0.01, 0.1, 0.5):
        fitted = sgd_adaptive(X, y, method, gamma=rate,
                              rng=np.random.default_rng(7))
        costs.append(np.mean((X @ fitted - y)**2))
    print(method, np.round(costs, 5))
