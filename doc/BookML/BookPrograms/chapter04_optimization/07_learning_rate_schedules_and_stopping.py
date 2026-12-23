"""Chapter 4: listing 7, from the section on learning rate schedules and stopping.

Extracted from doc/BookML/chapter4.tex.
"""

import numpy as np

def shuffled_batches(n, M, rng):
    """One epoch: every index once, in random order; the last batch may be smaller."""
    idx = rng.permutation(n)
    for k in range(0, n, M):
        yield idx[k:k + M]

def cost(theta, X, y):
    return np.mean((X @ theta - y)**2)

def gradient(theta, X, y):                     # mean over the rows handed in, Eq. (4.35)
    return (2.0 / len(y)) * X.T @ (X @ theta - y)

rng = np.random.default_rng(2026)
n, p, rho = 60_000, 20, 0.9
z = rng.normal(size=(n, p)); X = np.empty_like(z); X[:, 0] = z[:, 0]
for j in range(1, p):
    X[:, j] = rho * X[:, j - 1] + np.sqrt(1 - rho**2) * z[:, j]
y = X @ rng.normal(size=p) + rng.normal(size=n)
X_train, y_train, X_val, y_val = X[:50_000], y[:50_000], X[50_000:], y[50_000:]
mean, std = X_train.mean(axis=0), X_train.std(axis=0)      # training set only
X_train, X_val = (X_train - mean) / std, (X_val - mean) / std

M, gamma0, t0, max_epochs, patience = 32, 0.02, 1000.0, 100, 5
theta, t = np.zeros(p), 0
best_val, best_theta, waited = np.inf, theta.copy(), 0
for epoch in range(1, max_epochs + 1):
    for batch in shuffled_batches(len(y_train), M, rng):
        t += 1
        gamma = gamma0 * t0 / (t + t0)                     # Eq. (4.52)
        theta -= gamma * gradient(theta, X_train[batch], y_train[batch])
    val = cost(theta, X_val, y_val)
    if val < best_val - 1e-5:                              # early stopping on the validation cost
        best_val, best_theta, waited = val, theta.copy(), 0
    else:
        waited += 1
    print(f"epoch {epoch:2d}: gamma = {gamma:.1e}, "
          f"training cost {cost(theta, X_train, y_train):.4f}, validation cost {val:.4f}")
    if waited == patience:
        break
theta = best_theta.copy()
theta_ols = np.linalg.lstsq(X_train, y_train, rcond=None)[0]
print(f"stopped after {epoch} epochs; best validation cost {best_val:.4f} "
      f"(least-squares solution: {cost(theta_ols, X_val, y_val):.4f})")
