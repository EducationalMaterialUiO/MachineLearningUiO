"""Chapter 4: listing 2, from the section on gradient descent for ridge regression.

Extracted from doc/BookML/chapter4.tex.
"""

import numpy as np
n = 100
rng = np.random.default_rng(2024)
x = 2.0 * rng.random((n, 1))
y = 4.0 + 3.0 * x + rng.normal(size=(n, 1))
X = np.c_[np.ones((n, 1)), x]
lmbda = 0.001
theta = rng.normal(size=(2, 1))
gamma = 0.1
for k in range(1000):
    gradient = 2.0 * (X.T @ (X @ theta - y) / n + lmbda * theta)
    theta -= gamma * gradient

I = np.eye(X.shape[1])
theta_exact = np.linalg.solve(X.T @ X + n * lmbda * I, X.T @ y)
print("gradient descent:", theta.ravel())
print("closed form:     ", theta_exact.ravel())
