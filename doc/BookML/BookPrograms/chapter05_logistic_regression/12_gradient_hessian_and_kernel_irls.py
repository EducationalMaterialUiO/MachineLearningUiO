"""Chapter 5: listing 12, from the section on gradient hessian and kernel irls.

Extracted from doc/BookML/chapter5.tex.
"""

import numpy as np

def sigmoid(z):
    a = np.exp(-np.abs(z))
    return np.where(z >= 0, 1/(1+a), a/(1+a))

def gaussian_kernel(A, B, gamma):
    d2 = ((A*A).sum(axis=1)[:, None] + (B*B).sum(axis=1) - 2*A@B.T)
    return np.exp(-gamma * np.maximum(d2, 0.0))

def kernel_irls(K, y, lmbda, n_iter=100, tol=1e-13, jitter=1e-12):
    """Kernel logistic regression by Newton's method, Eq. (5.65).

    Each iteration is a kernel ridge regression, Eq. (3.84), on the working
    response z with the per-observation penalty lambda / W_ii.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    n = len(y)
    if K.shape != (n, n) or lmbda <= 0:
        raise ValueError("Need a square Gram matrix and positive penalty")
    alpha = np.zeros(n)
    for _ in range(n_iter):
        f = K @ alpha
        p = sigmoid(f)
        w = np.maximum(p * (1.0 - p), 1e-10)          # W_ii, Eq. (5.18)
        z = f + (y - p) / w                           # Eq. (5.64)
        new = np.linalg.solve(K + lmbda * np.diag(1.0 / w)
                              + jitter * np.eye(n), z)
        if np.linalg.norm(new - alpha) < tol:
            return new
        alpha = new
    raise RuntimeError("Kernel IRLS did not converge")


def kernel_logistic_predict(alpha, Xtrain, Xnew, gamma):
    """p(y=1|x) = sigma(sum_j alpha_j k(x_j, x))."""
    return sigmoid(gaussian_kernel(Xnew, Xtrain, gamma) @ alpha)

rng = np.random.default_rng(3)
points = rng.uniform(-2.5, 2.5, size=(120, 2))
labels = ((points**2).sum(axis=1) < 3).astype(float)
labels = np.where(rng.random(len(labels)) < .05, 1-labels, labels)
K = gaussian_kernel(points, points, .5)
alpha = kernel_irls(K, labels, 1.0)
prob = kernel_logistic_predict(alpha, points, points, .5)
print("Residual identity error:", np.max(np.abs(alpha - (labels-prob))))
