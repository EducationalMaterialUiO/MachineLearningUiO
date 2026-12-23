"""Chapter 6: listing 8, from the section on the primal view the hinge loss.

Extracted from doc/BookML/chapter6.tex.
"""

import numpy as np

def pegasos(X, y, lmbda=0.01, epochs=300, rng=None):
    """Unprojected stochastic subgradient method with a free intercept."""
    rng = np.random.default_rng(0) if rng is None else rng
    n, p = X.shape
    w, b, t = np.zeros(p), 0.0, 0
    for _ in range(epochs):
        for i in rng.permutation(n):
            t += 1
            gamma = 1.0 / (lmbda * t)
            if y[i] * (w @ X[i] + b) < 1:            # inside the margin
                w = (1 - gamma * lmbda) * w + gamma * y[i] * X[i]
                b += gamma * y[i]
            else:                                    # outside: only the penalty
                w = (1 - gamma * lmbda) * w
    return w, b

# Compare objectives on the same standardised training data.
from sklearn.datasets import make_blobs
from sklearn.svm import SVC as SklearnSVC
from sklearn.preprocessing import StandardScaler

X, labels = make_blobs(n_samples=120, centers=2, cluster_std=2.6, random_state=7)
X = StandardScaler().fit_transform(X)
y = 2 * labels - 1
reg = 0.01
ref = SklearnSVC(kernel="linear", C=1/(len(y)*reg), tol=1e-8).fit(X, y)

def report(w, b):
    margins = y * (X @ w + b)
    loss = np.maximum(0, 1 - margins).mean()
    print("%.6f %.4f" % (reg * (w @ w) / 2 + loss, np.mean(margins > 0)))

report(*pegasos(X, y, reg))
report(ref.coef_[0], ref.intercept_[0])
