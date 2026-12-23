"""Chapter 1: listing 6, from the section on the covariance matrix.

Extracted from doc/BookML/chapter1.tex.
"""

import numpy as np

rng = np.random.default_rng(2024)
n = 100
x = rng.normal(size=n)
y = 4.0 + 3.0 * x + rng.normal(size=n)
z = x**3 + rng.normal(size=n)

# np.cov expects variables in rows, so stack the three vectors vertically
W = np.vstack((x, y, z))
Sigma = np.cov(W)                                 # 3 x 3 covariance matrix
print(Sigma)

eigvals, eigvecs = np.linalg.eigh(Sigma)          # eigh: symmetric matrices
print(eigvals)
print(eigvals / np.sum(eigvals))                  # fraction of variance each
