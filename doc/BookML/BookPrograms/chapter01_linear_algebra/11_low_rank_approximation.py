"""Chapter 1: listing 11, from the section on low rank approximation.

Extracted from doc/BookML/chapter1.tex.
"""

import numpy as np

def truncated_svd(X, chi):
    """Return the approximation and fraction of squared norm retained."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    if not isinstance(chi, (int, np.integer)) or not 0 <= chi <= len(s):
        raise ValueError("invalid rank")
    if not np.any(s):
        raise ValueError("retained fraction undefined for zero matrix")
    X_chi = (U[:, :chi] * s[:chi]) @ Vt[:chi]
    retained = np.sum(s[:chi]**2) / np.sum(s**2)
    return X_chi, retained

n, p, chi = 256, 256, 20
print("fraction stored:", chi * (n + p + 1) / (n * p))
X = np.diag([4., 3., 1.])
approx, retained = truncated_svd(X, 2)
print("retained fraction:", retained)
np.testing.assert_allclose(np.linalg.norm(X - approx), 1.)
