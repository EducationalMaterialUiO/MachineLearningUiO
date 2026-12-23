"""Chapter 3: listing 2, from the section on ordinary least squares.

Extracted from doc/BookML/chapter3.tex.
"""

import numpy as np

def ols(X, y):
    """Ordinary least squares through the SVD -- never the normal equations."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    cutoff = max(X.shape) * np.finfo(s.dtype).eps * s.max()
    keep = s > cutoff
    return (Vt[keep].T / s[keep]) @ (U[:, keep].T @ y)


def ols_normal_equations(X, y):
    """The textbook formula.  Shown for comparison; do not use it."""
    return np.linalg.pinv(X.T @ X) @ X.T @ y
