"""Chapter 1: listing 12, from the section on principal component analysis.

Extracted from doc/BookML/chapter1.tex.
"""

import numpy as np

def pca(X, n_components=None):
    """Principal component analysis through the SVD of the centred data.

    Returns the scores T, the principal directions V, and the explained
    variance ratio of each component.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) < 2 or X.shape[1] == 0:
        raise ValueError("need two observations and at least one feature")
    if np.all(X == X[0]):
        raise ValueError("no variance to explain")
    Xc = X - X.mean(axis=0)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    explained = s**2 / np.sum(s**2)
    k = n_components if n_components is not None else len(s)
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= len(s):
        raise ValueError("invalid component count")
    T = U[:, :k] * s[:k]                         # scores = Xc @ V
    return T, Vt[:k].T, explained[:k]

rng = np.random.default_rng(2024)
X = rng.multivariate_normal([0., 0.], [[3., 2.], [2., 2.]], size=600)
T, V, ratios = pca(X)
print("explained variance fractions:", ratios)
np.testing.assert_allclose(T @ V.T, X - X.mean(axis=0), atol=1.e-12)
