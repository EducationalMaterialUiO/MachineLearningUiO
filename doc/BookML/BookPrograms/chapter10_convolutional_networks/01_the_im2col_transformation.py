"""Chapter 10: listing 1, from the section on the im2col transformation.

Extracted from doc/BookML/chapter10.tex.
"""

import numpy as np

def pad2d(X, P):
    """Zero-pad the two spatial axes of X with shape (N, C, H, W)."""
    if P == 0:
        return X
    return np.pad(X, ((0, 0), (0, 0), (P, P), (P, P)), mode="constant")


def im2col(X, F, S, P):
    """Rearrange every F x F patch of X into a column, Eq. (10.34).

    X has shape (N, C, H, W); the result has shape (N, C*F*F, H2*W2) with
    H2 = (H - F + 2*P)//S + 1, so that a convolution becomes one matrix product.
    """
    N, C, H, W = X.shape
    H2 = (H - F + 2 * P) // S + 1
    W2 = (W - F + 2 * P) // S + 1
    Xp = pad2d(X, P)
    cols = np.empty((N, C * F * F, H2 * W2), dtype=X.dtype)
    for i in range(F):
        for j in range(F):
            patch = Xp[:, :, i:i + S * H2:S, j:j + S * W2:S]      # (N,C,H2,W2)
            cols[:, (i * F + j)::F * F, :] = patch.reshape(N, C, -1)
    return cols


def col2im(cols, X_shape, F, S, P):
    """Adjoint of im2col: scatter columns back, accumulating overlaps."""
    N, C, H, W = X_shape
    H2 = (H - F + 2 * P) // S + 1
    W2 = (W - F + 2 * P) // S + 1
    Xp = np.zeros((N, C, H + 2 * P, W + 2 * P), dtype=cols.dtype)
    for i in range(F):
        for j in range(F):
            patch = cols[:, (i * F + j)::F * F, :].reshape(N, C, H2, W2)
            np.add.at(Xp, (slice(None), slice(None),
                           slice(i, i + S * H2, S), slice(j, j + S * W2, S)), patch)
    return Xp if P == 0 else Xp[:, :, P:-P, P:-P]

ones = np.ones((1, 1, 3, 3))
cols = im2col(ones, 2, 1, 0)
counts = col2im(cols, ones.shape, 2, 1, 0)
np.testing.assert_equal(counts[0, 0], [[1,2,1], [2,4,2], [1,2,1]])
