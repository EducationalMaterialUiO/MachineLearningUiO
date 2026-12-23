"""Chapter 1: listing 7, from the section on linear systems and gaussian elimination.

Extracted from doc/BookML/chapter1.tex.
"""

import numpy as np

class GaussianElimination:
    """Gaussian elimination with partial pivoting."""

    def __init__(self, A):
        self.A = np.array(A, dtype=float, copy=True)
        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("expected a square matrix")
        self.n = len(self.A)
        if not self.n:
            raise ValueError("empty system")

    def solve(self, b):
        n = self.n
        M = self.A.copy()                 # the elimination destroys its input
        y = np.asarray(b, dtype=float).copy()
        if y.shape != (n,):
            raise ValueError("expected a vector of length n")

        for k in range(n - 1):            # forward elimination
            # partial pivoting: use the largest element in the column
            p = k + np.argmax(np.abs(M[k:, k]))
            if M[p, k] == 0:
                raise np.linalg.LinAlgError("matrix is singular")
            if p != k:
                M[[k, p]] = M[[p, k]]
                y[k], y[p] = y[p], y[k]
            for i in range(k + 1, n):
                factor = M[i, k] / M[k, k]
                M[i, k:] -= factor * M[k, k:]
                y[i] -= factor * y[k]

        if M[-1, -1] == 0:
            raise np.linalg.LinAlgError("matrix is singular")
        return self._back_substitute(M, y)

    @staticmethod
    def _back_substitute(U, y):
        """Solve U x = y for an upper triangular U."""
        n = U.shape[0]
        x = np.zeros(n)
        for m in range(n - 1, -1, -1):
            x[m] = (y[m] - U[m, m+1:] @ x[m+1:]) / U[m, m]
        return x

A = np.array([[0, 2], [1, 3]])
b = np.array([4, 7])
x = GaussianElimination(A).solve(b)
print("solution:", x)
np.testing.assert_allclose(A @ x, b)
