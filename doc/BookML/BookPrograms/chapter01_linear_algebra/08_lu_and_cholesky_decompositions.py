"""Chapter 1: listing 8, from the section on lu and cholesky decompositions.

Extracted from doc/BookML/chapter1.tex.
"""

import numpy as np

class LUDecomposition:
    """Doolittle LU factorisation with partial pivoting, P A = L U."""

    def __init__(self, A):
        self.A = np.array(A, dtype=float, copy=True)
        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("expected a square matrix")
        self.n = len(self.A)
        if not self.n:
            raise ValueError("empty system")
        self._factorize()

    def _factorize(self):
        n = self.n
        LU = self.A.copy()
        perm = np.arange(n)
        sign = 1.0

        for k in range(n):
            p = k + np.argmax(np.abs(LU[k:, k]))
            if LU[p, k] == 0:
                raise np.linalg.LinAlgError("matrix is singular")
            if p != k:
                LU[[k, p]] = LU[[p, k]]
                perm[[k, p]] = perm[[p, k]]
                sign = -sign
            # the multipliers l_ik are stored in place, below the diagonal
            LU[k+1:, k] /= LU[k, k]
            # rank-one update of the trailing submatrix
            LU[k+1:, k+1:] -= np.outer(LU[k+1:, k], LU[k, k+1:])

        self.LU, self.perm, self.sign = LU, perm, sign

    def solve(self, b):
        """Solve A x = b in two steps: L y = P b, then U x = y."""
        b = np.asarray(b, dtype=float)
        if b.shape != (self.n,):
            raise ValueError("expected a vector of length n")
        y = b[self.perm]
        n = self.n
        for i in range(1, n):                    # forward, L has unit diagonal
            y[i] -= self.LU[i, :i] @ y[:i]
        x = np.zeros(n)
        for i in range(n - 1, -1, -1):           # backward
            x[i] = (y[i] - self.LU[i, i+1:] @ x[i+1:]) / self.LU[i, i]
        return x

    def determinant(self):
        return self.sign * np.prod(np.diag(self.LU))

A = np.array([[0, 2], [1, 3]])
lu = LUDecomposition(A)
for b in ([4, 7], [2, 5]):
    x = lu.solve(b)
    np.testing.assert_allclose(A @ x, b)
    print("solution:", x)
np.testing.assert_allclose(lu.determinant(), np.linalg.det(A))
