"""Chapter 1: listing 9, from the section on the conjugate gradient method.

Extracted from doc/BookML/chapter1.tex.
"""

import numpy as np

def conjugate_gradient(A, b, x0=None, tol=1.0e-10, maxiter=None):
    """Solve A x = b for symmetric positive definite A.

    A may be a matrix or any callable implementing the product A @ v,
    The stopping test uses the absolute Euclidean residual norm.
    The default iteration limit is ten times the system dimension.
    """
    b = np.asarray(b, dtype=float)
    if b.ndim != 1 or tol <= 0:
        raise ValueError("expected a vector and positive tolerance")
    if callable(A):
        matvec = A
    else:
        A = np.asarray(A, dtype=float)
        if A.shape != (len(b), len(b)):
            raise ValueError("incompatible matrix shape")
        def matvec(v):
            return A @ v
    n = len(b)
    x = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()
    if x.shape != b.shape:
        raise ValueError("x0 and b must have the same shape")
    r = b - matvec(x)
    p = r.copy()
    rsold = r @ r
    if np.sqrt(rsold) <= tol:
        return x
    for _ in range(10 * n if maxiter is None else maxiter):
        Ap = matvec(p)
        curvature = p @ Ap
        if curvature <= 0:
            raise np.linalg.LinAlgError("non-positive curvature")
        alpha = rsold / curvature
        x += alpha * p
        r -= alpha * Ap
        rsnew = r @ r
        if np.sqrt(rsnew) <= tol:
            if np.linalg.norm(b - matvec(x)) <= tol:
                return x
            r = b - matvec(x)  # restart if roundoff has accumulated
            p = r.copy()
            rsold = r @ r
            continue
        p = r + (rsnew / rsold) * p        # Fletcher-Reeves update
        rsold = rsnew

    raise RuntimeError("residual tolerance not reached")

X = np.array([[1., -1.], [1., 0.], [1., 1.]])
y = np.array([1., 2., 4.])
theta = conjugate_gradient(lambda v: X.T @ (X @ v), X.T @ y)
np.testing.assert_allclose(theta, np.linalg.lstsq(X, y, rcond=None)[0])
print("intercept and slope:", theta)
