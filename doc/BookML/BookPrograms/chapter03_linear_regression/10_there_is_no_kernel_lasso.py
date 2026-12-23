"""Chapter 3: listing 10, from the section on there is no kernel lasso.

Extracted from doc/BookML/chapter3.tex.
"""

import numpy as np
from sklearn.linear_model import Lasso

def kernel_lasso(K, y, mu, n_iter=1000000, tol=1e-10):
    """Fit on the columns of K with mean loss plus mu times the L1 norm."""
    model = Lasso(alpha=mu / 2, fit_intercept=False, max_iter=n_iter, tol=tol)
    a = model.fit(K, y).coef_
    g = (2 / len(y)) * K.T @ (K @ a - y)
    violation = np.where(a != 0, np.abs(g + mu * np.sign(a)),
                         np.maximum(np.abs(g) - mu, 0))
    if violation.max() > 1e-8:
        raise RuntimeError("Check convergence of coordinate descent")
    return a
