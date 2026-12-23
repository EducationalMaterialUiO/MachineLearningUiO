"""Chapter 6: listing 5, from the section on verifying the solver.

Extracted from doc/BookML/chapter6.tex.
"""

import numpy as np


def linear_kernel(X, Z):
    return X @ Z.T


def polynomial_kernel(X, Z, degree=3, gamma=1.0, coef0=1.0):
    return (gamma * (X @ Z.T) + coef0) ** degree


def rbf_kernel(X, Z, gamma=1.0):
    """Gaussian kernel, computed through the identity
    ||x - z||^2 = ||x||^2 + ||z||^2 - 2 x.z."""
    d2 = (np.sum(X**2, axis=1)[:, None] + np.sum(Z**2, axis=1)[None, :]
          - 2.0 * (X @ Z.T))
    return np.exp(-gamma * np.maximum(d2, 0.0))

class SVC:
    """Support vector classifier trained by sequential minimal optimisation.

    Each iteration examines one candidate multiplier.
    Labels must be -1 and +1.
    """

    def __init__(self, C=1.0, kernel=linear_kernel, tol=1e-4, max_iter=100000,
                 seed=0):
        self.seed = seed
        self.C = C
        self.kernel = kernel
        self.tol = tol
        self.max_iter = max_iter

    # ---------- the two-variable subproblem ----------
    def _take_step(self, i, j):
        if i == j:
            return False
        C, lam, y, K, E = self.C, self.lam_, self.y_, self.K_, self.E_
        li, lj = lam[i], lam[j]

        # Bounds on the second multiplier
        if y[i] != y[j]:
            L, H = max(0.0, lj - li), min(C, C + lj - li)
        else:
            L, H = max(0.0, li + lj - C), min(C, li + lj)
        if L >= H:
            return False

        eta = 2.0 * K[i, j] - K[i, i] - K[j, j]
        slope = y[j] * (E[i] - E[j])
        if eta < 0:
            lj_new = lj - slope / eta
        else:  # Compare both endpoints, including coincident inputs.
            def gain(z):
                d = z - lj
                return slope * d + 0.5 * eta * d**2
            lj_new = max((lj, L, H), key=gain)
        lj_new = min(H, max(L, lj_new))
        if abs(lj_new - lj) < 1e-10 * (lj_new + lj + 1e-10):
            return False
        li_new = li + y[i] * y[j] * (lj - lj_new)

        b1 = (self.b_ - E[i] - y[i] * (li_new - li) * K[i, i]
              - y[j] * (lj_new - lj) * K[i, j])
        b2 = (self.b_ - E[j] - y[i] * (li_new - li) * K[i, j]
              - y[j] * (lj_new - lj) * K[j, j])
        if self.eps < li_new < C - self.eps:
            b_new = b1
        elif self.eps < lj_new < C - self.eps:
            b_new = b2
        else:
            b_new = 0.5 * (b1 + b2)

        self.E_ += (y[i] * (li_new - li) * K[:, i]
                    + y[j] * (lj_new - lj) * K[:, j] + b_new - self.b_)
        lam[i], lam[j] = li_new, lj_new
        self.b_ = b_new
        return True

    # ---------- choose the partner for a violating index ----------
    def _examine(self, i):
        y, lam, C = self.y_, self.lam_, self.C
        r = y[i] * self.E_[i]
        violates = ((r < -self.tol and lam[i] < C - self.eps) or
                    (r > self.tol and lam[i] > self.eps))
        if not violates:
            return False

        free = np.where((lam > self.eps) & (lam < C - self.eps))[0]
        if len(free) > 1:                       # heuristic: maximise |E_i - E_j|
            j = free[np.argmax(np.abs(self.E_[i] - self.E_[free]))]
            if self._take_step(i, j):
                return True
        for j in self.rng_.permutation(free):   # then any free multiplier
            if self._take_step(i, j):
                return True
        for j in self.rng_.permutation(len(y)):  # then anything at all
            if self._take_step(i, j):
                return True
        return False

    # ---------- the outer loop ----------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.shape != (len(X),) or not np.isfinite(X).all():
            raise ValueError("Expected finite X and one label per row")
        if not np.array_equal(np.unique(y), [-1, 1]):
            raise ValueError("Both labels -1 and +1 are required")
        if not np.isfinite(self.C) or self.C <= 0 or self.tol <= 0:
            raise ValueError("Use a positive finite C and positive tolerance")
        self.rng_ = np.random.default_rng(self.seed)
        self.eps = min(1e-10, self.C * 1e-8)
        n = len(y)

        self.X_, self.y_ = X, y
        self.K_ = self.kernel(X, X)
        self.lam_ = np.zeros(n)
        self.b_ = 0.0
        self.E_ = -y.copy()                    # since lambda = 0 and b = 0

        examine_all, num_changed, it = True, 0, 0
        while (num_changed > 0 or examine_all) and it < self.max_iter:
            num_changed = 0
            if examine_all:
                index_set = range(n)
            else:                              # only the free support vectors
                index_set = np.where((self.lam_ > self.eps)
                                     & (self.lam_ < self.C - self.eps))[0]
            for i in index_set:
                if it >= self.max_iter:
                    break
                num_changed += self._examine(i)
                it += 1
            if examine_all:
                examine_all = False
            elif num_changed == 0:
                examine_all = True

        # Recompute from scratch to check the incremental cache.
        self.E_ = self.K_ @ (self.lam_ * y) + self.b_ - y
        sv = self.lam_ > self.eps
        r = y * self.E_
        up = self.lam_ < self.C - self.eps
        self.violation_ = max(0., np.max(-r[up], initial=0.),
                              np.max(r[sv], initial=0.))
        self.converged_ = self.violation_ <= self.tol
        if not self.converged_:
            import warnings
            warnings.warn("Check KKT residual or increase max_iter")
        self.sv_ = sv
        self.X_sv, self.y_sv, self.lam_sv = X[sv], y[sv], self.lam_[sv]
        self.n_iter_ = it
        return self

    def decision_function(self, X):
        """Return scores before thresholding."""
        X = np.asarray(X, dtype=float)
        return self.kernel(X, self.X_sv) @ (self.lam_sv * self.y_sv) + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0, 1, -1)

from sklearn.datasets import make_blobs, make_moons
from sklearn.svm import SVC as SklearnSVC

X, y01 = make_moons(n_samples=200, noise=0.15, random_state=42)
y = np.where(y01 == 0, -1.0, 1.0)

gaussian = lambda A, B: rbf_kernel(A, B, gamma=1.0)
model = SVC(C=1.0, kernel=gaussian).fit(X, y)

margin = y * model.decision_function(X)                 # y_i f(x_i)
lam = model.lam_
free = (lam > 1e-6) & (lam < model.C - 1e-6)

print(f"free support vectors: |y f - 1| max = "
      f"{np.abs(margin[free] - 1).max():.2e}")          # must be 0
print(f"lambda = 0 points:    min y f = {margin[lam <= 1e-8].min():.4f}")  # >= 1
print(f"equality constraint:  sum lam y = {np.sum(lam * y):.2e}")          # = 0

dual = np.sum(lam) - 0.5 * np.sum(np.outer(lam * y, lam * y) * model.K_)
print(f"dual objective: {dual:.6f}")
print("bound points: max y f = %.4f" % margin[lam >= model.C - 1e-8].max())
ref = SklearnSVC(C=1, kernel="rbf", gamma=1, tol=1e-6).fit(X, y)
v = np.zeros(len(y))
v[ref.support_] = ref.dual_coef_[0]
print("reference dual: %.6f" % (abs(v).sum() - 0.5 * v @ model.K_ @ v))
print("accuracy, agreement:", np.mean(model.predict(X) == y),
      np.mean(model.predict(X) == ref.predict(X)))
