"""Chapter 8: listing 17, from the section on a network for what the liquid drop leave.

Extracted from doc/BookML/chapter8.tex.
"""

import sys
import numpy as np

# nuclear_masses.py of Section 3.17 holds the data and the split
from pathlib import Path
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for root in (here, *here.parents):
    for base in (root, root / "BookML" / "BookPrograms"):
        folder = base / "chapter03_linear_regression"
        if (folder / "nuclear_masses.py").exists():
            sys.path.insert(0, str(folder))
from nuclear_masses import (LDM, design, ols, pairing, read_masses,
                            split, valence)


class Network:
    """Dense layers with tanh, a linear output, the mean squared error
    plus the penalty lmbd * (sum of squared weights), trained by Adam
    with a learning rate gamma that follows half a cosine to zero."""

    def __init__(self, sizes, seed=0, lmbd=0.0):
        self.rng = np.random.default_rng(seed)
        self.W = [self.rng.normal(0, 1 / np.sqrt(m), (m, k))
                  for m, k in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(k) for k in sizes[1:]]
        self.lmbd = lmbd

    def predict(self, X):
        a = X
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a = np.tanh(a @ W + b)
        return (a @ self.W[-1] + self.b[-1])[:, 0]

    def gradients(self, X, y):
        """Backpropagation for one batch of rows."""
        a = [X]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a.append(np.tanh(a[-1] @ W + b))
        out = (a[-1] @ self.W[-1] + self.b[-1])[:, 0]
        delta = (2 * (out - y) / len(y))[:, None]
        dW, db = [], []
        for l in range(len(self.W) - 1, -1, -1):
            dW.append(a[l].T @ delta + 2 * self.lmbd * self.W[l])
            db.append(delta.sum(axis=0))
            if l > 0:
                delta = (delta @ self.W[l].T) * (1 - a[l]**2)
        return dW[::-1] + db[::-1]

    def fit(self, X, y, epochs=2000, gamma=3e-3, batch=64):
        parameters = self.W + self.b
        m = [np.zeros_like(p) for p in parameters]
        v = [np.zeros_like(p) for p in parameters]
        n, t = len(y), 0
        total = epochs * int(np.ceil(n / batch))
        for _ in range(epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, batch):
                rows = order[start:start + batch]
                t += 1
                step = 0.5 * gamma * (1 + np.cos(np.pi * t / total))
                grads = self.gradients(X[rows], y[rows])
                for i, (p, g) in enumerate(zip(parameters, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= (step * (m[i] / (1 - 0.9**t))
                          / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8))
        return self


N, Z, BE, _ = read_masses()
train, test, edge, steps = split(N, Z)
X5 = design(N, Z, LDM)                 # the five liquid-drop terms
drop = X5 @ ols(X5[train], BE[train])
target = BE - drop                     # what the network has to learn

inputs = np.column_stack([N, Z, N + Z, N - Z, pairing(N, Z),
                          valence(N), valence(Z)])
mean, scale = inputs[train].mean(axis=0), inputs[train].std(axis=0)
x = (inputs - mean) / scale
shift, size = target[train].mean(), target[train].std()

net = Network([7, 32, 32, 1], seed=0, lmbd=1e-4)
net.fit(x[train], (target[train] - shift) / size)
prediction = drop + shift + size * net.predict(x)
for name, rows in (("train", train), ("test", test), ("edge", edge)):
    print(f"{name:5s} rms error "
          f"{np.sqrt(np.mean((BE - prediction)[rows]**2)):.3f} MeV")
