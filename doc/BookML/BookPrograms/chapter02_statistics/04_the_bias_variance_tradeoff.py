"""Chapter 2: listing 4, from the section on the bias variance tradeoff.

Extracted from doc/BookML/chapter2.tex.
"""

import numpy as np

rng = np.random.default_rng(2026)
def signal(x):
    return np.exp(-x**2) + 1.5 * np.exp(-(x - 2)**2)

x = rng.uniform(-3, 3, 200)
y = signal(x) + rng.normal(0, 0.1, x.size)
x_test = rng.uniform(-3, 3, 100)
y_test = signal(x_test) + rng.normal(0, 0.1, x_test.size)
X = np.vander(x / 3, 9, increasing=True)  # degree eight
G = np.vander(x_test / 3, 9, increasing=True)
B = 500
pred = np.empty((len(x_test), B))
for b in range(B):
    rows = rng.integers(0, len(x), size=len(x))
    coef = np.linalg.lstsq(X[rows], y[rows], rcond=None)[0]
    pred[:, b] = G @ coef

avg = pred.mean(axis=1)
spread = pred.var(axis=1)                # divisor B
for a in (y_test, signal(x_test)):
    mse = ((a[:, None] - pred)**2).mean(axis=1)
    gap = (a - avg)**2
    np.testing.assert_allclose(mse, gap + spread)
    print("MSE, squared gap, variance:", mse.mean(), gap.mean(), spread.mean())
