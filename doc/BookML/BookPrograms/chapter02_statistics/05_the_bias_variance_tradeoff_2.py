"""Chapter 2: listing 5, from the section on the bias variance tradeoff.

Extracted from doc/BookML/chapter2.tex.
"""

import numpy as np
import matplotlib.pyplot as plt

def signal(x):
    return np.exp(-x**2) + 1.5 * np.exp(-(x - 2)**2)

rng = np.random.default_rng(2026)
n, repeats, sigma = 40, 1000, 0.1
x = np.linspace(-3, 3, n)
grid = np.linspace(-3, 3, 201)
Y = signal(x)[:, None] + sigma * rng.normal(size=(n, repeats))
degrees = np.arange(14)
bias2, variance = np.zeros((2, len(degrees)))
for d in degrees:
    X = np.vander(x / 3, d + 1, increasing=True)
    G = np.vander(grid / 3, d + 1, increasing=True)
    coef = np.linalg.lstsq(X, Y, rcond=None)[0]
    pred = G @ coef
    bias2[d] = np.mean((signal(grid) - pred.mean(axis=1))**2)
    variance[d] = pred.var(axis=1).mean()

risk = bias2 + variance + sigma**2
best = risk.argmin()
print("minimum at degree", best, "estimated risk", risk[best])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.semilogy(degrees, risk, "o-", label="Prediction risk")
ax.semilogy(degrees, bias2, "s-", label="Squared bias")
ax.semilogy(degrees, variance, "^-", label="Variance")
ax.axhline(sigma**2, color="0.3", ls="--", label="Noise variance")
ax.set(xlabel="Polynomial degree", ylabel="Mean squared error")
ax.legend(ncol=2, fontsize=8)
plt.show()
