"""Chapter 4: listing 5, from the section on a worked example the running mean.

Extracted from doc/BookML/chapter4.tex.
"""

import numpy as np

rng = np.random.default_rng(2026)
a = 2.0 + 3.0 * rng.normal(size=1_000_000)        # the data: n = 10^6 numbers
theta = 0.0
for t, i in enumerate(rng.integers(0, len(a), 10_000)):
    gamma = 1.0 / (t + 1)
    theta -= gamma * (theta - a[i])               # SGD step on c_i = (theta - a_i)^2 / 2
    if t + 1 in (100, 1000, 10_000):
        print(f"after {t + 1:6d} samples: theta = {theta:.4f}, error {theta - a.mean():+.4f}, "
              f"s_a/sqrt(t) = {a.std() / np.sqrt(t + 1):.4f}")
print(f"full gradient descent, one step with gamma = 1: theta = {a.mean():.4f}, "
      f"after reading all {len(a)} values")
