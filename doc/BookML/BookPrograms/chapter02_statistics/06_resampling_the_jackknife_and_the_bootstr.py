"""Chapter 2: listing 6, from the section on resampling the jackknife and the bootstr.

Extracted from doc/BookML/chapter2.tex.
"""

import numpy as np

def bootstrap(data, statistic, k=1000, rng=None):
    """Bootstrap estimate of the distribution of a statistic."""
    rng = np.random.default_rng() if rng is None else rng
    data = np.asarray(data)
    n = len(data)
    if n == 0 or k < 1:
        raise ValueError("need data and a positive number of resamples")
    replicas = np.empty(k)
    for i in range(k):
        sample = data[rng.integers(0, n, n)]      # draw n values with replacement
        replicas[i] = statistic(sample)
    return replicas


def jackknife(data, statistic):
    """Leave-one-out replicas of a statistic."""
    data = np.asarray(data)
    if len(data) < 2:
        raise ValueError("need at least two observations")
    return np.array([statistic(np.delete(data, i, axis=0))
                     for i in range(len(data))])


rng = np.random.default_rng(2024)
mu, sigma, n = 100.0, 15.0, 10000
x = rng.normal(mu, sigma, n)

t = bootstrap(x, np.mean, k=1000, rng=rng)
print(f"original {np.mean(x):.5f}  bootstrap mean {np.mean(t):.5f}"
      f"  std. error {np.std(t, ddof=1):.5f}")
print(f"estimated standard error: {np.std(x, ddof=1) / np.sqrt(n):.5f}")

tj = jackknife(x, np.mean)
print(f"jackknife bias {(n - 1) * (np.mean(tj) - np.mean(x)):.3e}"
      f"  std. error {np.sqrt((n - 1) * np.var(tj)):.5f}")
