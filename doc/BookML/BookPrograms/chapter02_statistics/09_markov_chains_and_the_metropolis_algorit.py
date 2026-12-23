"""Chapter 2: listing 9, from the section on markov chains and the metropolis algorit.

Extracted from doc/BookML/chapter2.tex.
"""

import numpy as np

def metropolis(log_p, x0, n_steps, step_size=1.0, rng=None):
    """Sample from a distribution known up to a constant.

    log_p returns the logarithm of the unnormalised density, which is the
    numerically stable way to compute the acceptance test.
    """
    rng = np.random.default_rng() if rng is None else rng
    x = np.atleast_1d(np.asarray(x0, dtype=float))
    if x.ndim != 1 or not x.size or n_steps < 1 or not 0 < step_size < np.inf:
        raise ValueError("invalid state, chain length or proposal scale")
    chain = np.empty((n_steps, x.size))
    logp_x = log_p(x)
    if not np.isfinite(logp_x):
        raise ValueError("start at finite log density")
    accepted = 0

    for t in range(n_steps):
        proposal = x + step_size * rng.normal(size=x.size)   # symmetric proposal
        logp_new = log_p(proposal)
        if np.isnan(logp_new) or logp_new == np.inf:
            raise ValueError("invalid log density")
        u = rng.random()
        if logp_new > -np.inf and (u == 0 or np.log(u) < logp_new - logp_x):
            x, logp_x = proposal, logp_new
            accepted += 1
        chain[t] = x

    return chain, accepted / n_steps


rng = np.random.default_rng(2024)
# Unnormalised standard Gaussian: the constant 1/sqrt(2 pi) is never needed
chain, rate = metropolis(lambda x: -0.5 * np.sum(x**2), x0=[0.0],
                         n_steps=100000, step_size=2.0, rng=rng)

burn_in = 1000
samples = chain[burn_in:, 0]
print(f"acceptance rate {rate:.3f}")
print(f"mean {samples.mean():.4f}  variance {samples.var():.4f}")

def batch_se(values, width):
    """Standard error from non-overlapping complete batch means."""
    values = np.asarray(values, float)
    if values.ndim != 1 or width < 1 or len(values) < 2 * width:
        raise ValueError("need a vector and at least two batches")
    count = len(values) // width
    means = values[:count * width].reshape(count, width).mean(axis=1)
    return means.std(ddof=1) / np.sqrt(count)

for width in (1, 100, 500):
    print("batch width, SE of mean, SE of second moment:",
          width, batch_se(samples, width), batch_se(samples**2, width))
