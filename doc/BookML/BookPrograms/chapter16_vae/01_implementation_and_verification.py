"""Chapter 16: listing 1, from the section on implementation and verification.

Extracted from doc/BookML/chapter16.tex.
"""

import autograd.numpy as np


def encode(P, X):
    W, b = P["enc"]
    return np.split(X @ W + b, 2, axis=1)


def decode(P, H):
    W, b = P["dec"]
    return H @ W + b


def bernoulli_logpdf(logits, X):
    return (X * logits - np.logaddexp(0., logits)).sum(axis=1)


def kl_gaussian(mu, logvar):
    """KL(N(mu, diag(sigma^2)) || N(0, I)) in closed form, Eq. (16.8)."""
    return 0.5 * np.sum(mu ** 2 + np.exp(logvar) - logvar - 1.0, axis=-1)


def elbo(P, X, eps):
    """ELBO with the reparameterisation trick, Eqs. (16.7) and (16.9).

    eps is supplied from outside so that the randomness is an input rather than
    a side effect: that is exactly what makes the estimator differentiable.
    """
    mu, logvar = encode(P, X)
    H = mu + np.exp(0.5 * logvar) * eps          # Eq. (16.9)
    rec = bernoulli_logpdf(decode(P, H), X)
    return np.mean(rec - kl_gaussian(mu, logvar))


rng = np.random.default_rng(16)
P = {"enc": (rng.normal(size=(6, 4)) / 4, np.zeros(4)),
     "dec": (rng.normal(size=(2, 6)) / 4, np.zeros(6))}
X = rng.integers(2, size=(32, 6)).astype(float)
eps = rng.normal(size=(32, 2))
assert np.isfinite(elbo(P, X, eps))
print("Estimated ELBO:", elbo(P, X, eps))
