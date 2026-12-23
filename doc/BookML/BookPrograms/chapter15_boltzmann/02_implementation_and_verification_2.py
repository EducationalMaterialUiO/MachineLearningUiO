"""Chapter 15: listing 2, from the section on implementation and verification.

Extracted from doc/BookML/chapter15.tex.
"""

import numpy as np
from itertools import product


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -z))


def free_energy(P, X):
    """F(x) = -a.x - sum_j log(1 + exp(b_j + (x^T W)_j)),  Eq. (15.18).

    The hidden units have been summed out exactly, which is what the
    restriction to a bipartite graph buys.
    """
    z = X @ P["W"] + P["b"]
    return -(X @ P["a"]) - np.sum(np.logaddexp(0.0, z), axis=-1)


def p_h_given_x(P, X):
    return sigmoid(X @ P["W"] + P["b"])


def p_x_given_h(P, H):
    return sigmoid(H @ P["W"].T + P["a"])


def gibbs_step(P, X, rng):
    """One sweep of block Gibbs: sample all h, then all x, Eq. (15.19)."""
    ph = p_h_given_x(P, X)
    H = (rng.random(ph.shape) < ph).astype(float)
    px = p_x_given_h(P, H)
    Xn = (rng.random(px.shape) < px).astype(float)
    return Xn, H, ph, px


rng = np.random.default_rng(0)
P = dict(W=rng.normal(0., 0.5, (6, 4)), a=np.zeros(6), b=np.zeros(4))
X = (rng.random((40, 6)) < 0.5).astype(float)
V, H, ph, px = gibbs_step(P, X, rng)
assert V.shape == X.shape and H.shape == (40, 4)
print("Mean free energy:", free_energy(P, X).mean())

def all_states(n):
    return np.array(list(product([0., 1.], repeat=n)))


def positive_phase(P, X):
    ph = p_h_given_x(P, X)
    return dict(W=X.T @ ph / len(X), a=X.mean(0), b=ph.mean(0))


def exact_gradient(P, X):
    """The true gradient of the log-likelihood, Eq. (15.6).

    The negative phase is computed by enumerating all 2^M visible states and
    weighting by the exact model distribution.  Only feasible for small M, and
    that is exactly why it is useful: it is the ground truth against which
    contrastive divergence can be judged.
    """
    pos = positive_phase(P, X)
    V = all_states(len(P["a"]))
    logp = -free_energy(P, V)
    logp = logp - np.logaddexp.reduce(logp)
    w = np.exp(logp)                                  # exact p(v)
    ph = p_h_given_x(P, V)
    neg = {"W": (V * w[:, None]).T @ ph, "a": w @ V, "b": w @ ph}
    return {k: pos[k] - neg[k] for k in pos}


def log_likelihood(P, X):
    F = free_energy(P, all_states(len(P["a"])))
    return -free_energy(P, X).mean() - np.logaddexp.reduce(-F)


delta = np.zeros_like(P["W"])
delta[0, 0] = 1.e-6
plus = log_likelihood(dict(P, W=P["W"] + delta), X)
minus = log_likelihood(dict(P, W=P["W"] - delta), X)
g = exact_gradient(P, X)
np.testing.assert_allclose(g["W"][0, 0], (plus-minus)/2.e-6, atol=1.e-8)
print("Mean log likelihood:", log_likelihood(P, X))
