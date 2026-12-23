"""A pretrained domain model as a specialist in a discovery loop (week 13).

A miniature of a domain-specific foundation model.  The "domain" consists
of materials described by 30 numbers x, and of many families of materials.
In every family the property is

    y = a . tanh(B x) + noise,

with the same 4 x 30 matrix B for the whole domain (the shared physics) and
a weight vector a of its own for each family.  Nobody is told B.

    pretraining   300 families with 60 measurements each: estimate the
                  subspace of B from the family-wise regressions
    adaptation    a new family with a few measurements: fit only four
                  weights on the pretrained features, with error bars
    from scratch  the same few measurements, a regression on all 30 inputs
    oracle        the adaptation with the true B: nonlinear features known

Three experiments: how many measurements the pretrained model saves; what
its error bars are worth when the new materials differ from those in the
training data; and a cascade in which the model screens 5000 candidates for
an expensive simulation.

Run:  python surrogate.py     (prints the numbers quoted on the slides)
"""
import numpy as np

D, K, NOISE = 30, 4, 0.1


def make_domain(seed=0):
    """The shared matrix B: four orthonormal directions, scaled by 0.5."""
    rng = np.random.default_rng(seed)
    return 0.5 * np.linalg.qr(rng.standard_normal((D, K)))[0].T


def measure(B, a, x, rng, noise=NOISE):
    return np.tanh(x @ B.T) @ a + noise * rng.standard_normal(len(x))


def ridge(X, y, penalty=1.0):
    return np.linalg.solve(X.T @ X + penalty * np.eye(X.shape[1]), X.T @ y)


def pretrain(B, families=300, samples=60, seed=1):
    """One regression per family; the top singular vectors of all the
    regression vectors estimate the shared subspace.  Returns the estimate
    [K, D] and the share of B which lies in it (1: all of it)."""
    if families < K or samples < 1:
        raise ValueError("need at least K families and a positive sample count")
    rng = np.random.default_rng(seed)
    W = []
    for _ in range(families):
        x = rng.standard_normal((samples, D))
        W.append(ridge(x, measure(B, rng.standard_normal(K), x, rng)))
    basis = np.linalg.svd(np.array(W), full_matrices=False)[2][:K]
    alignment = np.linalg.norm(basis @ B.T)**2 / np.linalg.norm(B)**2
    return basis, float(alignment)


def fit_head(features, y, prior=10.0):
    """Ridge estimate with plug-in predictive uncertainty. The Gaussian
    prior covariance is prior * variance * I. The residual estimate of
    variance for this regularized fit is approximate."""
    k = features.shape[1]
    if prior <= 0 or len(y) <= k:
        raise ValueError("need positive prior scale and more observations than features")
    A = features.T @ features + np.eye(k) / prior
    mean = np.linalg.solve(A, features.T @ y)
    residual = y - features @ mean
    variance = max(residual @ residual / (len(y) - k), 1e-6)
    return mean, variance * np.linalg.inv(A), variance


def predict(head, features):
    """Predicted property and its standard deviation (for a new measurement)."""
    mean, covariance, variance = head
    return features @ mean, np.sqrt(np.einsum("ij,jk,ik->i", features, covariance, features) + variance)


def experiment_transfer(B, basis, labels=(6, 10, 20, 50, 100, 200), families=200, seed=2):
    """Root-mean-square error on 500 new materials of a new family, against
    the number of measurements: from scratch, pretrained, oracle."""
    rng = np.random.default_rng(seed)
    out = np.zeros((len(labels), 3))
    for _ in range(families):
        a = rng.standard_normal(K)
        x_test = rng.standard_normal((500, D))
        y_test = np.tanh(x_test @ B.T) @ a
        for i, n in enumerate(labels):
            x = rng.standard_normal((n, D))
            y = measure(B, a, x, rng)
            scratch = x_test @ ridge(x, y)
            pre = predict(fit_head(x @ basis.T, y), x_test @ basis.T)[0]
            oracle = predict(fit_head(np.tanh(x @ B.T), y), np.tanh(x_test @ B.T))[0]
            out[i] += [np.mean((p - y_test)**2) for p in (scratch, pre, oracle)]
    return np.array(labels), np.sqrt(out / families)


def experiment_shift(B, basis, shifts=(0.0, 1.0, 2.0, 3.0, 4.0, 6.0), n=30, families=200, seed=3):
    """The pretrained model, adapted with n measurements, on materials which
    are displaced by `shift` along a direction which matters.  Returns the
    error, the mean predicted standard deviation, and the share of the
    measurements inside the 95% interval."""
    rng = np.random.default_rng(seed)
    direction = B[0] / np.linalg.norm(B[0])
    out = np.zeros((len(shifts), 3))
    for _ in range(families):
        a = rng.standard_normal(K)
        x = rng.standard_normal((n, D))
        head = fit_head(x @ basis.T, measure(B, a, x, rng))
        for i, shift in enumerate(shifts):
            x_test = rng.standard_normal((500, D)) + shift * direction
            y_test = measure(B, a, x_test, rng)
            mean, std = predict(head, x_test @ basis.T)
            out[i] += [np.mean((mean - y_test)**2), std.mean(), np.mean(np.abs(mean - y_test) < 1.96 * std)]
    out /= families
    out[:, 0] = np.sqrt(out[:, 0])
    return np.array(shifts), out


def experiment_cascade(B, basis, candidates=5000, labels=20, simulated=100, top=50, runs=200, seed=4):
    """A cascade: a model fitted to `labels` measurements ranks the
    candidates, the best `simulated` go to an exact simulation.  Returns the
    mean number of the true top-`top` candidates among those simulated, for
    a random choice, the model from scratch, the pretrained model, and the
    oracle."""
    rng = np.random.default_rng(seed)
    if not (0 < top <= candidates and 0 < simulated <= candidates and runs > 0):
        raise ValueError("check pool size, screening budget and run count")
    found = np.zeros(4)
    for _ in range(runs):
        a = rng.standard_normal(K)
        pool = rng.standard_normal((candidates, D))
        truth = np.tanh(pool @ B.T) @ a
        best = set(np.argsort(truth)[-top:])
        x = rng.standard_normal((labels, D))
        y = measure(B, a, x, rng)
        rankings = (rng.permutation(candidates), np.argsort(pool @ ridge(x, y)),
                    np.argsort(predict(fit_head(x @ basis.T, y), pool @ basis.T)[0]),
                    np.argsort(predict(fit_head(np.tanh(x @ B.T), y), np.tanh(pool @ B.T))[0]))
        found += [len(best & set(r[-simulated:])) for r in rankings]
    return found / runs


if __name__ == "__main__":
    B = make_domain()
    basis, alignment = pretrain(B)
    print(f"Pretraining on 300 families x 60 measurements: {100 * alignment:.1f}% of the shared directions recovered")
    labels, errors = experiment_transfer(B, basis)
    print("Error on a new family against the number of its measurements: from scratch, pretrained, oracle")
    for n, e in zip(labels, errors):
        print(f"  {n:4d}: {e[0]:.3f}  {e[1]:.3f}  {e[2]:.3f}")
    shifts, shifted = experiment_shift(B, basis)
    print("Pretrained model with 30 measurements, on displaced materials: error, predicted std, coverage of 95%")
    for s, row in zip(shifts, shifted):
        print(f"  shift {s:3.1f}: {row[0]:.3f}  {row[1]:.3f}  {100 * row[2]:5.1f}%")
    found = experiment_cascade(B, basis)
    print("Cascade, 5000 candidates, 20 measurements, 100 simulations: of the 50 best candidates, found by")
    print(f"  random choice {found[0]:.1f}, from scratch {found[1]:.1f}, pretrained {found[2]:.1f}, oracle {found[3]:.1f}")
