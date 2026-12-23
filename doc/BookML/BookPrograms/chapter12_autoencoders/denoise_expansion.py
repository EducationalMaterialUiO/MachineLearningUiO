"""Proposition 12.8, checked: the expansion of the denoising
cost in the noise level, with the expectation over the noise computed by
Gauss-Hermite quadrature.

    E |x - r(x + s xi)|^2 = |x - r|^2 + s^2 |J_r|_F^2
                            - s^2 (x - r) . Laplacian(r) + O(s^4)

(a) an untrained network, where the residual x - r(x) is large;
(b) the trained autoencoder of Table 12.1, where it is small.
"""
import numpy as np
import ae

ACTS = ["tanh", "tanh", "tanh", "identity"]


def spiral(n, noise=0.03, seed=0):
    """The helix of run_nonlinear.py."""
    r = np.random.default_rng(seed)
    t = r.uniform(0, 1, n)
    X = np.column_stack([np.cos(3*np.pi*t), np.sin(3*np.pi*t), t*2.0])
    return X + noise*r.normal(size=X.shape), t


def r_map(P, X):
    return ae.ae_forward(P, X, ACTS)[0]


def jacobian(P, x):
    """J_r = dr/dx at one point: the chain rule, layer by layer."""
    J, a = np.eye(x.size), x[None]
    for l, (W, b) in enumerate(P):
        z = a @ W + b
        J = (ae.ACT[ACTS[l]][1](z)[0][:, None] * W.T) @ J
        a = ae.ACT[ACTS[l]][0](z)
    return J


def laplacian(P, x, h=1e-3):
    """The Laplacian of every component of r, by central differences."""
    r0, lap = r_map(P, x[None])[0], 0.0
    for j in range(x.size):
        e = np.zeros(x.size); e[j] = h
        lap = lap + (r_map(P, (x+e)[None])[0] - 2*r0
                     + r_map(P, (x-e)[None])[0]) / h**2
    return lap


def denoising_cost(P, x, s, n=24):
    """E |x - r(x + s xi)|^2 for xi ~ N(0, I) in three dimensions, by a
    tensor Gauss-Hermite rule with n^3 points."""
    t, w = np.polynomial.hermite.hermgauss(n)
    t, w = np.sqrt(2.0)*t, w/np.sqrt(np.pi)
    G = np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3)
    Wt = (w[:, None, None]*w[None, :, None]*w[None, None, :]).ravel()
    return float(Wt @ np.sum((x[None] - r_map(P, x[None] + s*G))**2, axis=1))


def terms(P, x):
    e = x - r_map(P, x[None])[0]
    return e @ e, np.sum(jacobian(P, x)**2), e @ laplacian(P, x)


X, _ = spiral(800); Xte, _ = spiral(400, seed=7)
mu = X.mean(0); X = X - mu; Xte = Xte - mu

print("=== Proposition 12.8: the denoising cost ===")
print("  two terms:   |x - r|^2 + s^2 |J_r|_F^2")
print("  three terms: two terms - s^2 (x - r).Lap r")

P = ae.init_ae([3, 16, 2, 16, 3], ACTS, np.random.default_rng(5))
x = Xte[0]
res2, jf2, cross = terms(P, x)
print("  second term: s^2 |J_r|_F^2; third term: -s^2 (x - r).Lap r")
print("  (a) untrained network, one point")
print(f"    |x - r|^2 = {res2:.4f}, |J_r|_F^2 = {jf2:.4f},")
print(f"    (x - r).Lap r = {cross:+.4f}")
print("      s     exact cost   exact - two   exact - three")
for s in (0.2, 0.1, 0.05, 0.025):
    E = denoising_cost(P, x, s)
    two = res2 + s**2*jf2
    print(f"    {s:5.3f}  {E:11.8f}  {E - two:12.2e}  "
          f"{E - two + s**2*cross:14.2e}")

P = ae.init_ae([3, 16, 2, 16, 3], ACTS, np.random.default_rng(0))
P, _ = ae.train_ae(P, X, ACTS, n_epoch=600, batch=32, gamma=5e-3,
                   rng=np.random.default_rng(0))
T = np.array([terms(P, x) for x in Xte]).mean(axis=0)
print("  (b) trained autoencoder, p = 2, means over 400 test points")
print(f"    |x - r|^2 = {T[0]:.5f}, |J_r|_F^2 = {T[1]:.4f},")
print(f"    (x - r).Lap r = {T[2]:+.4f}")
print("      s     exact cost   second term   third term   rest")
for s in (0.02, 0.01, 0.005):
    E = np.mean([denoising_cost(P, x, s, n=12) for x in Xte])
    a, b = s**2*T[1], -s**2*T[2]
    print(f"    {s:5.3f}  {E:11.8f}  {a:11.8f}  {b:11.8f}  "
          f"{E - T[0] - a - b:8.1e}")
