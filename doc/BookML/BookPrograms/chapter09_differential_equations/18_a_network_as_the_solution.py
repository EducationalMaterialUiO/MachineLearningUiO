"""Chapter 9: listing 18, from the section on a network as the solution.

Extracted from doc/BookML/chapter9.tex.
"""

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize
from jax.flatten_util import ravel_pytree

jax.config.update("jax_enable_x64", True)


def energy(R, A=0.1, xi=1.0, p=10.0, q=3.0):
    """The Gupta energy of Chapter 14; one atom in each row of R."""
    off = 1.0 - jnp.eye(R.shape[0])
    r = jnp.sqrt(jnp.sum((R[:, None] - R[None])**2, -1) + 1.0 - off)
    repulsion = A * jnp.sum(off * jnp.exp(-p * (r - 1)), axis=1)
    band = jnp.sum(off * jnp.exp(-2 * q * (r - 1)), axis=1)
    return jnp.sum(repulsion - xi * jnp.sqrt(band))


force = jax.jit(lambda R: -jax.grad(energy)(R))

# seven atoms: a ring of five and two caps, relaxed and then displaced
angle = 2 * np.pi * np.arange(5) / 5
ring = np.c_[np.cos(angle), np.sin(angle), 0 * angle]
R = jnp.asarray(np.vstack([ring, [[0, 0, 0.6], [0, 0, -0.6]]]))
for _ in range(5000):
    R = R + 0.01 * force(R)
rng = np.random.default_rng(1)
R0 = R + 0.03 * jnp.asarray(rng.normal(size=R.shape))
V0, A0, T = jnp.zeros_like(R0), force(R0), 0.5


def r_net(params, s):
    """Positions at time s; r(0) = R0, r'(0) = V0 for any params."""
    h = jnp.array([2 * s / T - 1, jnp.sin(jnp.pi * s / T),
                   jnp.cos(jnp.pi * s / T)])
    for W, b in params[:-1]:
        h = jnp.tanh(h @ W + b)
    N = (h @ params[-1][0] + params[-1][1]).reshape(R0.shape)
    return R0 + V0 * s + 0.5 * A0 * s**2 + s**3 * N


def residual(params, s):
    velocity = jax.jacfwd(lambda s: r_net(params, s))
    return jax.jacfwd(velocity)(s) - force(r_net(params, s))


sizes = [3, 32, 32, R0.size]
params = [(jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(m)),
           jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]
flat, unravel = ravel_pytree(params)
times = jnp.asarray((np.arange(64) + 0.5) * T / 64)
cost = jax.jit(jax.value_and_grad(lambda z: jnp.mean(jnp.sum(jax.vmap(
    lambda s: residual(unravel(z), s))(times)**2, axis=(1, 2)))))
fun = lambda z: tuple(np.array(v, dtype=float, copy=True) for v in cost(z))
best = minimize(fun, np.asarray(flat), jac=True, method="L-BFGS-B",
                options=dict(maxiter=1500, maxfun=4500, gtol=1e-12))
trained = unravel(jnp.asarray(best.x))

# velocity Verlet with a small step for comparison
dt, Rv, Vv = 1e-4, R0, V0
for _ in range(int(round(T / dt))):
    Vh = Vv + 0.5 * dt * force(Rv)
    Rv = Rv + dt * Vh
    Vv = Vh + 0.5 * dt * force(Rv)
gap = jnp.sqrt(jnp.mean(jnp.sum((r_net(trained, T) - Rv)**2, axis=1)))
before = np.sqrt(fun(np.asarray(flat))[0])
print(f"rms residual: {before:.2f} before, "
      f"{np.sqrt(best.fun):.1e} after training")
print(f"size of the force at the start: "
      f"{float(jnp.sqrt(jnp.sum(force(R0)**2))):.2f}")
print(f"rms distance to velocity Verlet at t = {T}: {float(gap):.1e}")
