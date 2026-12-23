"""Chapter 9: listing 17, from the section on physics informed networks.

Extracted from doc/BookML/chapter9.tex.
"""

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

L, a, b, V0 = 10.0, 4.0, 5.0, 20.0
x0, k0 = 2.0, 5.0
E0 = k0**2 / 2


def inputs(x, tau):
    """Position, time, the carrier wave, and for each barrier edge two
    functions whose second derivative jumps there."""
    phase = k0 * (x - x0)
    sa, sb = jnp.maximum(x - a, 0.0), jnp.maximum(x - b, 0.0)
    return jnp.array([2 * x / L - 1, tau,
                      jnp.sin(phase), jnp.cos(phase),
                      sa**2 / L, sb**2 / L,
                      (sa / 0.3)**2 * jnp.exp(-sa / 0.3),
                      (sb / 0.3)**2 * jnp.exp(-sb / 0.3)])


def psi_net(params, x, t, t0=0.0, t1=0.1):
    """The trial wave function on the time interval [t0, t1]."""
    h = inputs(x, 2 * (t - t0) / (t1 - t0) - 1)
    for W, c in params[:-1]:
        h = jnp.tanh(h @ W + c)
    u, v = h @ params[-1][0] + params[-1][1]
    wall = jnp.tanh(x / 0.5) * jnp.tanh((L - x) / 0.5)
    return jnp.exp(-1j * E0 * t) * wall * (u + 1j * v) / jnp.sqrt(L)


def residual(f, x, t):
    """i f_t + f_xx / 2 - V f for a complex function f(x, t)."""
    V = V0 * ((x > a) & (x < b))
    f_t = jax.jacfwd(f, 1)(x, t)
    f_xx = jax.jacfwd(jax.jacfwd(f, 0), 0)(x, t)
    return 1j * f_t + 0.5 * f_xx - V * f(x, t)


# 1. an exact solution: a standing wave, away from the barrier
q = 3 * jnp.pi / L
wave = lambda x, t: jnp.sin(q * x) * jnp.exp(-0.5j * q**2 * t)
xs, ts = jnp.linspace(0.2, 3.8, 40), jnp.linspace(0.0, 1.0, 40)
r = jax.vmap(lambda x, t: residual(wave, x, t))(xs, ts)
print("residual of an exact solution below 1e-10:",
      bool(jnp.max(jnp.abs(r)) < 1e-10))

# 2. a network with random weights: the walls, and the barrier edges
rng = np.random.default_rng(1)
sizes = [8, 12, 12, 2]
params = [(jnp.asarray(rng.standard_normal((m, n)) / np.sqrt(m)),
           jnp.zeros(n)) for m, n in zip(sizes[:-1], sizes[1:])]
f = lambda x: psi_net(params, x, 0.04)
d1 = jax.jacfwd(f)
d2 = jax.jacfwd(d1)
print("zero at both walls:", bool(abs(f(0.0)) + abs(f(L)) < 1e-14))
for edge in (a, b):
    jump1 = abs(d1(edge + 1e-7) - d1(edge - 1e-7))
    jump2 = abs(d2(edge + 1e-7) - d2(edge - 1e-7))
    print(f"edge x = {edge:.0f}: first derivative continuous: "
          f"{bool(jump1 < 1e-5)}, jump of the second: {jump2:.3f}")
