"""Chapter 9: listing 15, from the section on the diffusion equation in d dimensions.

Extracted from doc/BookML/chapter9.tex.
"""

import jax
import jax.numpy as jnp

def laplacian(u, d):
    """Sum of the second derivatives of the scalar function u(z)
    with respect to z_0, ..., z_{d-1}; z = (x_1, ..., x_d, t)."""
    def lap(z):
        gradient = jax.grad(u)
        e = jnp.eye(z.shape[0])

        def second(i):               # d^2 u / d z_i^2
            return jax.jvp(gradient, (z,), (e[i],))[1][i]
        return sum(second(i) for i in range(d))
    return lap

u = lambda z: z[0]**2 + 3*z[1]**2 + 5*z[2]**2
assert float(laplacian(u, 2)(jnp.ones(3))) == 8.0   # exclude time
