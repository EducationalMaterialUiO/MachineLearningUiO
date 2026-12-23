"""Chapter 4: listing 18, from the section on automatic differentiation in python auto.

Extracted from doc/BookML/chapter4.tex.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
from jax import grad, jit

# The data of Section 4.4
n = 100
rng = np.random.default_rng(2024)
x = 2.0 * rng.random((n, 1))
y = 4.0 + 3.0 * x + rng.normal(size=(n, 1))
X = np.c_[np.ones((n, 1)), x]
Xj, yj = jnp.asarray(X), jnp.asarray(y)

def cost(theta, X, y):                     # Eq. (4.12)
    return jnp.sum((X @ theta - y)**2) / len(y)

gamma = 0.1
theta = jnp.zeros((X.shape[1], 1))

from jax import hessian, jvp

H = hessian(cost)(theta, Xj, yj).reshape(2, 2)     # forward-over-reverse
print(H)
print((2.0 / n) * X.T @ X)                         # Eq. (4.14)

# One Newton step from a random start, Eq. (4.8)
theta0 = jnp.asarray(rng.normal(size=(2, 1)))
theta_newton = theta0 - jnp.linalg.solve(H, grad(cost)(theta0, Xj, yj))
print("one Newton step:", np.asarray(theta_newton).ravel())

# Hessian-vector product without the Hessian, Eq. (4.100)
def hvp(f, theta, v):
    return jvp(grad(f), (theta,), (v,))[1]

v = jnp.array([[1.0], [0.0]])
print(hvp(lambda th: cost(th, Xj, yj), theta0, v).ravel(), (H @ v).ravel())
