"""Chapter 4: listing 17, from the section on automatic differentiation in python auto.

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

def ridge_cost(theta, X, y, lmbda):        # Eq. (4.16)
    return jnp.sum((X @ theta - y)**2) / len(y) + lmbda * jnp.sum(theta**2)

lmbda = 0.001
theta = jnp.asarray(rng.normal(size=(2, 1)))
step = jit(lambda th: th - gamma * grad(ridge_cost)(th, Xj, yj, lmbda))
for k in range(1000):
    theta = step(theta)

I = np.eye(2)
theta_closed = np.linalg.solve(X.T @ X + n * lmbda * I, X.T @ y)
print("gradient descent:", np.asarray(theta).ravel())
print("closed form:     ", theta_closed.ravel())

# The derivative with respect to lambda, argument number 3
dC_dlambda = grad(ridge_cost, argnums=3)(theta, Xj, yj, lmbda)
print(dC_dlambda, "=", jnp.sum(theta**2))    # theta^T theta
