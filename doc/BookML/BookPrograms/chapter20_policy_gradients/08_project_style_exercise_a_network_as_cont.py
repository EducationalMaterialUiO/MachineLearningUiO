"""Chapter 20: listing 8, from the section on project style exercise a network as cont.

Extracted from doc/BookML/chapter20.tex.
"""

import numpy as np

from oscillator import DT, DAMPING

def coupled_step(x, v, force, coupling=0.5):
    """One step for arrays of shape (..., 2), with one force per pair."""
    k = np.array([[1 + coupling, -coupling],
                  [-coupling, 1 + coupling]])
    f = np.asarray(force)
    drive = f[..., None] * np.array([1., 0.])
    v1 = v + DT * (-x @ k.T - DAMPING * v + drive)
    x1 = x + DT * v1
    cost = (x1**2 + 0.1 * v1**2).sum(axis=-1) + 0.02 * f**2
    return x1, v1, -DT * cost

x = np.array([1., 0.])
x1, v1, r = coupled_step(x, np.zeros(2), -2.)
np.testing.assert_allclose(x1, [0.965, 0.005])
np.testing.assert_allclose(v1, [-0.35, 0.05])
assert np.isclose(r, -0.102375)
print(x1, v1, r)
