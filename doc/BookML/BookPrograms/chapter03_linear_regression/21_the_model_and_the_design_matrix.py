"""Chapter 3: listing 21, from the section on the model and the design matrix.

Extracted from doc/BookML/chapter3.tex.
"""

import numpy as np

rng = np.random.default_rng(2718)
L, n, Jtrue = 40, 10000, 1.0
spins = rng.choice([-1, 1], size=(n, L))
energies = -Jtrue * np.einsum("ij,ij->i", spins, np.roll(spins, 1, axis=1))

# design matrix, Eq. (3.103): X[i, j*L+k] = s_j s_k
X = np.einsum("ij,ik->ijk", spins, spins).reshape(n, L * L)
# A physical baseline: one shared interaction strength on a periodic ring.
rows = rng.permutation(n)
train, test = rows[:400], rows[400:]
bond = -np.sum(spins * np.roll(spins, -1, axis=1), axis=1)
J_fit = np.linalg.lstsq(bond[train, None], energies[train], rcond=None)[0][0]
np.testing.assert_allclose(J_fit * bond[test], energies[test], atol=1e-12)
print("Shared coupling and training rank:", J_fit, np.linalg.matrix_rank(X[train]))
