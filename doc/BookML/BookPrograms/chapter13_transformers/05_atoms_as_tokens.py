"""Chapter 13: listing 5, from the section on atoms as tokens.

Extracted from doc/BookML/chapter13.tex.
"""

from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import numpy as np

# Locate the companion program from the notebook or the numbered script.
here = Path(globals().get("__file__", "chapter13.ipynb")).resolve().parent
folder = Path("BookML/BookPrograms/chapter13_transformers")
for base in (here, *here.parents, here / "doc"):
    if (base / folder / "cluster_attention.py").is_file():
        sys.path.insert(0, str(base / folder))
        break
from cluster_attention import atoms_energy, init_atoms, md

params = init_atoms(seed=0)
energy = lambda R: atoms_energy(params, R)
force = lambda R: -jax.grad(energy)(R)
R = md.start()
order = jnp.array([1, 0, 2, 3, 4, 5, 6])
Q = jnp.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
shift = jnp.array([1., -2., 0.5])
moved = R[order] @ Q.T + shift
np.testing.assert_allclose(energy(moved), energy(R), atol=1e-10, rtol=0)
np.testing.assert_allclose(force(moved), force(R)[order] @ Q.T,
                           atol=1e-10, rtol=0)
print("Energy and force symmetry checks passed.")
