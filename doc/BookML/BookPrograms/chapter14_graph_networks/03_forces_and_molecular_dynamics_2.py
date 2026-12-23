"""Chapter 14: listing 3, from the section on forces and molecular dynamics.

Extracted from doc/BookML/chapter14.tex.
"""

from pathlib import Path
import sys
import numpy as np
import jax
import jax.numpy as jnp

here = Path(globals().get("__file__", ".")).resolve()
roots = [here, *here.parents, Path.cwd(), *Path.cwd().parents]
folder = "BookPrograms/chapter14_graph_networks"
paths = [r / sub for r in roots for sub in (".", folder, "BookML/"+folder)]
programs = next(r for r in paths if (r/"gnn_clusters.py").is_file())
sys.path.insert(0, str(programs))
import gnn_clusters as g
from gnn_clusters import pair_distances, radial_features, cutoff, dense

masks = jnp.array([[1., 1., 1., 0., 0., 0.], [1.] * 6])
errors = jnp.ones((2, 6, 3)) * masks[:, :, None]
print("Including padding:", float(jnp.mean(errors**2)))
print("Per configuration:", float(g.force_mse(errors, masks)))
np.testing.assert_allclose(g.force_mse(errors, masks), 1.)
