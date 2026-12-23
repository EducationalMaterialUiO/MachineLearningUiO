"""Chapter 14: listing 4, from the section on forces and molecular dynamics.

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

with np.load(programs / "gnn_clusters.npz") as data:
    for name in ("md_e_exact", "md_e_model", "md_e_true"):
        print(name, "standard deviation", data[name].std())
    for t in (1, 5, 10, 20, 30):
        i = np.searchsorted(data["md_t"], t)
        assert np.isclose(data["md_t"][i], t)
        print(t, "RMS displacement error", data["md_dev"][i])
