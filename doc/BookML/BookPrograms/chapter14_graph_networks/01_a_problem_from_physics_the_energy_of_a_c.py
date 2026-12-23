"""Chapter 14: listing 1, from the section on a problem from physics the energy of a c.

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

def gnn_energy(p, R, mask):
    """Message passing.  m_ij = phi_M(h_i, h_j, e_ij) is summed over
    the neighbours j, h_i <- h_i + phi_U(h_i, sum_j m_ij), and the
    energy is sum_i rho(h_i)."""
    n = R.shape[0]
    r, pm = pair_distances(R, mask)
    e = radial_features(r)                   # edge features (n, n, k)
    w = (pm * cutoff(r))[..., None]          # edge weights
    h = jnp.tile(p["h0"], (n, 1))            # the same for all atoms
    for msg, upd in zip(p["msg"], p["upd"]):
        hi = jnp.broadcast_to(h[:, None, :], (n, n, h.shape[1]))
        hj = jnp.broadcast_to(h[None, :, :], (n, n, h.shape[1]))
        m = dense(msg, jnp.concatenate([hi, hj, e], -1))
        mbar = jnp.sum(w * m, axis=1)        # sum over the neighbours
        h = h + dense(upd, jnp.concatenate([h, mbar], -1))
    return jnp.sum(mask * dense(p["out"], h)[:, 0])


p = g.gnn_init(2)
R = jnp.array([[0., 0., 0.], [1., 0., 0.], [0.4, 0.9, 0.]])
mask = jnp.ones(3)
E = gnn_energy(p, R, mask)
print("Untrained energy:", float(E))
assert jnp.allclose(E, gnn_energy(p, R[::-1] + 2., mask), atol=1e-12,
                    rtol=0.)
