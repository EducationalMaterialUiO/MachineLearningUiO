"""Chapter 3: listing 22, from the section on the data and the liquid drop.

Extracted from doc/BookML/chapter3.tex.
"""

import numpy as np
import pandas as pd

# N, Z, A and the binding energy per nucleon in keV
table = pd.read_fwf(
    "DataFiles/MassEval2016.dat", usecols=(2, 3, 4, 11),
    names=("N", "Z", "A", "BEA"),
    widths=(1, 3, 5, 5, 5, 1, 3, 4, 1, 13, 11, 11, 9, 1, 2, 11, 9, 1,
            3, 1, 12, 11, 1),
    header=39, index_col=False)
# estimated values carry a hash mark and become NaN
table["BEA"] = pd.to_numeric(table["BEA"], errors="coerce")
table = table.dropna()
table = table[(table.N >= 8) & (table.Z >= 8)]
N, Z, A = (table[c].to_numpy(float) for c in ("N", "Z", "A"))
BE = table.BEA.to_numpy() * A / 1000            # MeV


def split(N, Z, edge=3, shortest=10, fraction=0.2, seed=2016):
    """Training, interior test and edge nuclei, as Boolean masks."""
    is_edge, inside = np.zeros(len(N), bool), []
    for z in np.unique(Z):
        chain = np.flatnonzero(Z == z)
        chain = chain[np.argsort(N[chain])]
        if len(chain) >= shortest:
            is_edge[chain[:edge]] = is_edge[chain[-edge:]] = True
            inside.extend(chain[edge:-edge])
    rng = np.random.default_rng(seed)
    held = rng.permutation(inside)[:int(fraction * len(inside))]
    test = np.zeros(len(N), bool)
    test[held] = True
    return ~is_edge & ~test, test, is_edge


train, test, edge = split(N, Z)

# the five terms of the liquid drop, signs included
even_n, even_z = N % 2 == 0, Z % 2 == 0
delta = 1.0 * (even_n & even_z) - 1.0 * (~even_n & ~even_z)
X = np.column_stack([A, -A**(2 / 3), -Z * (Z - 1) / A**(1 / 3),
                     -(N - Z)**2 / A, delta / np.sqrt(A)])
theta = np.linalg.lstsq(X[train], BE[train], rcond=None)[0]
residual = BE - X @ theta
print("a_v, a_s, a_c, a_a, a_p:", np.round(theta, 3))
for name, rows in (("train", train), ("test", test), ("edge", edge)):
    print(f"{name:5s} {rows.sum():5d} nuclei, rms error "
          f"{np.sqrt(np.mean(residual[rows]**2)):.3f} MeV")
