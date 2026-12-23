"""Chapter 7: listing 13, from the section on learning what the liquid drop leaves out.

Extracted from doc/BookML/chapter7.tex.
"""

import sys
import numpy as np
from sklearn.ensemble import (GradientBoostingRegressor,
                              RandomForestRegressor)

# nuclear_masses.py of Section 3.17 holds the data and the split
from pathlib import Path
here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for parent in (here, *here.parents):
    candidates = (parent / "chapter03_linear_regression",
                  parent / "BookML/BookPrograms/chapter03_linear_regression",
                  parent / "doc/BookML/BookPrograms/chapter03_linear_regression")
    folder = next((p for p in candidates if (p / "nuclear_masses.py").exists()), None)
    if folder is not None:
        sys.path.insert(0, str(folder))
        break
from nuclear_masses import LDM, design, ols, read_masses, split

N, Z, BE, _ = read_masses()
train, test, edge, steps = split(N, Z)
X5 = design(N, Z, LDM)                 # the five liquid-drop terms
drop = X5 @ ols(X5[train], BE[train])


def report(name, prediction):
    e = [np.sqrt(np.mean((BE - prediction)[rows]**2))
         for rows in (train, test, edge)]
    print(f"{name:28s} {e[0]:6.3f} {e[1]:6.3f} {e[2]:7.3f}")


NZ = np.column_stack([N, Z])
forest = RandomForestRegressor(n_estimators=500, random_state=2016)
boost = GradientBoostingRegressor(n_estimators=2910, max_depth=2,
                                  learning_rate=0.1, subsample=0.7,
                                  random_state=2016)
print("target, method                train   test    edge")
report("liquid drop", drop)
report("BE, forest", forest.fit(NZ[train], BE[train]).predict(NZ))
for name, model in (("residual, forest", forest),
                    ("residual, boosting", boost)):
    model.fit(NZ[train], (BE - drop)[train])
    report(name, drop + model.predict(NZ))
