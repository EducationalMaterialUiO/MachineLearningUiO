"""Nuclear binding energies with trees and ensembles (Section 7.16).

The data, the liquid-drop baseline and the split into training nuclei,
interior test nuclei and edge nuclei are those of Section 3.17 and are
imported from BookPrograms/chapter03_linear_regression/nuclear_masses.py.

    python nuclear_trees.py > nuclear_trees.txt

writes the numbers quoted in the chapter and nuclear_trees.npz for the
figures and for the comparison of Section 8.18.  Needs NumPy, pandas and
scikit-learn.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chapter03_linear_regression"))
from nuclear_masses import (LDM, design, ols, pairing, peeled, read_masses,
                            rms, split, valence)

SEED = 2016


def features(N, Z):
    """What a physicist would hand the trees besides N and Z."""
    return np.column_stack([N, Z, N + Z, N - Z, pairing(N, Z),
                            valence(N), valence(Z)])


FEATURES = ["N", "Z", "A", "N-Z", "pairing", "vn", "vp"]


def boosting(trees=3000, depth=4):
    return GradientBoostingRegressor(n_estimators=trees, max_depth=depth,
                                     learning_rate=0.1, subsample=0.7,
                                     random_state=SEED)


def forest(trees=500):
    return RandomForestRegressor(n_estimators=trees, random_state=SEED)


def main():
    N, Z, BE, _ = read_masses()
    train, test, edge, steps = split(N, Z)
    sets = (train, test, edge)
    X5 = design(N, Z, LDM)
    drop = X5 @ ols(X5[train], BE[train])
    residual = BE - drop
    raw, rich = np.column_stack([N, Z]), features(N, Z)

    def errors(prediction):
        return [rms((BE - prediction)[rows]) for rows in sets]

    def by_step(prediction):
        return [rms((BE - prediction)[edge & (steps == k)]) for k in (1, 2, 3)]

    def line(name, prediction):
        e = errors(prediction)
        print(f"   {name:30s} {e[0]:5.3f} {e[1]:7.3f} {e[2]:7.3f}")

    results = {"liquid drop": drop}
    header = "   method                         train    test    edge"

    print("=== 1. trees on the binding energy itself ===")
    print("  inputs N and Z, target the binding energy in MeV")
    print(header)
    line("liquid drop, 5 terms", drop)
    models = {"single tree": DecisionTreeRegressor(random_state=SEED),
              "random forest": forest(), "gradient boosting": boosting()}
    for name, model in models.items():
        results[name + ", BE"] = model.fit(raw[train], BE[train]).predict(raw)
        line(name, results[name + ", BE"])
    chain = {(n, z): b for n, z, b in zip(N, Z, BE)}
    gain = np.array([chain[(n + 1, z)] - b for (n, z), b in chain.items()
                     if (n + 1, z) in chain])
    print(f"  mean gain in binding per added neutron : {gain.mean():.2f} MeV")
    print("  edge error by rank beyond the retained interior")
    print("   method                    1 step 2 steps 3 steps")
    for name in ("liquid drop", "random forest, BE", "gradient boosting, BE"):
        s = by_step(results[name])
        print(f"   {name:24s} {s[0]:7.2f} {s[1]:7.2f} {s[2]:7.2f}")
    print()

    print("=== 2. depth and number of trees for the residual ===")
    print("  target: binding energy minus the five-term liquid drop;")
    print("  boosting on 7 features; validation rms error in MeV on five")
    print("  random folds of the training nuclei and on its peeled edge")
    inner, peel = peeled(N[train], Z[train])
    Xt, Xbase, energy = rich[train], X5[train], BE[train]

    def fold_residual(fit):
        # Each validation prediction uses a baseline fitted inside its fold.
        return energy - Xbase @ ols(Xbase[fit], energy[fit])

    folds = [(fit, held, fold_residual(fit))
             for fit, held in KFold(5, shuffle=True, random_state=1).split(Xt)]
    peeled_target = fold_residual(inner)
    print("   depth    random folds        peeled edge")
    print("            error   trees      error   trees")
    curves = {}
    for depth in (2, 3, 4, 6):
        total = np.zeros(3000)
        for fit, held, yt in folds:
            model = boosting(depth=depth).fit(Xt[fit], yt[fit])
            for k, p in enumerate(model.staged_predict(Xt[held])):
                total[k] += np.sum((yt[held] - p)**2)
        model = boosting(depth=depth).fit(Xt[inner], peeled_target[inner])
        outer = np.array([rms(peeled_target[peel] - p)
                          for p in model.staged_predict(Xt[peel])])
        curves[depth] = (np.sqrt(total / train.sum()), outer)
        print(f"   {depth:5d} {curves[depth][0].min():8.3f} "
              f"{curves[depth][0].argmin() + 1:7d} {outer.min():10.3f} "
              f"{outer.argmin() + 1:7d}")
    depth = min(curves, key=lambda d: curves[d][1].min())
    trees = int(curves[depth][1].argmin()) + 1
    print(f"  chosen on the peeled edge: depth {depth}, {trees} trees")
    print()

    print("=== 3. trees on the residual of the liquid drop ===")
    print(header)
    line("liquid drop, 5 terms", drop)
    for label, inputs in (("N, Z", raw), ("7 features", rich)):
        for name, model in (("random forest", forest()),
                            ("gradient boosting", boosting(trees, depth))):
            model.fit(inputs[train], residual[train])
            key = f"{name}, {label}"
            results[key] = drop + model.predict(inputs)
            line(key, results[key])
            if key == "gradient boosting, 7 features":
                best = model
            if key == "random forest, 7 features":
                woods = model
    stage = np.array([errors(drop + p) for p in best.staged_predict(rich)])
    print("  boosting, 7 features: error against the number of trees")
    print("   trees    train    test    edge")
    for k in sorted({10, 100, 300, 1000, trees}):
        if k <= trees:
            print(f"   {k:5d} {stage[k - 1, 0]:8.3f} {stage[k - 1, 1]:7.3f}"
                  f" {stage[k - 1, 2]:7.3f}")
    print("  impurity importance of its seven inputs:")
    order = np.argsort(-best.feature_importances_)
    print("   " + "  ".join(f"{FEATURES[j]} {best.feature_importances_[j]:.2f}"
                            for j in order[:4]))
    print("   " + "  ".join(f"{FEATURES[j]} {best.feature_importances_[j]:.2f}"
                            for j in order[4:]))
    print()

    print("=== 4. the spread of the forest as an error bar ===")
    each = np.array([t.predict(rich) for t in woods.estimators_])
    spread = each.std(axis=0)
    miss = np.abs(BE - results["random forest, 7 features"])
    print("   nuclei    mean spread  rms error  within 2 spreads")
    for name, rows in (("test", test), ("edge", edge)):
        print(f"   {name:8s} {spread[rows].mean():11.3f} {rms(miss[rows]):10.3f}"
              f" {np.mean(miss[rows] < 2 * spread[rows]):13.2f}")
    print()

    print("=== 5. a control: the nearest measured neighbours ===")
    print("  the residual of a nucleus predicted as the mean residual of")
    print("  its k nearest training nuclei in the (N, Z) plane")
    print("     k     train    test    edge")
    for k in (2, 4, 8):
        knn = KNeighborsRegressor(n_neighbors=k).fit(raw[train],
                                                     residual[train])
        p = drop + knn.predict(raw)
        e = errors(p)
        # a training nucleus is its own nearest neighbour: leave it out
        _, i = knn.kneighbors(raw[train], n_neighbors=k + 1)
        loo = rms(residual[train] - residual[train][i[:, 1:]].mean(axis=1))
        print(f"   {k:3d} {loo:9.3f} {e[1]:7.3f} {e[2]:7.3f}")
        if k == 4:
            results["4 nearest neighbours"] = p
    print("  (the training column leaves each nucleus out of its own mean)")
    print()

    print("=== 6. where the errors are ===")
    shown = ("liquid drop", "random forest, 7 features",
             "gradient boosting, 7 features", "4 nearest neighbours")
    print("  edge error by rank beyond the retained interior")
    print("   method                         1 step 2 steps 3 steps")
    for name in shown:
        s = by_step(results[name])
        print(f"   {name:30s} {s[0]:6.2f} {s[1]:7.2f} {s[2]:7.2f}")
    light = Z < 20
    print(f"  test nuclei with Z < 20: {np.sum(test & light)} of {test.sum()};"
          " rms error in MeV")
    print("   method                         Z < 20  Z >= 20     all")
    for name in shown:
        e = BE - results[name]
        print(f"   {name:30s} {rms(e[test & light]):6.3f} "
              f"{rms(e[test & ~light]):8.3f} {rms(e[test]):7.3f}")
    e = BE - results["gradient boosting, 7 features"]
    worst = np.argsort(-np.abs(e) * test)[:4]
    share = np.sum(e[worst]**2) / np.sum(e[test]**2)
    print("  boosting: the four largest test errors, at (N, Z) =")
    print("    " + ", ".join(f"({int(N[i])}, {int(Z[i])})" for i in worst)
          + ",")
    print(f"    carry {100 * share:.0f} per cent of the squared test error")

    np.savez(HERE / "nuclear_trees.npz", names=np.array(list(results)),
             predictions=np.array(list(results.values())), stage=stage,
             spread=spread, depths=np.array(list(curves)),
             cv_random=np.array([c[0] for c in curves.values()]),
             cv_peeled=np.array([c[1] for c in curves.values()]),
             importance=best.feature_importances_)
    # the chain of tin isotopes, continued beyond the data (Section 8.18)
    n_sn = np.arange(46.0, 111.0)
    z_sn = np.full_like(n_sn, 50.0)
    np.savez(HERE / "nuclear_trees_tin.npz", N=n_sn,
             forest=woods.predict(features(n_sn, z_sn)),
             boosting=best.predict(features(n_sn, z_sn)))


if __name__ == "__main__":
    main()
