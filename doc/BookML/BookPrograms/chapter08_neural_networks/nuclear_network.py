"""Nuclear binding energies with neural networks, and the comparison of
all the methods of Chapters 3, 7 and 8 (Section 8.18).

The data, the liquid-drop baseline and the split are those of Section 3.17
(BookPrograms/chapter03_linear_regression/nuclear_masses.py).  The network
is written out in NumPy, in the notation of Section 8.13.  For the final
comparison the program reads nuclear_masses.npz and nuclear_trees.npz, so
run nuclear_masses.py and nuclear_trees.py first.

    python nuclear_network.py > nuclear_network.txt

takes a few minutes and writes nuclear_network.npz for the figures.
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CH3 = HERE.parent / "chapter03_linear_regression"
CH7 = HERE.parent / "chapter07_trees_and_ensembles"
sys.path.insert(0, str(CH3))
from nuclear_masses import (LDM, Standardised, design, dictionary, ols,
                            pairing, peeled, read_masses, rms, split,
                            valence)


class Network:
    """Dense layers with tanh, a linear output, the mean squared error
    plus the penalty lmbd * (sum of squared weights), trained by Adam
    with a learning rate gamma that follows half a cosine to zero."""

    def __init__(self, sizes, seed=0, lmbd=0.0):
        self.rng = np.random.default_rng(seed)
        self.W = [self.rng.normal(0, 1 / np.sqrt(m), (m, k))
                  for m, k in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(k) for k in sizes[1:]]
        self.lmbd = lmbd

    def predict(self, X):
        a = X
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a = np.tanh(a @ W + b)
        return (a @ self.W[-1] + self.b[-1])[:, 0]

    def gradients(self, X, y):
        """Backpropagation for one batch of rows."""
        a = [X]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            a.append(np.tanh(a[-1] @ W + b))
        out = (a[-1] @ self.W[-1] + self.b[-1])[:, 0]
        delta = (2 * (out - y) / len(y))[:, None]
        dW, db = [], []
        for l in range(len(self.W) - 1, -1, -1):
            dW.append(a[l].T @ delta + 2 * self.lmbd * self.W[l])
            db.append(delta.sum(axis=0))
            if l > 0:
                delta = (delta @ self.W[l].T) * (1 - a[l]**2)
        return dW[::-1] + db[::-1]

    def fit(self, X, y, epochs=2000, gamma=3e-3, batch=64):
        parameters = self.W + self.b
        m = [np.zeros_like(p) for p in parameters]
        v = [np.zeros_like(p) for p in parameters]
        n, t = len(y), 0
        total = epochs * int(np.ceil(n / batch))
        for _ in range(epochs):
            order = self.rng.permutation(n)
            for start in range(0, n, batch):
                rows = order[start:start + batch]
                t += 1
                step = 0.5 * gamma * (1 + np.cos(np.pi * t / total))
                grads = self.gradients(X[rows], y[rows])
                for i, (p, g) in enumerate(zip(parameters, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * g
                    v[i] = 0.999 * v[i] + 0.001 * g * g
                    p -= (step * (m[i] / (1 - 0.9**t))
                          / (np.sqrt(v[i] / (1 - 0.999**t)) + 1e-8))
        return self


class Scaled:
    """A network on standardised inputs and a standardised target; the
    means and scales come from the rows it is fitted on."""

    def __init__(self, X, y, hidden=(64, 64), seed=0, lmbd=0.0, **options):
        self.mean, self.scale = X.mean(axis=0), X.std(axis=0)
        self.offset, self.size = y.mean(), y.std()
        self.net = Network([X.shape[1], *hidden, 1], seed, lmbd).fit(
            (X - self.mean) / self.scale, (y - self.offset) / self.size,
            **options)

    def predict(self, X):
        return self.offset + self.size * self.net.predict(
            (X - self.mean) / self.scale)


def features(N, Z):
    """The seven inputs of Section 7.16."""
    return np.column_stack([N, Z, N + Z, N - Z, pairing(N, Z),
                            valence(N), valence(Z)])


def main():
    N, Z, BE, _ = read_masses()
    train, test, edge, steps = split(N, Z)
    sets = (train, test, edge)
    X5 = design(N, Z, LDM)
    theta5 = ols(X5[train], BE[train])
    drop = X5 @ theta5
    residual = BE - drop
    raw, rich = np.column_stack([N, Z]), features(N, Z)
    members = 8

    def errors(prediction):
        return [rms((BE - prediction)[rows]) for rows in sets]

    def by_step(prediction):
        return [rms((BE - prediction)[edge & (steps == k)]) for k in (1, 2, 3)]

    print("=== 1. width and weight penalty, without the test set ===")
    print("  target: binding energy minus the liquid drop; seven inputs;")
    print("  two hidden layers; validation rms error in MeV on a random")
    print("  fifth of the training nuclei and on its peeled edge")
    inner, peel = peeled(N[train], Z[train])
    rng = np.random.default_rng(1)
    held = rng.permutation(train.sum()) < train.sum() // 5
    Xt, Xbase, target_be = rich[train], X5[train], BE[train]
    # Validation nuclei must not enter even the liquid-drop fit.
    folds = []
    for fit, val in ((~held, held), (inner, peel)):
        baseline = Xbase @ ols(Xbase[fit], target_be[fit])
        folds.append((fit, val, target_be - baseline))
    print("   width   lambda    random   peeled")
    table = {}
    for width in (32, 64):
        for lmbd in (0.0, 1e-5, 1e-4, 1e-3):
            out = []
            for fit, val, yt in folds:
                model = Scaled(Xt[fit], yt[fit], (width, width), 0, lmbd)
                out.append(rms(yt[val] - model.predict(Xt[val])))
            table[(width, lmbd)] = out
            print(f"   {width:5d} {lmbd:8.0e} {out[0]:9.3f} {out[1]:8.3f}")
    width, lmbd = min(table, key=lambda k: table[k][1])
    by_random = min(table, key=lambda k: table[k][0])
    print(f"  chosen on the peeled edge: width {width}, lambda {lmbd:.0e}")
    print(f"  the random fifth would choose: width {by_random[0]}, "
          f"lambda {by_random[1]:.0e}")
    print()

    print(f"=== 2. three networks, {members} random initialisations each ===")
    print("  rms error in MeV; one network (mean over the eight), and")
    print("  the average of the eight predictions")
    print("   inputs       target        train    test    edge")
    results, spreads, nets = {}, {}, {}
    cases = (("N, Z", raw, "BE", BE, 0.0),
             ("N, Z", raw, "residual", residual, drop),
             ("7 features", rich, "residual", residual, drop))
    for label, inputs, target_name, target, base in cases:
        models = [Scaled(inputs[train], target[train], (width, width), seed,
                         lmbd) for seed in range(members)]
        each = np.array([base + m.predict(inputs) for m in models])
        key = f"network, {label}, {target_name}"
        results[key], spreads[key] = each.mean(axis=0), each.std(axis=0)
        nets[key] = models
        single = np.mean([errors(p) for p in each], axis=0)
        e = errors(results[key])
        print(f"   {label:12s} {target_name:10s} {single[0]:8.3f} "
              f"{single[1]:7.3f} {single[2]:7.3f}   single")
        print(f"   {'':23s} {e[0]:8.3f} {e[1]:7.3f} {e[2]:7.3f}   average")
    print()

    print("=== 3. the spread of the eight as an error bar ===")
    key = "network, 7 features, residual"
    miss = np.abs(BE - results[key])
    print("   nuclei    mean spread  rms error  within 2 spreads")
    for name, rows in (("test", test), ("edge", edge)):
        print(f"   {name:8s} {spreads[key][rows].mean():11.3f} "
              f"{rms(miss[rows]):10.3f} "
              f"{np.mean(miss[rows] < 2 * spreads[key][rows]):13.2f}")
    print()

    print("=== 4. all methods on the same nuclei ===")
    linear = np.load(CH3 / "nuclear_masses.npz")
    trees = np.load(CH7 / "nuclear_trees.npz")
    everything = {}
    for name, p in zip(linear["names"], linear["predictions"]):
        everything[{"liquid drop": "liquid drop, 5 terms",
                    "OLS": "least squares, 19 terms",
                    "Ridge": "Ridge, 19 terms",
                    "Lasso": "Lasso, 19 terms"}[str(name)]] = p
    tree_rows = dict(zip(trees["names"], trees["predictions"]))
    for name in ("random forest, BE", "gradient boosting, BE"):
        everything[name.replace(", BE", " on BE")] = tree_rows[name]
    everything["network on BE"] = results["network, N, Z, BE"]
    everything["4 nearest neighbours"] = tree_rows["4 nearest neighbours"]
    everything["random forest"] = tree_rows["random forest, 7 features"]
    everything["gradient boosting"] = tree_rows[
        "gradient boosting, 7 features"]
    everything["network"] = results[key]
    print("  rms error in MeV.  The first four are linear in their terms,")
    print("  the next three learn the binding energy from N and Z, the")
    print("  last four learn the residual of the liquid drop.")
    print("   method                      train    test    edge")
    for name, p in everything.items():
        e = errors(p)
        print(f"   {name:25s} {e[0]:7.3f} {e[1]:7.3f} {e[2]:7.3f}")
    print("  edge nuclei by steps beyond the last training isotope")
    print("   method                     1 step 2 steps 3 steps")
    for name, p in everything.items():
        s = by_step(p)
        print(f"   {name:25s} {s[0]:7.2f} {s[1]:7.2f} {s[2]:7.2f}")
    for column, name in ((1, "test"), (2, "edge")):
        ranked = sorted(everything,
                        key=lambda k: errors(everything[k])[column])
        print(f"  best three on the {name} nuclei:")
        print("    " + "; ".join(ranked[:3]))
    print()

    print("=== 5. tin, beyond the last measured isotope ===")
    tin = np.load(CH7 / "nuclear_trees_tin.npz")
    n_sn = tin["N"]
    z_sn = np.full_like(n_sn, 50.0)
    names = list(dictionary(N, Z))
    X19 = design(N, Z, names)
    model = Standardised(X19[train], BE[train])
    base = design(n_sn, z_sn, LDM) @ theta5
    ridge = model.predict(design(n_sn, z_sn, names),
                          model.ridge(float(linear["chosen"][0]))) - base
    each = np.array([m.predict(features(n_sn, z_sn)) for m in nets[key]])
    known = {int(n): r for n, z, r in zip(N, Z, residual) if z == 50}
    print(f"  measured tin isotopes: N = {min(known)} to {max(known)}")
    print("  predicted binding energy minus the liquid drop, MeV")
    print("     N  measured   Ridge  forest  boosting  network   +-")
    for n in (60, 70, 82, 88, 90, 95, 100, 110):
        i = int(n - n_sn[0])
        seen = f"{known[n]:8.2f}" if n in known else "       -"
        print(f"   {n:3d}  {seen} {ridge[i]:7.2f} {tin['forest'][i]:7.2f} "
              f"{tin['boosting'][i]:9.2f} {each[:, i].mean():8.2f} "
              f"{each[:, i].std():4.2f}")

    np.savez(HERE / "nuclear_network.npz", names=np.array(list(everything)),
             predictions=np.array(list(everything.values())),
             spread=spreads[key], tin_N=n_sn, tin_ridge=ridge,
             tin_forest=tin["forest"], tin_boosting=tin["boosting"],
             tin_network=each,
             tin_known=np.array([known.get(int(n), np.nan) for n in n_sn]),
             tin_set=np.array([
                 0 if (n, 50.0) not in set(zip(N, Z)) else
                 1 + int(test[(N == n) & (Z == 50)][0])
                 + 2 * int(edge[(N == n) & (Z == 50)][0]) for n in n_sn]))


if __name__ == "__main__":
    main()
