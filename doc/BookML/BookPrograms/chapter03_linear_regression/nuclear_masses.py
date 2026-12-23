"""Nuclear binding energies as a regression problem (Section 3.17).

The data are the measured binding energies of the 2016 atomic mass
evaluation (Wang et al., Chinese Physics C 41, 030003), file
DataFiles/MassEval2016.dat.  This module reads them, builds the features of
the liquid-drop model and of a larger dictionary of candidate terms, fixes
the split into training nuclei and two test sets which Chapters 3, 7 and 8
share, and implements the three estimators in the mean-loss convention of
the chapter.

Run on its own it prints the numbers quoted in Section 3.17
(python nuclear_masses.py > nuclear_masses.txt) and writes
nuclear_masses.npz, from which BookFigures/ch03_masses_figures.py draws the
figures.  It needs NumPy and pandas; scikit-learn is used once, to show
what coordinate descent does on this design.
"""
from pathlib import Path

import numpy as np
import pandas as pd

MAGIC = np.array([8, 20, 28, 50, 82, 126, 184])
LDM = ["A", "A^2/3", "Z(Z-1)/A^1/3", "(N-Z)^2/A", "delta/A^1/2"]
SEED = 2016


def find_data(name="MassEval2016.dat"):
    """The data file, looked for where the book keeps its copies."""
    here = Path(__file__).resolve().parent if "__file__" in globals() else Path(".")
    for folder in (Path("DataFiles"), here / "DataFiles",
                   here / ".." / "chapter03_linear_regression" / "DataFiles",
                   here / ".." / ".." / ".." / "LectureNotes" / "DataFiles"):
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(name)


def read_masses(path=None, smallest=8):
    """N, Z, the binding energy in MeV and its uncertainty in MeV for all
    nuclei with a measured mass and N, Z >= smallest."""
    table = pd.read_fwf(
        path or find_data(), usecols=(2, 3, 4, 11, 12),
        names=("N", "Z", "A", "BEA", "dBEA"),
        widths=(1, 3, 5, 5, 5, 1, 3, 4, 1, 13, 11, 11, 9, 1, 2, 11, 9, 1,
                3, 1, 12, 11, 1),
        header=39, index_col=False)
    # estimated (not measured) values carry a # in place of the decimal point
    table["BEA"] = pd.to_numeric(table["BEA"], errors="coerce")
    table["dBEA"] = pd.to_numeric(table["dBEA"], errors="coerce")
    table = table.dropna()
    table = table[(table.N >= smallest) & (table.Z >= smallest)]
    N, Z, A = (table[c].to_numpy(float) for c in ("N", "Z", "A"))
    # the file gives the binding energy per nucleon in keV
    return (N, Z, table.BEA.to_numpy() * A / 1000,
            table.dBEA.to_numpy() * A / 1000)


def pairing(N, Z):
    """+1 for even-even, -1 for odd-odd, 0 for odd mass number."""
    even_n, even_z = N % 2 == 0, Z % 2 == 0
    return np.where(even_n & even_z, 1.0, np.where(~even_n & ~even_z, -1.0, 0.0))


def valence(number):
    """Distance to the nearest magic number: valence particles or holes."""
    return np.abs(number[:, None] - MAGIC[None, :]).min(axis=1).astype(float)


def dictionary(N, Z):
    """The candidate terms, by name.  The first group is the bulk, then
    Coulomb, asymmetry, pairing and six proxies for the shell structure."""
    A = N + Z
    vp, vn = valence(Z), valence(N)
    return {
        "A": A, "A^2/3": A**(2 / 3), "A^1/3": A**(1 / 3),
        "Z^2/A^1/3": Z**2 / A**(1 / 3),
        "Z(Z-1)/A^1/3": Z * (Z - 1) / A**(1 / 3),
        "Z^4/3/A^1/3": Z**(4 / 3) / A**(1 / 3), "Z^2/A": Z**2 / A,
        "(N-Z)^2/A": (N - Z)**2 / A, "(N-Z)^2/A^4/3": (N - Z)**2 / A**(4 / 3),
        "(N-Z)^4/A^3": (N - Z)**4 / A**3, "|N-Z|/A": np.abs(N - Z) / A,
        "delta/A^1/2": pairing(N, Z) / np.sqrt(A),
        "delta/A": pairing(N, Z) / A,
        "vp": vp, "vn": vn, "vp^2": vp**2, "vn^2": vn**2, "vp vn": vp * vn,
        "vp vn/(vp+vn)": vp * vn / np.maximum(vp + vn, 1.0),
    }


def design(N, Z, names):
    terms = dictionary(N, Z)
    return np.column_stack([terms[name] for name in names])


def split(N, Z, edge=3, shortest=10, fraction=0.2, seed=SEED):
    """Three disjoint sets of nuclei.  The edge set holds the `edge` most
    neutron-rich and the `edge` most proton-rich measured isotopes of every
    element with at least `shortest` isotopes: predicting them is
    extrapolation.  A random fifth of what remains of those chains is the
    interior test set, and everything else is the training set; elements
    with fewer isotopes have no interior and are used for training only.
    Also returns, for the edge nuclei, the number of steps to the nearest
    training isotope."""
    n = len(N)
    is_edge, steps, inside = np.zeros(n, bool), np.zeros(n, int), []
    for z in np.unique(Z):
        chain = np.flatnonzero(Z == z)
        chain = chain[np.argsort(N[chain])]
        if len(chain) >= shortest:
            for k in range(edge):
                is_edge[[chain[k], chain[-1 - k]]] = True
                steps[[chain[k], chain[-1 - k]]] = edge - k
            inside.extend(chain[edge:-edge])
    rng = np.random.default_rng(seed)
    held = rng.permutation(inside)[:int(fraction * len(inside))]
    test = np.zeros(n, bool)
    test[held] = True
    return ~is_edge & ~test, test, is_edge, steps


def peeled(N, Z):
    """The split applied once more, inside a training set: the nuclei to
    fit on and the peeled edge to validate on."""
    inner, _, peel, _ = split(N, Z, fraction=0.0)
    return inner, peel


def rms(residual):
    return float(np.sqrt(np.mean(np.square(residual))))


def ols(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


class Standardised:
    """A linear model on standardised columns with an unpenalised
    intercept.  The means and scales come from the rows it is fitted on."""

    def __init__(self, X, y):
        self.mean, self.scale = X.mean(axis=0), X.std(axis=0)
        self.offset = y.mean()
        self.Xs, self.yc = (X - self.mean) / self.scale, y - self.offset
        self.n = len(y)

    def ols(self):
        return ols(self.Xs, self.yc)

    def ridge(self, lam):
        """Minimiser of (1/n) RSS + lam ||theta||_2^2, from the singular
        value decomposition; n*lam is the penalty of the sum-loss form."""
        if not hasattr(self, "svd"):
            self.svd = np.linalg.svd(self.Xs, full_matrices=False)
        U, s, Vt = self.svd
        return Vt.T @ (s / (s**2 + self.n * lam) * (U.T @ self.yc))

    def lasso(self, lam):
        """Minimiser of (1/n) RSS + lam ||theta||_1, started from the
        previous answer and checked against the optimality conditions."""
        self.warm = lasso_active(self.Xs, self.yc, lam,
                                 getattr(self, "warm", None))
        self.violation = kkt(self.Xs, self.yc, self.warm, lam)
        if self.violation > 1e-5 * lam:
            raise RuntimeError(f"Lasso optimality violated at {lam}")
        return self.warm.copy()

    def predict(self, X, theta):
        return self.offset + ((X - self.mean) / self.scale) @ theta


def lasso_active(X, y, lam, theta=None, sweeps=2000):
    """The Lasso by an active-set method.  With the set of non-zero
    coefficients and their signs fixed, the optimality conditions are a
    linear system; columns enter when they violate the conditions and
    leave when their coefficient would change sign.  Unlike coordinate
    descent this does not slow down when columns are nearly collinear."""
    n, p = X.shape
    theta = np.zeros(p) if theta is None else theta.copy()
    accept = max(1e-6 * lam, 1e-12)
    for _ in range(sweeps):
        active = np.flatnonzero(theta)
        g = (2 / n) * (X.T @ (X @ theta - y))
        sign = np.sign(theta[active])
        if len(active) == 0 or np.abs(g[active] + lam * sign).max() < accept:
            violation = np.abs(g) - lam
            violation[active] = -1.0
            j = violation.argmax()
            if violation[j] <= accept:
                return theta
            active, sign = np.append(active, j), np.append(sign, -np.sign(g[j]))
        Q, R = np.linalg.qr(X[:, active])
        new = np.linalg.solve(
            R, Q.T @ y - (n * lam / 2) * np.linalg.solve(R.T, sign))
        old = theta[active]
        crossed = np.sign(new) != sign
        if crossed.any():
            # go towards the new point until the first coefficient vanishes
            t = np.full(len(active), np.inf)
            t[crossed] = old[crossed] / (old[crossed] - new[crossed])
            new = old + t.min() * (new - old)
            new[t.argmin()] = 0.0
        theta = np.zeros(p)
        theta[active] = new
    raise RuntimeError(f"active set did not settle at {lam}")


def kkt(X, y, theta, lam):
    """Largest violation of the optimality conditions of the Lasso."""
    g = (2 / len(y)) * (X.T @ (X @ theta - y))
    return float(np.where(theta != 0, np.abs(g + lam * np.sign(theta)),
                          np.maximum(np.abs(g) - lam, 0)).max())


def folds(n, k=5, seed=1):
    """A random partition of n cases into k validation folds."""
    label = np.random.default_rng(seed).permutation(n) % k
    return [(label != j, label == j) for j in range(k)]


def validation_curve(X, y, grid, method, parts):
    """Validation rms error for every penalty of the grid.  The scaling is
    estimated inside each fold, as Section 3.13 requires."""
    total = np.zeros(len(grid))
    for fit, held in parts:
        model = Standardised(X[fit], y[fit])
        for i, lam in enumerate(grid):
            theta = getattr(model, method)(lam) if lam > 0 else model.ols()
            total[i] += np.sum((y[held] - model.predict(X[held], theta))**2)
    return np.sqrt(total / sum(held.sum() for _, held in parts))


def main():
    N, Z, BE, dBE = read_masses()
    A = N + Z
    train, test, edge, steps = split(N, Z)
    sets = (("train", train), ("test", test), ("edge", edge))

    def errors(prediction):
        return [rms((BE - prediction)[rows]) for _, rows in sets]

    print("=== 1. the data ===")
    print(f"  nuclei with measured mass, N, Z >= 8  : {len(BE)}")
    print(f"  mass numbers                          : {int(A.min())}"
          f" to {int(A.max())}")
    print(f"  elements (values of Z)                : {len(np.unique(Z))}")
    print(f"  binding energy, MeV                   : {BE.min():.1f}"
          f" to {BE.max():.1f}")
    q = np.quantile(dBE, [0.5, 0.9])
    print(f"  experimental uncertainty, MeV, median : {q[0]:.4f}")
    print(f"                           90 per cent  : {q[1]:.4f}")
    print(f"                           largest      : {dBE.max():.3f}")
    print(f"  training nuclei                       : {train.sum()}")
    print(f"  interior test nuclei                  : {test.sum()}")
    print(f"  edge test nuclei (3 at each end)      : {edge.sum()}")
    print()

    print("=== 2. the liquid-drop model by least squares ===")
    X5 = design(N, Z, LDM)
    signs = np.array([1, -1, -1, -1, 1])
    theta5 = ols(X5[train], BE[train])
    residual = BE - X5 @ theta5
    dof = train.sum() - 5
    sigma2 = np.sum(residual[train]**2) / dof
    cov = sigma2 * np.linalg.inv(X5[train].T @ X5[train])
    se = np.sqrt(np.diag(cov))
    print("   term             coefficient   nominal s.e.")
    for name, value, error in zip(LDM, signs * theta5, se):
        print(f"   {name:14s} {value:12.4f} {error:13.4f}")
    e5 = errors(X5 @ theta5)
    ss = np.sum((BE[train] - BE[train].mean())**2)
    print(f"  R^2 on the training nuclei : "
          f"{1 - np.sum(residual[train]**2) / ss:.6f}")
    print(f"  rms error, MeV  train {e5[0]:.3f}   test {e5[1]:.3f}"
          f"   edge {e5[2]:.3f}")
    print(f"  largest |residual|, MeV    : {np.abs(residual).max():.2f}")
    print()

    print("=== 3. are the coefficients determined? ===")
    corr = cov / np.outer(se, se)
    print("  correlation of the estimates of the volume term with")
    print(f"    surface {abs(corr[0, 1]):.3f}   Coulomb {abs(corr[0, 2]):.3f}"
          f"   asymmetry {abs(corr[0, 3]):.3f}")
    norm = X5[train] / np.linalg.norm(X5[train], axis=0)
    print(f"  condition number, columns of unit length : "
          f"{np.linalg.cond(norm):.0f}")
    print("  the same five terms on parts of the training set:")
    print("   nuclei         n    a_v    a_s    a_c    a_a   rms")
    light = train & (A < 100)
    for name, rows in (("all", train), ("A < 100", light),
                       ("A >= 100", train & ~light)):
        t = ols(X5[rows], BE[rows])
        v = signs * t
        print(f"   {name:10s} {rows.sum():5d} {v[0]:6.2f} {v[1]:6.2f}"
              f" {v[2]:6.3f} {v[3]:6.2f} {rms(BE[rows] - X5[rows] @ t):5.2f}")
    print("  adding terms to the five, all training nuclei:")
    print("   terms    a_v    a_s    a_c    a_a   train    test")
    extra = ["A^1/3", "(N-Z)^2/A^4/3", "|N-Z|/A", "Z^4/3/A^1/3"]
    for k in range(len(extra) + 1):
        Xk = design(N, Z, LDM + extra[:k])
        t = ols(Xk[train], BE[train])
        v, e = signs * t[:5], errors(Xk @ t)
        print(f"   {5 + k:5d} {v[0]:6.2f} {v[1]:6.2f} {v[2]:6.3f} {v[3]:6.2f}"
              f" {e[0]:7.3f} {e[1]:7.3f}")
    print()

    print("=== 4. the residuals are not noise ===")
    measured = dBE > 0
    ratio = np.abs(residual[measured]) / dBE[measured]
    print(f"  rms residual / median measurement error : "
          f"{e5[0] / q[0]:.0f}")
    print(f"  median of |residual| / its own error    : "
          f"{np.median(ratio):.0f}")
    print(f"  median of the squared ratio             : "
          f"{np.median(ratio**2):.0f}")
    simple = BE[train] - 8.0 * (N + Z)[train]
    print(f"  R^2 of the one-line model BE = 8 A MeV  : "
          f"{1 - np.sum(simple**2) / ss:.4f}")
    where = {(n, z): i for i, (n, z) in enumerate(zip(N, Z))}
    for step in (1, 2):
        pairs = np.array([(i, where[(n + step, z)]) for (n, z), i
                          in where.items() if (n + step, z) in where])
        r = np.corrcoef(residual[pairs[:, 0]], residual[pairs[:, 1]])[0, 1]
        print(f"  correlation of residuals, N and N+{step}       : {r:.3f}")
    vn, vp = valence(N), valence(Z)
    closed, open_ = (vn <= 1) & (vp <= 1), (vn >= 6) & (vp >= 6)
    print(f"  mean residual, both numbers magic +-1   : "
          f"{residual[closed].mean():+.2f} ({closed.sum()} nuclei)")
    print(f"  mean residual, both six or more away    : "
          f"{residual[open_].mean():+.2f} ({open_.sum()} nuclei)")
    for name, n, z in (("O-16", 8, 8), ("Ca-48", 28, 20), ("Sn-132", 82, 50),
                       ("Pb-208", 126, 82)):
        print(f"    {name:7s} residual {residual[where[(n, z)]]:+6.2f} MeV")
    # resample whole isotopic chains: errors within a chain go together
    rng = np.random.default_rng(SEED)
    chains = [np.flatnonzero(train & (Z == z)) for z in np.unique(Z[train])]
    boot = []
    for _ in range(1000):
        rows = np.concatenate([chains[i] for i in
                               rng.integers(0, len(chains), len(chains))])
        boot.append(ols(X5[rows], BE[rows]))
    block = np.std(boot, axis=0)
    print("  standard errors    a_v     a_s     a_c     a_a")
    print("   nominal      " + "".join(f"{v:8.3f}" for v in se[:4]))
    print("   by element   " + "".join(f"{v:8.3f}" for v in block[:4]))
    print()

    print("=== 5. a dictionary of nineteen terms ===")
    names = list(dictionary(N, Z))
    X = design(N, Z, names)
    model = Standardised(X[train], BE[train])
    U, s, Vt = np.linalg.svd(model.Xs, full_matrices=False)
    print(f"  terms {len(names)}, training nuclei {model.n}")
    print(f"  largest singular value {s[0]:.1f}, smallest {s[-1]:.1e},")
    print(f"  condition number of the standardised design {s[0] / s[-1]:.1e}")
    th_ols = model.ols()
    e_ols = errors(model.predict(X, th_ols))
    print("  least squares, rms error, MeV:")
    print(f"    train {e_ols[0]:.3f}   test {e_ols[1]:.3f}   edge {e_ols[2]:.3f}")
    print("  largest standardised coefficients:")
    for j in np.argsort(-np.abs(th_ols))[:5]:
        print(f"    {names[j]:14s} {th_ols[j]:12.1f}")
    print(f"  (the binding energies have standard deviation "
          f"{BE[train].std():.0f} MeV)")
    print("  the four weakest directions of the design: rms size of their")
    print("  contribution to the prediction, MeV")
    print("   sigma      coefficient    train     test     edge")
    coef = (U.T @ model.yc) / s
    Xs = (X - model.mean) / model.scale
    for k in range(len(s) - 4, len(s)):
        part = [rms(Xs[rows] @ Vt[k] * coef[k]) for _, rows in sets]
        print(f"   {s[k]:8.1e} {coef[k]:12.1f} {part[0]:8.3f} {part[1]:8.3f}"
              f" {part[2]:8.3f}")
    weakest = np.argsort(-np.abs(Vt[-1]))[:2]
    print("  largest components of the weakest direction:")
    print("    " + ", ".join(f"{names[j]} ({Vt[-1][j]:+.2f})"
                             for j in weakest))
    print()

    print("=== 6. choosing the penalties without the test nuclei ===")
    Xt, yt = X[train], BE[train]
    grids = {"ridge": np.logspace(0, -10, 41), "lasso": np.logspace(0, -5, 21)}
    parts = folds(train.sum())
    # the same split once more, inside the training set
    inner, peel = peeled(N[train], Z[train])
    random = {m: validation_curve(Xt, yt, g, m, parts)
              for m, g in grids.items()}
    outer = {m: validation_curve(Xt, yt, g, m, [(inner, peel)])
             for m, g in grids.items()}
    zero = [validation_curve(Xt, yt, [0.0], "ridge", p)[0]
            for p in (parts, [(inner, peel)])]
    print("  validation rms error in MeV, two designs: five random folds")
    print(f"  of the training nuclei, and its peeled edge ({peel.sum()} nuclei)")
    print("     lambda     Ridge            Lasso")
    print("              random  peeled   random  peeled")
    print(f"   {0:8.0e} {zero[0]:7.3f} {zero[1]:7.3f}   (least squares)")
    for i in range(40, -1, -4):
        lam = grids["ridge"][i]
        text = f"   {lam:8.0e} {random['ridge'][i]:7.3f} {outer['ridge'][i]:7.3f}"
        if lam > 0.99e-5:
            j = int(np.argmin(np.abs(grids["lasso"] - lam)))
            text += f"  {random['lasso'][j]:7.3f} {outer['lasso'][j]:7.3f}"
        print(text)
    for m in grids:
        print(f"  {m}: minimum at lambda = "
              f"{grids[m][random[m].argmin()]:.1e} (random), "
              f"{grids[m][outer[m].argmin()]:.1e} (peeled)")
    chosen = {m: grids[m][outer[m].argmin()] for m in grids}
    thetas = {"OLS": th_ols, "Ridge": model.ridge(chosen["ridge"]),
              "Lasso": model.lasso(chosen["lasso"])}
    print(f"  Lasso optimality residual at the chosen penalty: "
          f"{model.violation:.0e}")
    from sklearn.linear_model import Lasso
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cd = Lasso(alpha=chosen["lasso"] / 2, fit_intercept=False, tol=1e-13,
                   max_iter=1_000_000).fit(model.Xs, model.yc).coef_
    print(f"     of coordinate descent after 10^6 sweeps: "
          f"{kkt(model.Xs, model.yc, cd, chosen['lasso']):.0e}")
    print()

    print("=== 7. the three estimators on the dictionary ===")
    print("  penalties from the peeled validation, refitted on all")
    print("  training nuclei; rms error in MeV")
    print("   estimator      terms    train     test     edge")
    print(f"   liquid drop       5 {e5[0]:8.3f} {e5[1]:8.3f} {e5[2]:8.3f}")
    for name, theta in thetas.items():
        e = errors(model.predict(X, theta))
        print(f"   {name:12s} {int(np.sum(theta != 0)):6d} {e[0]:8.3f} {e[1]:8.3f}"
              f" {e[2]:8.3f}")
    print("  standardised coefficients of the two Coulomb twins:")
    twins = [names.index("Z^2/A^1/3"), names.index("Z(Z-1)/A^1/3")]
    print("   estimator       Z^2/A^1/3  Z(Z-1)/A^1/3        sum")
    for name, theta in thetas.items():
        print(f"   {name:12s} {theta[twins[0]]:12.1f} {theta[twins[1]]:13.1f}"
              f" {theta[twins].sum():10.1f}")
    for lam in (1e-4, 3.2e-5):
        theta = model.lasso(lam)
        print(f"   Lasso, {lam:.0e} {theta[twins[0]]:12.1f} "
              f"{theta[twins[1]]:13.1f} {theta[twins].sum():10.1f}")
    print(f"  terms the Lasso sets to zero: "
          + ", ".join(names[j] for j in np.flatnonzero(thetas["Lasso"] == 0)))
    path = {}
    for m in grids:
        rows = []
        for lam in grids[m]:
            theta = getattr(model, m)(lam)
            rows.append(errors(model.predict(X, theta))
                        + [np.sum(theta != 0)])
        path[m] = np.array(rows)
    print("  along the path (test and edge shown, never used to choose):")
    print("     lambda    Ridge test    edge   Lasso test    edge  terms")
    for i in range(40, -1, -4):
        lam, r = grids["ridge"][i], path["ridge"][i]
        text = f"   {lam:8.0e} {r[1]:13.3f} {r[2]:7.3f}"
        if lam > 0.99e-5:
            q = path["lasso"][int(np.argmin(np.abs(grids["lasso"] - lam)))]
            text += f" {q[1]:12.3f} {q[2]:7.3f} {int(q[3]):6d}"
        print(text)
    print()

    print("=== 8. does the Lasso find the liquid drop? ===")
    for lam in np.logspace(1, -3, 400):
        theta = model.lasso(lam)
        if np.sum(theta != 0) >= 5:
            break
    support = np.flatnonzero(theta)
    print(f"  first five terms on the Lasso path (lambda = {lam:.2f}):")
    print("    " + ", ".join(names[j] for j in support))
    ones = np.ones(train.sum())

    def refit(columns):
        Xa = np.column_stack([ones, Xt[:, list(columns)]])
        return rms(yt - Xa @ ols(Xa, yt))

    from itertools import combinations
    ranked = sorted((refit(c), c) for c in combinations(range(len(names)), 5))
    ldm = tuple(sorted(names.index(name) for name in LDM))
    place = [c for _, c in ranked].index(ldm) + 1
    print(f"  refitted by least squares, rms {refit(support):.2f} MeV")
    print(f"  the liquid-drop five, refitted the same way: "
          f"{refit(ldm):.2f} MeV,")
    print(f"    place {place} of {len(ranked)} subsets of five terms")
    print("  the three best subsets of five:")
    for value, c in ranked[:3]:
        print(f"    {value:.2f}  " + ", ".join(names[j] for j in c))
    print()

    print("=== 9. error against distance from the training isotopes ===")
    print("  edge nuclei, by steps beyond the last training isotope")
    print("   estimator       1 step  2 steps  3 steps")
    predictions = {"liquid drop": X5 @ theta5}
    predictions.update({k: model.predict(X, t) for k, t in thetas.items()})
    for name, p in predictions.items():
        by = [rms((BE - p)[edge & (steps == k)]) for k in (1, 2, 3)]
        print(f"   {name:12s} {by[0]:9.2f} {by[1]:8.2f} {by[2]:8.2f}")

    np.savez("nuclear_masses.npz", N=N, Z=Z, BE=BE, train=train, test=test,
             edge=edge, steps=steps, residual=residual, theta5=theta5,
             singular=s, direction=np.array(
                 [[rms(Xs[rows] @ Vt[k] * coef[k]) for _, rows in sets]
                  for k in range(len(s))]),
             grid_ridge=grids["ridge"], grid_lasso=grids["lasso"],
             cv_ridge=random["ridge"], cv_lasso=random["lasso"],
             peel_ridge=outer["ridge"], peel_lasso=outer["lasso"],
             cv_zero=np.array(zero),
             path_ridge=path["ridge"], path_lasso=path["lasso"],
             chosen=np.array([chosen["ridge"], chosen["lasso"]]),
             names=np.array(list(predictions)),
             predictions=np.array(list(predictions.values())))


if __name__ == "__main__":
    main()
