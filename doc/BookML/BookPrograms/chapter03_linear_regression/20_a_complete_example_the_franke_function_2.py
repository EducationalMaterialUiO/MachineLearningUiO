"""Chapter 3: listing 20, from the section on a complete example the franke function.

Extracted from doc/BookML/chapter3.tex.
"""

# Definitions and data from earlier listings
import numpy as np

def design_matrix_2d(x, y, degree):
    """Design matrix for a two-dimensional polynomial of the given degree.

    Columns are the monomials x^a y^b with a + b <= degree, ordered by
    total degree.  The first column is the intercept.
    """
    x, y = np.ravel(x), np.ravel(y)
    columns = []
    for total in range(degree + 1):
        for b in range(total + 1):
            columns.append(x**(total - b) * y**b)
    return np.column_stack(columns)


# A degree-5 fit in two variables has (5+1)(5+2)/2 = 21 parameters
import numpy as np

def mse(y, y_tilde):
    return np.mean((y - y_tilde)**2)

def r2(y, y_tilde):
    total = np.sum((y - np.mean(y))**2)
    return np.nan if total == 0 else 1.0 - np.sum((y - y_tilde)**2) / total

def mae(y, y_tilde):
    return np.mean(np.abs(y - y_tilde))

import numpy as np

def franke_function(x, y):
    """The Franke function, Eq. (3.100)."""
    t1 = 0.75 * np.exp(-(0.25 * (9 * x - 2)**2) - 0.25 * ((9 * y - 2)**2))
    t2 = 0.75 * np.exp(-((9 * x + 1)**2) / 49.0 - 0.1 * (9 * y + 1))
    t3 = 0.50 * np.exp(-(9 * x - 7)**2 / 4.0 - 0.25 * ((9 * y - 3)**2))
    t4 = -0.20 * np.exp(-(9 * x - 4)**2 - (9 * y - 7)**2)
    return t1 + t2 + t3 + t4


def make_franke_data(n=400, noise=0.1, rng=None):
    """Sample the Franke function on random points with Gaussian noise."""
    rng = np.random.default_rng() if rng is None else rng
    x, y = rng.random(n), rng.random(n)
    z = franke_function(x, y) + noise * rng.normal(size=n)
    return x, y, z

# Listing follows
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split, KFold

x, y, z = make_franke_data(n=100, noise=0.2, rng=np.random.default_rng(2024))
train, test = train_test_split(np.arange(len(z)), test_size=0.2, random_state=2024)
folds = list(KFold(5, shuffle=True, random_state=2024).split(train))
degrees = range(1, 15)
features = {d: design_matrix_2d(x, y, d)[:, 1:] for d in degrees}
grids = {"OLS": [0.0], "Ridge": np.logspace(-6, 0, 25),
         "Lasso": np.logspace(-3, 0, 19)}

def fit_model(name, d, penalty, rows):
    if name == "OLS":
        model = LinearRegression()
    elif name == "Ridge":
        model = Ridge(alpha=len(rows) * penalty, solver="cholesky")
    else:
        model = Lasso(alpha=penalty / 2, max_iter=200000, tol=1e-5)
    return make_pipeline(StandardScaler(), model).fit(features[d][rows], z[rows])

def cv_loss(name, d, penalty):
    predictions = np.empty(len(train))
    for a, b in folds:
        fitted = fit_model(name, d, penalty, train[a])
        predictions[b] = fitted.predict(features[d][train[b]])
    return mse(z[train], predictions)

curves, selected, kept = {}, {}, []
for name, grid in grids.items():
    scores = np.array([[cv_loss(name, d, p) for p in grid] for d in degrees])
    curves[name] = scores.min(axis=1)
    i, j = np.unravel_index(scores.argmin(), scores.shape)
    selected[name] = degrees[i], grid[j]
    if name == "Lasso":
        for d, k in zip(degrees, scores.argmin(axis=1)):
            fit = fit_model(name, d, grid[k], train)
            kept.append(np.count_nonzero(fit[-1].coef_))

# Freeze all three choices before evaluating any test predictions.
for name, (d, p) in selected.items():
    final = fit_model(name, d, p, train)
    loss = mse(z[test], final.predict(features[d][test]))
    print(f"{name}: degree {d}, lambda {p:.5g}, CV {curves[name][d-1]:.4f}, test {loss:.4f}")
