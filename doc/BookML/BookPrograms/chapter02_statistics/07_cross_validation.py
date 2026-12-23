"""Chapter 2: listing 7, from the section on cross validation.

Extracted from doc/BookML/chapter2.tex.
"""

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

rng = np.random.default_rng(3155)
def data(n):
    x = rng.normal(size=(n, 1))
    return x, 3 * x[:, 0]**2 + rng.normal(size=n)

def model(n, penalty):
    return make_pipeline(PolynomialFeatures(6, include_bias=False),
                         StandardScaler(), Ridge(alpha=n * penalty))

x, y = data(100)
lambdas = np.logspace(-5, 2, 60)
folds = KFold(n_splits=5, shuffle=True, random_state=3155)
loss = np.empty((len(lambdas), len(y)))
for train, valid in folds.split(x):
    for j, penalty in enumerate(lambdas):
        fit = model(len(train), penalty).fit(x[train], y[train])
        loss[j, valid] = (y[valid] - fit.predict(x[valid]))**2

mse = loss.mean(axis=1)
best = mse.argmin()
final = model(len(y), lambdas[best]).fit(x, y)
x_test, y_test = data(1000)
test_mse = np.mean((y_test - final.predict(x_test))**2)
print("lambda, CV MSE, test MSE:", lambdas[best], mse[best], test_mse)
