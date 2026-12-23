"""Chapter 7: listing 6, from the section on xgboost extreme gradient boosting.

Extracted from doc/BookML/chapter7.tex.
"""

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error

from sklearn.datasets import make_moons, make_regression

X, y = make_moons(n_samples=500, noise=0.3, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
clf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=3,
                        reg_lambda=1.0, gamma=0.0, subsample=0.8,
                        colsample_bytree=0.8, eval_metric="logloss",
                        random_state=42, n_jobs=1)
clf.fit(X_train, y_train)
print("accuracy:", accuracy_score(y_test, clf.predict(X_test)))

# Use a continuous target and reserve the test rows until training ends.
Xr, yr = make_regression(n_samples=400, n_features=5, noise=10, random_state=1)
Xdev, Xhold, ydev, yhold = train_test_split(Xr, yr, random_state=1)
Xfit, Xval, yfit, yval = train_test_split(Xdev, ydev, test_size=0.2, random_state=2)
reg = xgb.XGBRegressor(n_estimators=1000, learning_rate=0.05, max_depth=4,
                       early_stopping_rounds=20, random_state=42, n_jobs=1)
reg.fit(Xfit, yfit, eval_set=[(Xval, yval)], verbose=False)
print("trees used:", reg.best_iteration + 1)
print("test RMSE:", np.sqrt(mean_squared_error(yhold, reg.predict(Xhold))))
