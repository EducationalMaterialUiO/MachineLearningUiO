"""Chapter 5: listing 16, from the section on the wisconsin breast cancer data.

Extracted from doc/BookML/chapter5.tex.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression as SkLogisticRegression

cancer = load_breast_cancer()
X_train, X_test, y_train, y_test = train_test_split(
    cancer.data, cancer.target, random_state=0)
print(X_train.shape, X_test.shape)

# Scaling inside the pipeline, so it is refitted on each training fold
logreg = make_pipeline(StandardScaler(), SkLogisticRegression(max_iter=5000))
logreg.fit(X_train, y_train)

import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix as sk_confusion,
                             classification_report as sk_report,
                             roc_auc_score, RocCurveDisplay)

y_pred = logreg.predict(X_test)
positive = 0  # malignant in this dataset
column = list(logreg.classes_).index(positive)
y_proba = logreg.predict_proba(X_test)[:, column]
is_positive = (y_test == positive)
print(sk_confusion(y_test, y_pred, labels=[0, 1]))
print(sk_report(y_test, y_pred, target_names=cancer.target_names))
print(f"AUC: {roc_auc_score(is_positive, y_proba):.4f}")
RocCurveDisplay.from_predictions(is_positive, y_proba, name="Malignant")
plt.show()
