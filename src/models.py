"""Model factory and Optuna search spaces.

* Every model uses balanced class weights (minority prevalence 16-40%).
  XGBoost has no `class_weight`, so `scale_pos_weight = n_neg / n_pos` is
  computed from the labels of the data the model is being fitted on.
* LR and SVM are wrapped in a Pipeline with StandardScaler, so scaling is
  re-fitted on every training fold. Tree models receive the raw 0/1 features.
* Each fit is single-threaded; parallelism is across jobs (see nested.py),
  which keeps results bit-for-bit reproducible.
* Search ranges are sized for small tabular data with 18-26 binary
  predictors (shallow trees, moderate ensembles).
"""
import numpy as np
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from .config import SEED


def build_model(name, params=None, y_fit=None):
    """Fresh, unfitted estimator. `y_fit` = labels it will be fitted on (XGB weighting)."""
    p = dict(params or {})
    if name == "LR":
        clf = LogisticRegression(C=p.get("C", 1.0), l1_ratio=0.0, solver="lbfgs",
                                 class_weight="balanced", max_iter=5000)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if name == "SVM":
        clf = SVC(kernel="rbf", C=p.get("C", 1.0), gamma=p.get("gamma", "scale"),
                  class_weight="balanced", probability=True, random_state=SEED)
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    if name == "RF":
        d = dict(n_estimators=300, max_depth=None, min_samples_leaf=1, max_features="sqrt")
        d.update(p)
        return RandomForestClassifier(**d, class_weight="balanced", random_state=SEED, n_jobs=1)
    if name == "XGBoost":
        spw = 1.0
        if y_fit is not None:
            y_fit = np.asarray(y_fit)
            spw = (y_fit == 0).sum() / max((y_fit == 1).sum(), 1)
        d = dict(n_estimators=200, max_depth=3, learning_rate=0.05)
        d.update(p)
        return XGBClassifier(**d, scale_pos_weight=spw, random_state=SEED, n_jobs=1,
                             tree_method="hist", eval_metric="logloss", verbosity=0)
    if name == "CatBoost":
        d = dict(iterations=200, depth=4, learning_rate=0.05)
        d.update(p)
        return CatBoostClassifier(**d, auto_class_weights="Balanced", random_seed=SEED,
                                  thread_count=1, verbose=0, allow_writing_files=False)
    if name == "LightGBM":
        d = dict(n_estimators=200, learning_rate=0.05, num_leaves=8, max_depth=3)
        d.update(p)
        return LGBMClassifier(**d, class_weight="balanced", random_state=SEED, n_jobs=1,
                              deterministic=True, force_row_wise=True, verbosity=-1)
    raise ValueError(name)


def fit_model(name, params, X, y):
    m = build_model(name, params, y_fit=y)
    m.fit(X, y)
    return m


def suggest_params(name, trial):
    """Optuna search space per model."""
    if name == "LR":
        return dict(C=trial.suggest_float("C", 1e-3, 1e2, log=True))
    if name == "SVM":
        return dict(C=trial.suggest_float("C", 1e-2, 1e2, log=True),
                    gamma=trial.suggest_float("gamma", 1e-3, 1.0, log=True))
    if name == "RF":
        return dict(n_estimators=trial.suggest_int("n_estimators", 100, 500, step=50),
                    max_depth=trial.suggest_int("max_depth", 2, 12),
                    min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20),
                    max_features=trial.suggest_float("max_features", 0.2, 1.0))
    if name == "XGBoost":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 400, step=25),
                    max_depth=trial.suggest_int("max_depth", 2, 6),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    min_child_weight=trial.suggest_float("min_child_weight", 0.5, 10, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))
    if name == "CatBoost":
        return dict(iterations=trial.suggest_int("iterations", 50, 400, step=25),
                    depth=trial.suggest_int("depth", 2, 6),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 10, log=True))
    if name == "LightGBM":
        return dict(n_estimators=trial.suggest_int("n_estimators", 50, 400, step=25),
                    max_depth=trial.suggest_int("max_depth", 2, 6),
                    num_leaves=trial.suggest_int("num_leaves", 4, 32),
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                    min_child_samples=trial.suggest_int("min_child_samples", 5, 40),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    subsample_freq=1,
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True))
    raise ValueError(name)


def feature_importance(model, name):
    """Native importance used as the RFE ranking criterion (None for SVM-RBF)."""
    if name == "LR":
        return np.abs(model.named_steps["clf"].coef_[0])
    if name == "SVM":
        return None
    return np.asarray(model.feature_importances_, float)
