"""Feature-selection wrappers for Framework 2 (tuned hyperparameters held fixed).

Every method receives only the (outer-)training data. Candidate subsets are
scored by mean inner-CV ROC-AUC of the *tuned* model on the same fixed inner
folds used for Optuna, so CV-AUCs are comparable across methods and models.
Ties are broken in favour of the smaller subset.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .models import feature_importance, fit_model

EPS = 1e-6  # minimum CV-AUC gain treated as an improvement


def cv_auc(name, params, X, y, cols, folds):
    """Mean ROC-AUC over the fixed inner folds using columns `cols` (int indices)."""
    Xs = X[:, cols]
    scores = []
    for tr, va in folds:
        m = fit_model(name, params, Xs[tr], y[tr])
        scores.append(roc_auc_score(y[va], m.predict_proba(Xs[va])[:, 1]))
    return float(np.mean(scores))


def backward(name, params, X, y, folds, patience=4, min_features=1):
    """Greedy backward elimination; keep best subset seen (stop after `patience` non-improving steps)."""
    remaining = list(range(X.shape[1]))
    best_auc = cv_auc(name, params, X, y, remaining, folds)
    best, no_imp = remaining.copy(), 0
    while len(remaining) > min_features:
        cand = [(cv_auc(name, params, X, y, [f for f in remaining if f != r], folds), r) for r in remaining]
        auc, drop = max(cand, key=lambda t: t[0])
        remaining.remove(drop)
        if auc > best_auc + EPS:            # better -> new best
            best_auc, best, no_imp = auc, remaining.copy(), 0
        elif auc >= best_auc - EPS:         # equal with one feature fewer -> prefer parsimony
            best, no_imp = remaining.copy(), 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    return best, best_auc


def forward(name, params, X, y, folds, patience=4):
    """Greedy forward selection; a candidate that does not improve is discarded."""
    remaining, selected = list(range(X.shape[1])), []
    best_auc, no_imp = 0.5, 0
    while remaining:
        cand = [(cv_auc(name, params, X, y, selected + [r], folds), r) for r in remaining]
        auc, add = max(cand, key=lambda t: t[0])
        remaining.remove(add)
        if auc > best_auc + EPS:
            selected.append(add)
            best_auc, no_imp = auc, 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break
    if not selected:  # nothing beat chance: keep the single best feature
        auc, add = max((cv_auc(name, params, X, y, [r], folds), r) for r in range(X.shape[1]))
        selected, best_auc = [add], auc
    return selected, best_auc


def rfe(name, params, X, y, folds):
    """Recursive feature elimination (step 1) ranked by the tuned model's native importance
    (|coef| for LR, impurity/gain importance for trees); SVM-RBF has no native importance, so
    an RF ranker is used. Every subset size is scored by inner-CV AUC; best size kept."""
    remaining = list(range(X.shape[1]))
    path = []
    while remaining:
        path.append((cv_auc(name, params, X, y, remaining, folds), remaining.copy()))
        if len(remaining) == 1:
            break
        if name == "SVM":
            rk = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                        random_state=SEED, n_jobs=1).fit(X[:, remaining], y)
            imp = rk.feature_importances_
        else:
            imp = feature_importance(fit_model(name, params, X[:, remaining], y), name)
        remaining.pop(int(np.argmin(imp)))
    best_auc = max(a for a, _ in path)
    best = min((s for a, s in path if a >= best_auc - EPS), key=len)
    return best, best_auc


def selectkbest(name, params, X, y, folds):
    """ANOVA-F filter ranking (on the training data), k swept 1..p, best k by inner-CV AUC."""
    F, _ = f_classif(X, y)
    F = np.nan_to_num(F, nan=0.0)
    order = list(np.argsort(-F, kind="stable"))
    path = [(cv_auc(name, params, X, y, order[:k], folds), order[:k]) for k in range(1, X.shape[1] + 1)]
    best_auc = max(a for a, _ in path)
    best = min((s for a, s in path if a >= best_auc - EPS), key=len)
    return list(best), best_auc


def lasso(name, params, X, y, folds):
    """L1-penalised logistic regression (C chosen by inner-CV AUC); non-zero coefficients kept.
    The selected subset is then scored with the tuned target model."""
    lr = LogisticRegressionCV(Cs=np.logspace(-3, 2, 30), l1_ratios=(1.0,), solver="liblinear",
                              cv=folds, scoring="roc_auc", class_weight="balanced",
                              max_iter=5000, random_state=SEED, use_legacy_attributes=False)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", lr)]).fit(X, y)
    coef = pipe.named_steps["clf"].coef_.ravel()
    sel = list(np.flatnonzero(np.abs(coef) > 1e-10))
    if not sel:  # every coefficient shrunk to zero: keep the largest-|F| feature
        F = np.nan_to_num(f_classif(X, y)[0])
        sel = [int(np.argmax(F))]
    return sel, cv_auc(name, params, X, y, sel, folds)


FS_FUNCS = {"Backward": backward, "Forward": forward, "RFE": rfe,
            "SelectKBest": selectkbest, "LASSO": lasso}
