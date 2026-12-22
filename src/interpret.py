"""Final-model refit and SHAP explanations.

The final model of a task is the CV-best (model, FS) combination, with the
hyperparameters and feature subset obtained by re-running Tune -> FS on the
complete data set (the "full" job of nested.run_nested). SHAP values are
computed on all animals of the task (descriptive explanation of the fitted model).
"""
import numpy as np
import shap

from .config import SEED
from .models import fit_model


def refit_final(final_df, model, fs, X_df, y):
    row = final_df[(final_df.model == model) & (final_df.fs == fs)].iloc[0]
    feats = list(row.features)
    m = fit_model(model, row.params, X_df[feats], y)
    return m, feats, row.params


def shap_values(model_obj, name, X):
    """Return (values [n, p], scale label). Tree models: TreeExplainer (log-odds; RF: probability).
    LR: exact linear SHAP on the standardised inputs (log-odds). SVM: permutation SHAP (probability)."""
    if name in ("XGBoost", "LightGBM", "CatBoost"):
        sv = shap.TreeExplainer(model_obj).shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        return np.asarray(sv), "log-odds"
    if name == "RF":
        sv = np.asarray(shap.TreeExplainer(model_obj).shap_values(X))
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return sv, "probability"
    if name == "LR":
        scaler, clf = model_obj.named_steps["scaler"], model_obj.named_steps["clf"]
        Z = scaler.transform(X)
        expl = shap.LinearExplainer(clf, Z)
        return np.asarray(expl.shap_values(Z)), "log-odds"
    if name == "SVM":
        f = lambda A: model_obj.predict_proba(A)[:, 1]
        bg = shap.maskers.Independent(X, max_samples=100)
        expl = shap.PermutationExplainer(f, bg, seed=SEED)
        return np.asarray(expl(X.to_numpy(), max_evals=2 * X.shape[1] + 1 + 200, silent=True).values), "probability"
    raise ValueError(name)
