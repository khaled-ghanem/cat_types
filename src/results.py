"""Aggregate nested-CV jobs into leaderboards, selections and final models.

Terminology used throughout the outputs
---------------------------------------
* inner-CV AUC  : mean 5-fold CV-AUC on the outer-training data (the ONLY
                  quantity used for any decision). Reported as mean +/- SD over
                  the 5 outer folds.
* outer AUC     : AUC of out-of-fold predictions pooled over the 5 outer test
                  folds (data never seen by tuning/FS/selection of that fold).
* CV-best combo : the (model, FS) combination with the highest mean inner-CV
                  AUC -> "final model" of the task; refitted (tune -> FS) on all data.
* Nested
  procedure     : in each outer fold the combo with the highest inner-CV AUC
                  *of that fold* predicts that fold's test set. This is the
                  strictly unbiased estimate of the whole Tune->FS->select pipeline.
"""
import numpy as np
import pandas as pd

from .config import FS_NAMES, MODEL_NAMES, REFERENCE_FS
from .metrics import METRICS, bootstrap_ci, compute_metrics

ALL_FS = FS_NAMES + [REFERENCE_FS]


def combos_table(res):
    """Long table: one row per (outer fold, model, FS) with inner-CV AUC and n features."""
    rows = []
    for j in res["jobs"]:
        for fs, c in j["combos"].items():
            rows.append(dict(fold=j["fold"], model=j["model"], fs=fs, cv_auc=c["cv_auc"],
                             n_features=len(c["cols"]),
                             features=[res["features"][i] for i in c["cols"]]))
    return pd.DataFrame(rows)


def oof_predictions(res):
    """Pooled outer out-of-fold probability for every (model, FS)."""
    n = len(res["y"])
    oof = {}
    for j in res["jobs"]:
        if j["fold"] == "full":
            continue
        for fs, c in j["combos"].items():
            key = (j["model"], fs)
            oof.setdefault(key, np.full(n, np.nan))[j["test_idx"]] = c["test_prob"]
    for v in oof.values():
        assert not np.isnan(v).any()
    return oof


def fold_of(res):
    n = len(res["y"])
    f = np.empty(n, int)
    for j in res["jobs"]:
        if j["fold"] != "full":
            f[j["test_idx"]] = j["fold"]
    return f


def leaderboard(res, n_boot=1000):
    """One row per (model, FS) incl. the no-FS reference; sorted by mean inner-CV AUC."""
    y = res["y"]
    ct = combos_table(res)
    outer = ct[ct.fold != "full"]
    full = ct[ct.fold == "full"].set_index(["model", "fs"])
    oof = oof_predictions(res)
    folds = fold_of(res)
    rows = []
    for (model, fs), g in outer.groupby(["model", "fs"]):
        p = oof[(model, fs)]
        m = compute_metrics(y, p)
        ci = bootstrap_ci(y, p, n_boot=n_boot)
        fold_auc = [compute_metrics(y[folds == k], p[folds == k])["roc_auc"] for k in sorted(set(folds))]
        row = dict(model=model, fs=fs, eligible=fs != REFERENCE_FS,
                   inner_cv_auc_mean=g.cv_auc.mean(), inner_cv_auc_sd=g.cv_auc.std(ddof=1),
                   n_features_mean=g.n_features.mean(), n_features_min=g.n_features.min(),
                   n_features_max=g.n_features.max(),
                   outer_fold_auc_mean=np.mean(fold_auc), outer_fold_auc_sd=np.std(fold_auc, ddof=1))
        for k in METRICS:
            row[f"outer_{k}"] = m[k]
            row[f"outer_{k}_lo"], row[f"outer_{k}_hi"] = ci[k]
        for k in ("tn", "fp", "fn", "tp"):
            row[k] = m[k]
        f = full.loc[(model, fs)]
        row["final_cv_auc"] = f.cv_auc
        row["final_n_features"] = f.n_features
        row["final_features"] = ", ".join(f.features)
        rows.append(row)
    lb = pd.DataFrame(rows)
    lb = lb.sort_values(["eligible", "inner_cv_auc_mean", "n_features_mean"],
                        ascending=[False, False, True]).reset_index(drop=True)
    lb.insert(0, "rank_by_inner_cv", np.where(lb.eligible, np.arange(1, len(lb) + 1), np.nan))
    return lb


def nested_procedure(res):
    """Per outer fold: pick the eligible combo with the best inner-CV AUC of that fold
    (tie -> fewer features) and use it to predict that fold."""
    y = res["y"]
    ct = combos_table(res)
    oof = oof_predictions(res)
    folds = fold_of(res)
    p = np.full(len(y), np.nan)
    picks = []
    for k in sorted(set(folds)):
        g = ct[(ct.fold == k) & (ct.fs != REFERENCE_FS)]
        best = g.sort_values(["cv_auc", "n_features"], ascending=[False, True]).iloc[0]
        p[folds == k] = oof[(best.model, best.fs)][folds == k]
        picks.append(dict(fold=k, model=best.model, fs=best.fs, inner_cv_auc=best.cv_auc,
                          n_features=best.n_features))
    return p, pd.DataFrame(picks)


def final_models(res):
    """Full-data run: tuned hyperparameters and selected features per (model, FS)."""
    out = []
    for j in res["jobs"]:
        if j["fold"] != "full":
            continue
        for fs, c in j["combos"].items():
            out.append(dict(model=j["model"], fs=fs, params=j["params"], cv_auc=c["cv_auc"],
                            features=[res["features"][i] for i in c["cols"]]))
    return pd.DataFrame(out)


def selection_frequency(res):
    """Share of the 150 outer-fold (5 folds x 6 models x 5 FS) selections that include each
    feature, overall and per FS method (out of 30)."""
    ct = combos_table(res)
    ct = ct[(ct.fold != "full") & (ct.fs != REFERENCE_FS)]
    feats = res["features"]
    tot = {f: np.mean([f in s for s in ct.features]) for f in feats}
    per = {fs: {f: np.mean([f in s for s in g.features]) for f in feats} for fs, g in ct.groupby("fs")}
    df = pd.DataFrame(per)
    df.insert(0, "overall", pd.Series(tot))
    return df.sort_values("overall", ascending=False)
