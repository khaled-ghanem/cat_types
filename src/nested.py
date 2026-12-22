"""Nested cross-validation runner for Framework 2 (Tune -> FS).

Outer loop (performance estimation): stratified K-fold. For every outer
training set and every model:
    1. Optuna/TPE tunes the model on ALL features (objective = mean inner-CV AUC).
    2. With those hyperparameters fixed, each FS method selects a subset
       (scored by inner-CV AUC on the same inner folds).
    3. Each (model, FS) combination is refitted on the outer training set and
       predicts the untouched outer test fold.
The same procedure is also run once on the full data set ("full" job) to
obtain the final, deployable models (hyperparameters, selected features).
The outer test folds are never used for any decision.
"""
import os
import pickle
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import CACHE, FS_NAMES, INNER_FOLDS, MODEL_NAMES, N_JOBS, N_TRIALS, OUTER_FOLDS, SEED
from .fs import FS_FUNCS, cv_auc
from .models import fit_model, suggest_params

optuna.logging.set_verbosity(optuna.logging.WARNING)


def inner_folds(X, y, groups=None):
    if groups is None:
        return list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(X, y))
    return list(StratifiedGroupKFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(X, y, groups))


def outer_folds(X, y):
    return list(StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=SEED).split(X, y))


def tune(name, X, y, folds, n_trials=N_TRIALS):
    """Optuna TPE (seeded) maximising mean inner-CV AUC on all features."""
    all_cols = list(range(X.shape[1]))
    study = optuna.create_study(direction="maximize", sampler=TPESampler(seed=SEED))
    study.optimize(lambda t: cv_auc(name, suggest_params(name, t), X, y, all_cols, folds),
                   n_trials=n_trials, n_jobs=1)
    params = suggest_params(name, optuna.trial.FixedTrial(study.best_params))
    return params, float(study.best_value), study.trials_dataframe(attrs=("number", "value"))


def run_job(X, y, train_idx, test_idx, name, fold, n_trials=N_TRIALS, fs_names=None, groups=None):
    """Tune -> FS for one model on one training set; predict the outer test fold if given."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore")  # LightGBM feature-name notices on numpy input
    t0 = time.time()
    Xtr, ytr = X[train_idx], y[train_idx]
    folds = inner_folds(Xtr, ytr, None if groups is None else groups[train_idx])
    params, tune_auc, trials = tune(name, Xtr, ytr, folds, n_trials)
    combos = {"All": dict(cols=list(range(X.shape[1])), cv_auc=tune_auc)}
    for fs in (FS_NAMES if fs_names is None else fs_names):
        cols, auc = FS_FUNCS[fs](name, params, Xtr, ytr, folds)
        combos[fs] = dict(cols=sorted(int(c) for c in cols), cv_auc=float(auc))
    if test_idx is not None:
        for fs, c in combos.items():
            m = fit_model(name, params, Xtr[:, c["cols"]], ytr)
            c["test_prob"] = m.predict_proba(X[test_idx][:, c["cols"]])[:, 1]
    return dict(model=name, fold=fold, params=params, tune_auc=tune_auc, trials=trials,
                combos=combos, train_idx=train_idx, test_idx=test_idx, seconds=time.time() - t0)


def _cached_job(path, use_cache, *args):
    """Run one job, persisting its result to `path` as soon as it finishes (atomic write), so an
    interrupted run only repeats the jobs that were still running. With use_cache=False the job
    is always recomputed (and the file overwritten)."""
    if use_cache and path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    out = run_job(*args)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, path)
    return out


def run_nested(task_key, X_df, y, n_trials=N_TRIALS, n_jobs=N_JOBS, use_cache=True, tag=""):
    """Run all outer-fold jobs + full-data jobs for one task. Cached to results/cache/."""
    cache = CACHE / f"nested_{task_key}{tag}_t{n_trials}.pkl"
    if use_cache and cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    X = X_df.to_numpy(dtype=float)
    y = np.asarray(y)
    jobs = []
    for k, (tr, te) in enumerate(outer_folds(X, y)):
        for m in MODEL_NAMES:
            jobs.append((tr, te, m, k))
    for m in MODEL_NAMES:
        jobs.append((np.arange(len(y)), None, m, "full"))
    # slowest models first for better load balancing
    order = {"CatBoost": 0, "SVM": 1, "RF": 2, "XGBoost": 3, "LightGBM": 4, "LR": 5}
    jobs.sort(key=lambda j: order[j[2]])
    t0 = time.time()
    jdir = CACHE / "jobs" / f"nested_{task_key}{tag}_t{n_trials}"
    out = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(
        delayed(_cached_job)(jdir / f"{k}_{m}.pkl", use_cache, X, y, tr, te, m, k, n_trials)
        for tr, te, m, k in jobs)
    res = dict(task=task_key, features=list(X_df.columns), y=y, jobs=out,
               n_trials=n_trials, wall_seconds=time.time() - t0)
    with open(cache, "wb") as fh:
        pickle.dump(res, fh)
    return res


def profile_groups(X_df):
    """Cluster id = identical encoded predictor profile (proxy for herd x visit; no herd ID exists)."""
    return pd.factorize(X_df.astype(int).astype(str).agg("".join, axis=1))[0]


def run_grouped(task_key, X_df, y, combos, n_trials=N_TRIALS, n_jobs=N_JOBS, use_cache=True):
    """Sensitivity analysis: nested CV where outer AND inner folds keep identical profiles together
    (StratifiedGroupKFold). `combos` = list of (model, fs); tune -> FS re-run in every fold."""
    cache = CACHE / f"grouped_{task_key}_t{n_trials}.pkl"
    if use_cache and cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    X = X_df.to_numpy(dtype=float)
    y = np.asarray(y)
    g = profile_groups(X_df)
    outer = list(StratifiedGroupKFold(OUTER_FOLDS, shuffle=True, random_state=SEED).split(X, y, g))
    jobs = [(tr, te, m, fs, k) for k, (tr, te) in enumerate(outer) for m, fs in combos]
    jdir = CACHE / "jobs" / f"grouped_{task_key}_t{n_trials}"
    out = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_cached_job)(jdir / f"{k}_{m}_{fs}.pkl", use_cache, X, y, tr, te, m, k, n_trials,
                             [] if fs == "All" else [fs], g)
        for tr, te, m, fs, k in jobs)
    oof = {}
    for j, (_, te, m, fs, _) in zip(out, jobs):
        oof.setdefault((m, fs), np.full(len(y), np.nan))[te] = j["combos"][fs]["test_prob"]
    res = dict(task=task_key, y=y, groups=g, combos=combos, oof=oof, jobs=out,
               n_groups=int(g.max() + 1))
    with open(cache, "wb") as fh:
        pickle.dump(res, fh)
    return res
