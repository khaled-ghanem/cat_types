"""Global configuration: paths, seed, task definitions and run budget."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "Data.xlsx"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
CACHE = RESULTS / "cache"
for _p in (RESULTS, FIGURES, REPORTS, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# The three in-scope sheets (sheet 4, "Singl vs mixed infection", is ignored).
# Status values are lower-cased/stripped before mapping (see data.clean()).
# `positive` = class coded 1 (the clinically "worse" / minority state).
# ---------------------------------------------------------------------------
TASKS = {
    "T1": dict(sheet="Normal Vs subclinical mas",
               label="Normal vs Subclinical",
               negative="normal", positive="subclinical mastitis",
               neg_name="Normal", pos_name="Subclinical"),
    "T2": dict(sheet="Mastitis vs subclinical mas",
               label="Clinical vs Subclinical",
               negative="subclinical mastitis", positive="mastitis",
               neg_name="Subclinical", pos_name="Clinical"),
    "T3": dict(sheet="Normal Vs mastistis",
               label="Normal vs Clinical",
               negative="normal", positive="mastitis",
               neg_name="Normal", pos_name="Clinical"),
}

# ---------------------------------------------------------------------------
# Evaluation design / budget
# ---------------------------------------------------------------------------
OUTER_FOLDS = 5          # outer loop of nested CV (performance estimation)
INNER_FOLDS = 5          # inner loop (Optuna tuning + feature selection)
N_TRIALS = 50            # Optuna TPE trials per model per training set
N_BOOT = 1000            # bootstrap resamples for 95% CIs
N_JOBS = 15              # parallel worker processes (one model fit = 1 thread)

MODEL_NAMES = ["LR", "SVM", "RF", "XGBoost", "CatBoost", "LightGBM"]
MODEL_LABELS = {"LR": "Logistic regression", "SVM": "SVM (RBF)", "RF": "Random forest",
                "XGBoost": "XGBoost", "CatBoost": "CatBoost", "LightGBM": "LightGBM"}
FS_NAMES = ["Backward", "Forward", "RFE", "SelectKBest", "LASSO"]
REFERENCE_FS = "All"     # tuned model on all features: reference row, not eligible for selection
