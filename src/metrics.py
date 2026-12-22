"""Performance metrics, bootstrap CIs, DeLong test and calibration statistics.

Metric implementations are vectorised NumPy (validated against scikit-learn in
the notebook) so that 1000-resample bootstraps over every combination are fast.
The classification threshold is fixed at 0.5 a priori (models use balanced
class weights); no threshold is tuned on outer-test predictions.
"""
import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

from .config import N_BOOT, SEED

METRICS = ["accuracy", "balanced_accuracy", "roc_auc", "pr_auc", "precision", "recall",
           "specificity", "f1", "mcc", "brier"]
METRIC_LABELS = {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
                 "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC", "precision": "Precision (PPV)",
                 "recall": "Sensitivity", "specificity": "Specificity", "f1": "F1",
                 "mcc": "MCC", "brier": "Brier score"}


def _auc(y, p):
    """ROC-AUC via the Mann-Whitney statistic (average ranks handle ties)."""
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = stats.rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _ap(y, p):
    """Average precision (step-wise PR-AUC, identical to sklearn's definition)."""
    if y.sum() == 0:
        return np.nan
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    # collapse tied scores: evaluate precision/recall only at distinct thresholds
    distinct = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tp = np.cumsum(ys)[distinct]
    fp = (distinct + 1) - tp
    prec = tp / (tp + fp)
    rec = tp / y.sum()
    rec_prev = np.r_[0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def compute_metrics(y, p, thr=0.5):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    return dict(accuracy=(tp + tn) / len(y), balanced_accuracy=(sens + spec) / 2,
                roc_auc=_auc(y, p), pr_auc=_ap(y, p), precision=prec, recall=sens,
                specificity=spec, f1=f1, mcc=mcc, brier=float(np.mean((p - y) ** 2)),
                tn=tn, fp=fp, fn=fn, tp=tp)


def bootstrap_ci(y, p, n_boot=N_BOOT, seed=SEED, alpha=0.05, groups=None):
    """Percentile 95% CI for every metric; resamples subjects with replacement
    (resamples containing a single class are redrawn). With `groups`, whole clusters
    are resampled (cluster bootstrap)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    rng = np.random.RandomState(seed)
    n, out = len(y), {m: [] for m in METRICS}
    if groups is not None:
        groups = np.asarray(groups)
        members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    while len(out["accuracy"]) < n_boot:
        if groups is None:
            idx = rng.randint(0, n, n)
        else:
            idx = np.concatenate([members[i] for i in rng.randint(0, len(members), len(members))])
        if y[idx].min() == y[idx].max():
            continue
        m = compute_metrics(y[idx], p[idx])
        for k in METRICS:
            out[k].append(m[k])
    return {k: tuple(np.nanpercentile(v, [100 * alpha / 2, 100 * (1 - alpha / 2)])) for k, v in out.items()}


# ---------------------------------------------------------------------------
# DeLong test for two correlated ROC curves (Sun & Xu 2014 fast algorithm)
# ---------------------------------------------------------------------------
def _structural_components(y, p):
    pos, neg = p[y == 1], p[y == 0]
    m, n = len(pos), len(neg)
    tx, ty, tz = stats.rankdata(pos), stats.rankdata(neg), stats.rankdata(np.r_[pos, neg])
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n          # per-positive components
    v10 = 1 - (tz[m:] - ty) / m      # per-negative components
    return auc, v01, v10


def delong_test(y, p1, p2):
    """Two-sided DeLong test of H0: AUC1 == AUC2 (paired predictions on the same subjects)."""
    y = np.asarray(y).astype(int)
    a1, v01a, v10a = _structural_components(y, np.asarray(p1, float))
    a2, v01b, v10b = _structural_components(y, np.asarray(p2, float))
    s01 = np.cov(np.vstack([v01a, v01b]))
    s10 = np.cov(np.vstack([v10a, v10b]))
    S = s01 / len(v01a) + s10 / len(v10a)
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return a1, a2, 0.0, 1.0
    z = (a1 - a2) / np.sqrt(var)
    return a1, a2, float(z), float(2 * stats.norm.sf(abs(z)))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]))
    return adj


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def calibration_stats(y, p, eps=1e-6):
    """Calibration-in-the-large (intercept with logit(p) as offset) and calibration slope
    (logistic regression of y on logit(p)); ideal values 0 and 1."""
    y = np.asarray(y).astype(int)
    lp = logit(np.clip(np.asarray(p, float), eps, 1 - eps))

    def nll_int(a):
        q = np.clip(expit(a + lp), eps, 1 - eps)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))
    citl = minimize_scalar(nll_int, bounds=(-10, 10), method="bounded").x
    # slope: unpenalised logistic regression y ~ a + b*lp (Newton-Raphson)
    Z = np.column_stack([np.ones_like(lp), lp])
    beta = np.zeros(2)
    for _ in range(100):
        q = expit(Z @ beta)
        W = q * (1 - q) + 1e-12
        step = np.linalg.solve(Z.T @ (Z * W[:, None]), Z.T @ (y - q))
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return dict(citl=float(citl), slope=float(beta[1]),
                brier=float(np.mean((p - y) ** 2)), brier_null=float(np.mean((y.mean() - y) ** 2)))


def reliability_curve(y, p, n_bins=8):
    """Quantile-binned observed vs mean predicted probability with Wilson 95% CIs."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for k in np.unique(b):
        sel = b == k
        n, obs = sel.sum(), y[sel].mean()
        z = 1.96
        centre = (obs + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
        half = z * np.sqrt(obs * (1 - obs) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
        rows.append((p[sel].mean(), obs, centre - half, centre + half, n))
    return np.array(rows)
