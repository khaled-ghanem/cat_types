"""Data audit utilities: Table 1, association structure, ordination."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS

from .config import SEED
from .data import RAW_TO_CLEAN, SHARED_VARS, load_raw


# ---------------------------------------------------------------------------
# Raw-coding artefacts (letter case / trailing spaces) vs class
# ---------------------------------------------------------------------------
def casing_artefacts(sheet):
    """For each text column, list raw spellings that collapse to the same value
    after cleaning, with their class distribution (exposes leakage via case)."""
    raw = load_raw(sheet)
    rows = []
    for c in raw.columns:
        if c in ("ID", "Status") or pd.api.types.is_numeric_dtype(raw[c]):
            continue
        norm = raw[c].astype(str).str.strip().str.lower()
        for val, sub in raw.groupby(norm):
            spellings = sub[c].astype(str).unique()
            if len(spellings) > 1:
                for sp in spellings:
                    vc = sub.loc[sub[c].astype(str) == sp, "Status"].astype(str).str.strip().value_counts()
                    rows.append({"variable": RAW_TO_CLEAN.get(c, c), "clean_value": val,
                                 "raw_spelling": repr(sp), **vc.to_dict()})
    return pd.DataFrame(rows).fillna(0)


# ---------------------------------------------------------------------------
# Effect sizes / tests for categorical predictors
# ---------------------------------------------------------------------------
def cramers_v(x, y, bias_correction=True):
    ct = pd.crosstab(x, y).to_numpy()
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.sum()
    phi2 = chi2 / n
    r, k = ct.shape
    if bias_correction:  # Bergsma (2013)
        phi2c = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
        rc, kc = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
        d = min(kc - 1, rc - 1)
        return np.sqrt(phi2c / d) if d > 0 else np.nan
    return np.sqrt(phi2 / min(k - 1, r - 1))


def odds_ratio_ci(a, b, c, d):
    """OR (exposed among positives a/b vs negatives c/d), Woolf CI; Haldane +0.5 if a zero cell."""
    if min(a, b, c, d) == 0:
        a, b, c, d = a + .5, b + .5, c + .5, d + .5
    orr = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return orr, np.exp(np.log(orr) - 1.96 * se), np.exp(np.log(orr) + 1.96 * se)


def bh_fdr(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


# exposure level for odds ratios (OR = odds of the positive class, exposed vs unexposed)
OR_LEVEL = {"Species": "buffalo", "Age": "5-9y", "Location": "sharkia", "Breeding_system": "farm",
            "Hygiene": "bad", "Feeding_system": "bad", "Milking_system": "machine", "Milking_day": 3,
            "Parity": ">=4", "Cattle_farm": ">=300"}


def table1(df, neg_name, pos_name, variables=SHARED_VARS):
    """n (%) per class for every level; chi-square (or Fisher exact for 2x2 tables
    with an expected count < 5); bias-corrected Cramer's V; OR for binary variables;
    Benjamini-Hochberg FDR across variables."""
    y = df["y"]
    n0, n1 = (y == 0).sum(), (y == 1).sum()
    rows, var_rows = [], []
    for v in variables:
        ct = pd.crosstab(df[v], y).reindex(columns=[0, 1], fill_value=0)
        exp = stats.contingency.expected_freq(ct.to_numpy())
        if ct.shape == (2, 2) and (exp < 5).any():
            test, p = "Fisher exact", stats.fisher_exact(ct.to_numpy())[1]
        else:
            test, p = "Chi-square", stats.chi2_contingency(ct.to_numpy(), correction=False)[1]
        cv = cramers_v(df[v], y)
        orr = lo = hi = np.nan
        if ct.shape[0] == 2:   # OR for the "exposure" level used in the model coding
            lvl = OR_LEVEL.get(v, ct.index[1])
            a, b = ct.loc[lvl, 1], n1 - ct.loc[lvl, 1]
            c, d = ct.loc[lvl, 0], n0 - ct.loc[lvl, 0]
            orr, lo, hi = odds_ratio_ci(a, b, c, d)
        var_rows.append(dict(Variable=v, Test=test, p=p, CramersV=cv, OR=orr, OR_lo=lo, OR_hi=hi,
                             OR_level=str(lvl) if ct.shape[0] == 2 else ""))
        for lvl in ct.index:
            rows.append({"Variable": v, "Level": str(lvl),
                         f"{neg_name} (n={n0})": f"{ct.loc[lvl, 0]} ({100 * ct.loc[lvl, 0] / n0:.1f}%)",
                         f"{pos_name} (n={n1})": f"{ct.loc[lvl, 1]} ({100 * ct.loc[lvl, 1] / n1:.1f}%)"})
    vt = pd.DataFrame(var_rows)
    vt["q_FDR"] = bh_fdr(vt["p"])
    t = pd.DataFrame(rows).merge(vt, on="Variable", how="left")
    # show test statistics only on the first row of each variable
    first = ~t["Variable"].duplicated()
    for c in ["Test", "p", "q_FDR", "CramersV", "OR", "OR_lo", "OR_hi", "OR_level"]:
        t[c] = t[c].where(first, other=np.nan if c not in ("Test", "OR_level") else "")
    return t, vt


def association_matrix(df, variables=SHARED_VARS):
    """Bias-corrected Cramer's V between every pair of predictors."""
    m = pd.DataFrame(np.eye(len(variables)), index=variables, columns=variables)
    for i, a in enumerate(variables):
        for b in variables[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = cramers_v(df[a], df[b])
    return m


# ---------------------------------------------------------------------------
# Ordination: non-metric MDS on simple-matching (Hamming) distance + PERMANOVA
# ---------------------------------------------------------------------------
def nmds(df, variables=SHARED_VARS, seed=SEED):
    codes = np.column_stack([pd.factorize(df[v])[0] for v in variables])
    D = squareform(pdist(codes, metric="hamming"))
    mds = MDS(n_components=2, metric_mds=False, metric="precomputed", n_init=4, init="random",
              max_iter=500, random_state=seed, normalized_stress=True)
    emb = mds.fit_transform(D)
    return emb, float(mds.stress_), D


def permanova(D, groups, n_perm=999, seed=SEED):
    """One-way PERMANOVA (Anderson 2001) on a distance matrix. Returns pseudo-F, R2, p."""
    rng = np.random.RandomState(seed)
    groups = np.asarray(groups)
    n = len(groups)
    D2 = D ** 2

    def stat(g):
        sst = D2[np.triu_indices(n, 1)].sum() / n
        ssw = 0.0
        for lvl in np.unique(g):
            idx = np.where(g == lvl)[0]
            sub = D2[np.ix_(idx, idx)]
            ssw += sub[np.triu_indices(len(idx), 1)].sum() / len(idx)
        k = len(np.unique(g))
        ssa = sst - ssw
        return (ssa / (k - 1)) / (ssw / (n - k)), ssa / sst

    f_obs, r2 = stat(groups)
    perm = np.array([stat(rng.permutation(groups))[0] for _ in range(n_perm)])
    p = (1 + (perm >= f_obs).sum()) / (n_perm + 1)
    return f_obs, r2, p
