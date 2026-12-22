"""Publication figure helpers (journal column widths, Okabe-Ito palette, 3 export formats)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D

from .config import FIGURES, MODEL_LABELS, MODEL_NAMES, FS_NAMES, TASKS
from .data import FEATURE_LABELS
from .metrics import compute_metrics, reliability_curve

MM = 1 / 25.4
SINGLE, DOUBLE = 85 * MM, 175 * MM

# Okabe & Ito (2008) colour-blind-safe palette
OI = dict(black="#000000", orange="#E69F00", sky="#56B4E9", green="#009E73", yellow="#F0E442",
          blue="#0072B2", vermillion="#D55E00", purple="#CC79A7", grey="#8C8C8C")
MODEL_COLORS = {"LR": OI["blue"], "SVM": OI["orange"], "RF": OI["green"],
                "XGBoost": OI["vermillion"], "CatBoost": OI["purple"], "LightGBM": OI["sky"]}
FS_MARKERS = {"Backward": "v", "Forward": "^", "RFE": "s", "SelectKBest": "D", "LASSO": "o"}
CLASS_COLORS = (OI["blue"], OI["vermillion"])          # negative, positive
TASK_COLORS = {"T1": OI["blue"], "T2": OI["orange"], "T3": OI["green"], "T2P": OI["purple"]}
SEQ_CMAP = "cividis"
AUC_RANGE = (0.50, 0.90)


def setup_style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next((f for f in ("Arial", "Helvetica", "Liberation Sans") if f in available), "DejaVu Sans")
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [family, "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "legend.title_fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.2,
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 600,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })
    return family


def save(fig, name):
    """PNG (600 dpi) + PDF (vector, embedded TrueType) + TIFF (600 dpi, LZW)."""
    paths = []
    for ext, kw in (("png", {}), ("pdf", {}), ("tiff", {"pil_kwargs": {"compression": "tiff_lzw"}})):
        p = FIGURES / f"{name}.{ext}"
        fig.savefig(p, dpi=600, bbox_inches="tight", pad_inches=0.02, **kw)
        paths.append(p)
    return paths


def panel(ax, letter, x=-0.16, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def flabel(f):
    return FEATURE_LABELS.get(f, f)


def combo_label(model, fs):
    return f"{MODEL_LABELS[model]} + {fs}"


# ---------------------------------------------------------------------------
# Figure 1 – study design
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc, ec, fs=8, bold_first=True, lw=1.0, ls="-", align="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=2))
    lines = text.split("\n")
    n = len(lines)
    lh = 3.55
    y0 = y + h / 2 + (n - 1) * lh / 2
    xt = x + w / 2 if align == "center" else x + 2.2
    for i, ln in enumerate(lines):
        ax.text(xt, y0 - i * lh, ln, ha=align, va="center", fontsize=fs, zorder=3,
                fontweight="bold" if (bold_first and i == 0) else "normal", color="#1E293B")


def _arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.0, ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=8))


def fig_design(info):
    """info: dict with cohort counts, per-task n/pos/neg, n_features, n_trials, folds."""
    W, H = 175, 214
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    C = dict(data=("#FFF7E6", OI["orange"]), prep=("#EAF3FB", OI["blue"]),
             cv=("#F5F5F5", "#64748B"), train=("#E8F4FB", OI["blue"]), test=("#FDECE4", OI["vermillion"]),
             eval=("#E6F5F0", OI["green"]), final=("#F7EAF3", OI["purple"]))
    m = info
    # cohort
    _box(ax, 8, 196, 159, 15,
         f"Source cohort: {m['n_total']} animals (cows and buffaloes) in one workbook\n"
         f"Normal {m['n_normal']}  ·  Subclinical mastitis {m['n_sub']}  ·  Clinical mastitis {m['n_clin']}  ·  "
         f"12 categorical host / management variables", *C["data"])
    xs = [8, 62.5, 117]
    for x, k in zip(xs, ["T1", "T2", "T3"]):
        t = m["tasks"][k]
        _box(ax, x, 172, 50, 17,
             f"Sheet {k[-1]}: {TASKS[k]['label']}\nn = {t['n']}  ({TASKS[k]['neg_name']} {t['neg']} / "
             f"{TASKS[k]['pos_name']} {t['pos']})\npositive-class prevalence {100 * t['pos'] / t['n']:.1f}%",
             *C["data"], fs=8)
        _arrow(ax, x + 25, 196, x + 25, 189)
        _arrow(ax, x + 25, 172, x + 25, 165.5)
    # audit / preprocessing
    _box(ax, 8, 145, 159, 20.5,
         "Data audit and leakage-safe preprocessing\n"
         "Case/whitespace harmonisation (raw letter case identified the class)  ·  record ID dropped\n"
         "Aliased variables removed: Species (≡ Breed), Milking system (≡ Breeding system)\n"
         f"Fixed 0/1 coding → {m['n_features']} binary features  (+{m['n_path']} pathogen indicators: sheet-2 sensitivity analysis)",
         *C["prep"])
    _arrow(ax, 87.5, 145, 87.5, 139)
    # nested CV frame
    ax.add_patch(FancyBboxPatch((4, 30), 167, 109, boxstyle="round,pad=0,rounding_size=2.2",
                                fc="#FAFAFA", ec="#94A3B8", lw=0.9, ls=(0, (4, 2)), zorder=0))
    ax.text(8, 135.3, f"Nested cross-validation, run separately for each sheet  (seed = {m['seed']})",
            fontsize=8, fontweight="bold", color="#334155", va="center")
    _box(ax, 8, 120, 159, 11,
         f"Outer loop: stratified {m['outer']}-fold split (performance estimation)\n"
         f"each fold: outer-training set ≈ {100 - 100 // m['outer']}%  |  outer test fold ≈ {100 // m['outer']}%",
         *C["cv"])
    # outer-training region
    ax.add_patch(FancyBboxPatch((8, 37), 112, 77, boxstyle="round,pad=0,rounding_size=1.8",
                                fc="#F3F9FD", ec=OI["blue"], lw=0.9, zorder=1))
    ax.text(11, 110.5, f"Outer-training set  —  inner stratified {m['inner']}-fold CV, metric = ROC-AUC",
            fontsize=8, fontweight="bold", color=OI["blue"], va="center")
    _box(ax, 12, 88, 104, 18,
         "Step 1  Hyperparameter tuning on the full feature set\n"
         f"Optuna TPE sampler, {m['n_trials']} trials per model, maximise mean inner-CV AUC\n"
         "LR · SVM-RBF · RF · XGBoost · CatBoost · LightGBM  (balanced weights)",
         "white", OI["blue"])
    _arrow(ax, 64, 88, 64, 82)
    _box(ax, 12, 64, 104, 18,
         "Step 2  Feature selection with tuned hyperparameters fixed\n"
         "Backward · Forward · RFE · SelectKBest (ANOVA F) · LASSO (L1-LR)\n"
         "candidate subsets scored by inner-CV AUC (training data only)",
         "white", OI["blue"])
    _arrow(ax, 64, 64, 64, 58)
    _box(ax, 12, 41, 104, 17,
         "Step 3  Model × FS grid: 6 × 5 = 30 combinations\n"
         "ranked by inner-CV AUC → best combination of the fold\n"
         "(tuned model on all features kept as a reference row)",
         "white", OI["blue"])
    # outer test
    _box(ax, 125, 62, 42, 52,
         "Outer test fold\n(≈20% of the sheet)\n\nnever used for tuning,\nfeature selection,\nmodel choice or\nthreshold setting\n\nthreshold fixed at 0.5",
         *C["test"])
    _arrow(ax, 116, 49.5, 146, 49.5, color=OI["vermillion"])
    ax.text(131, 51.5, "predict", fontsize=8, color=OI["vermillion"], ha="center", style="italic")
    ax.plot([146, 146], [62, 49.5], color=OI["vermillion"], lw=1.0, zorder=1)
    _arrow(ax, 146, 49.5, 146, 28, color=OI["vermillion"])
    # final model (left) and evaluation (right)
    _box(ax, 8, 4, 77, 24,
         "Final model and interpretation\nTune → FS → select repeated on all data\n"
         "SHAP (beeswarm, mean |SHAP|) · selection frequency\n"
         f"over {m['n_sel']} fold × model × FS selections · nMDS",
         *C["final"])
    _arrow(ax, 46.5, 41, 46.5, 28, color=OI["purple"], ls=(0, (3, 2)))
    ax.text(48, 34, "same procedure,\nall data", fontsize=8, color=OI["purple"], style="italic", va="center")
    _box(ax, 90, 4, 77, 24,
         "Evaluation (pooled outer predictions)\nAccuracy, balanced accuracy, ROC-AUC, PR-AUC,\n"
         "precision, sensitivity, specificity, F1, MCC, Brier\n"
         f"{m['n_boot']} bootstrap 95% CIs · DeLong tests · calibration",
         *C["eval"])
    return fig


# ---------------------------------------------------------------------------
# Figure 2 – association structure and ordination
# ---------------------------------------------------------------------------
def fig_data_structure(assoc, ords, labels):
    """assoc: Cramer's V DataFrame; ords: {task: (emb, y, stress, (F, R2, p))}."""
    fig = plt.figure(figsize=(DOUBLE, 185 * MM))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.9, 1], hspace=0.42, wspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    v = assoc.to_numpy()
    n = len(assoc)
    mask = np.triu(np.ones_like(v, bool), 0)
    im = ax.imshow(np.ma.masked_where(mask, v), cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(i):
            txt = "1" if v[i, j] >= 0.995 else f"{v[i, j]:.2f}"[1:]
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if v[i, j] < 0.6 else "black")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.set_xlim(-0.5, n - 1.5); ax.set_ylim(n - 0.5, 0.5)
    cax = ax.inset_axes([0.62, 0.62, 0.3, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("Cramér's V (bias-corrected)"); cb.outline.set_linewidth(0.5)
    panel(ax, "A", x=0.0, y=1.0)
    letters = "BCD"
    for k, (task, (emb, y, stress, perm)) in enumerate(ords.items()):
        ax = fig.add_subplot(gs[1, k])
        rng = np.random.RandomState(0)
        e = emb + rng.normal(0, 0.012 * np.ptp(emb, axis=0), emb.shape)  # identical profiles overlap
        for cls in (0, 1):
            s_ = y == cls
            ax.scatter(e[s_, 0], e[s_, 1], s=5, alpha=0.5, lw=0, color=CLASS_COLORS[cls],
                       label=TASKS[task]["pos_name" if cls else "neg_name"])
        ax.set_xlabel("nMDS 1"); ax.set_ylabel("nMDS 2" if k == 0 else "")
        ax.set_xticks([]); ax.set_yticks([])
        F, R2, p = perm
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        ax.text(0.0, -0.2, f"stress {stress:.3f} · R² = {R2:.3f}, {ptxt}", transform=ax.transAxes,
                fontsize=8, va="top")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handletextpad=0.1,
                  columnspacing=0.8, markerscale=1.8, borderaxespad=0.2)
        panel(ax, letters[k], x=-0.12, y=1.02)
    return fig


# ---------------------------------------------------------------------------
# Figure 3 – leaderboard heatmaps
# ---------------------------------------------------------------------------
def _heat(ax, M, rows, cols, vmin, vmax, best=None, fmt="{:.3f}", cbar_label=None, fig=None):
    im = ax.imshow(M, cmap=SEQ_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            val = M[i, j]
            ax.text(j, i, fmt.format(val), ha="center", va="center", fontsize=8,
                    color="white" if (val - vmin) / (vmax - vmin + 1e-12) < 0.55 else "black")
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(rows)))
    ax.set_xticklabels(cols, rotation=35, ha="right"); ax.set_yticklabels(rows)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.axhline(len(rows) - 1.5, color="white", lw=2.2)
    if best is not None:
        i, j = best
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=OI["vermillion"], lw=1.6))
    return im


def fig_leaderboard(lbs, tasks=("T1", "T2", "T3")):
    rows = FS_NAMES + ["All"]
    rlabels = FS_NAMES + ["None (all features)"]
    cols = MODEL_NAMES
    clabels = ["LR", "SVM", "RF", "XGBoost", "CatBoost", "LightGBM"]
    fig, axes = plt.subplots(len(tasks), 2, figsize=(DOUBLE, (58 * len(tasks) + 8) * MM))
    axes = np.atleast_2d(axes)
    letters = iter("ABCDEFGH")
    for r, task in enumerate(tasks):
        lb = lbs[task].set_index(["fs", "model"])
        best = lbs[task].query("eligible").iloc[0]
        bi = (rows.index(best.fs), cols.index(best.model))
        for c, (col, lab) in enumerate([("inner_cv_auc_mean", "Inner-CV AUC (selection criterion)"),
                                        ("outer_roc_auc", "Outer (nested-CV test) AUC")]):
            M = np.array([[lb.loc[(f, m), col] for m in cols] for f in rows])
            ax = axes[r, c]
            vmin, vmax = AUC_RANGE   # one colour scale for every heatmap (comparable across panels)
            im = _heat(ax, M, rlabels, clabels, vmin, vmax, best=bi)
            cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=8)
            if r == 0:
                ax.set_title(lab, fontsize=8, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"Sheet {task[-1] if task != 'T2P' else '2 + pathogens'}\n{TASKS[task[:2]]['label']}",
                              fontsize=8, fontweight="bold")
            else:
                ax.set_yticklabels([])
            if r < len(tasks) - 1:
                ax.set_xticklabels([])
            panel(ax, next(letters), x=-0.42 if c == 0 else -0.03)
    fig.subplots_adjust(hspace=0.12, wspace=0.16)
    return fig


# ---------------------------------------------------------------------------
# Figures 4-6 – per-task performance
# ---------------------------------------------------------------------------
def roc_xy(y, p):
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    distinct = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tps = np.cumsum(ys)[distinct]; fps = (distinct + 1) - tps
    return np.r_[0, fps / (len(y) - y.sum())], np.r_[0, tps / y.sum()]


def pr_xy(y, p):
    order = np.argsort(-p, kind="mergesort")
    ys, ps = y[order], p[order]
    distinct = np.r_[np.flatnonzero(np.diff(ps)), len(ps) - 1]
    tps = np.cumsum(ys)[distinct]; fps = (distinct + 1) - tps
    return np.r_[0, tps / y.sum()], np.r_[1, tps / (tps + fps)]


def fig_task_performance(task, y, curves, cm_entry, cal_entry):
    """curves: list of dicts {label, p, color, ls, auc, lo, hi, ap, ap_lo, ap_hi}.
    cm_entry: (label, p) for the confusion matrix; cal_entry: (label, p, stats)."""
    t = TASKS[task[:2]]
    fig, axes = plt.subplots(2, 2, figsize=(DOUBLE, 190 * MM))
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], ls=":", color=OI["grey"], lw=0.8)
    for c in curves:
        fx, fy = roc_xy(y, c["p"])
        ax.step(fx, fy, where="post", color=c["color"], ls=c.get("ls", "-"), lw=c.get("lw", 1.3),
                label=f"{c['label']}\nAUC {c['auc']:.3f} ({c['lo']:.3f}–{c['hi']:.3f})")
    ax.set_xlabel("1 − Specificity"); ax.set_ylabel("Sensitivity")
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01); ax.set_aspect("equal")
    ax.legend(loc="upper center", fontsize=8, handlelength=1.6, labelspacing=0.4, borderaxespad=0,
              bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.0)
    panel(ax, "A", x=-0.2)
    ax = axes[0, 1]
    prev = y.mean()
    ax.axhline(prev, ls=":", color=OI["grey"], lw=0.8)
    ax.text(0.01, prev - 0.015, f"prevalence = {prev:.3f}", ha="left", va="top", fontsize=8, color=OI["grey"])
    for c in curves:
        r, pr = pr_xy(y, c["p"])
        ax.step(r, pr, where="post", color=c["color"], ls=c.get("ls", "-"), lw=c.get("lw", 1.3),
                label=f"{c['label'].split(' + ')[0].split(' ')[0] if c['label'].startswith('#') else 'Nested'}: "
                      f"PR-AUC {c['ap']:.3f} ({c['ap_lo']:.3f}–{c['ap_hi']:.3f})")
    ax.set_xlabel("Recall (sensitivity)"); ax.set_ylabel("Precision (PPV)")
    ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1.02); ax.set_aspect("equal")
    ax.legend(loc="upper center", fontsize=8, handlelength=1.6, labelspacing=0.4, borderaxespad=0,
              bbox_to_anchor=(0.5, -0.2), ncol=1)
    panel(ax, "B", x=-0.2)
    # confusion matrix
    ax = axes[1, 0]
    lab, p = cm_entry
    m = compute_metrics(y, p)
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    rowpct = cm / cm.sum(1, keepdims=True)
    ax.imshow(rowpct, cmap="Blues", vmin=0, vmax=1)
    names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            col = "white" if rowpct[i, j] > 0.55 else "black"
            ax.text(j, i - 0.18, names[i][j], ha="center", va="center", fontsize=8, color=col)
            ax.text(j, i + 0.02, f"{cm[i, j]}", ha="center", va="center", fontsize=11, fontweight="bold", color=col)
            ax.text(j, i + 0.22, f"({100 * rowpct[i, j]:.1f}%)", ha="center", va="center", fontsize=8, color=col)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels([t["neg_name"], t["pos_name"]]); ax.set_yticklabels([t["neg_name"], t["pos_name"]])
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    ax.set_title(f"{lab}\nbalanced accuracy {m['balanced_accuracy']:.3f}, MCC {m['mcc']:.3f}", fontsize=8)
    panel(ax, "C", x=-0.2)
    # calibration
    ax = axes[1, 1]
    lab, p, st = cal_entry
    rc = reliability_curve(y, p)
    ax.plot([0, 1], [0, 1], ls=":", color=OI["grey"], lw=0.8)
    ax.errorbar(rc[:, 0], rc[:, 1], yerr=[rc[:, 1] - rc[:, 2], rc[:, 3] - rc[:, 1]], fmt="o-",
                color=OI["blue"], ms=3.5, lw=1.0, capsize=2, elinewidth=0.7)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed proportion (95% CI)")
    ax.text(0.03, 0.97, f"Calibration intercept {st['citl']:.2f}\nCalibration slope {st['slope']:.2f}\n"
            f"Brier {st['brier']:.3f} (null {st['brier_null']:.3f})", transform=ax.transAxes,
            va="top", fontsize=8)
    axh = ax.inset_axes([0.0, 0.0, 1.0, 0.08])
    axh.hist(p, bins=30, range=(0, 1), color=OI["grey"], alpha=0.35)
    axh.axis("off")
    ax.set_title(lab, fontsize=8)
    panel(ax, "D", x=-0.2)
    fig.subplots_adjust(hspace=0.95, wspace=0.3)
    return fig


# ---------------------------------------------------------------------------
# Figure 7 – cross-task summary
# ---------------------------------------------------------------------------
def fig_cross_task(lbs, procs, tasks=("T1", "T2", "T3")):
    """Forest plot of outer AUC and balanced accuracy for every eligible combination."""
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 80 * MM), sharey=True)
    for a, (metric, xlab) in enumerate([("roc_auc", "Outer ROC-AUC (95% CI)"),
                                        ("balanced_accuracy", "Outer balanced accuracy (95% CI)")]):
        ax = axes[a]
        ax.axvline(0.5, ls=":", color=OI["grey"], lw=0.8)
        for r, task in enumerate(tasks):
            lb = lbs[task].query("eligible")
            base = len(tasks) - 1 - r
            vals = lb[f"outer_{metric}"].to_numpy()
            jit = np.linspace(-0.28, 0.28, len(vals))
            ax.scatter(vals, base + jit, s=6, color=TASK_COLORS[task], alpha=0.35, lw=0)
            b = lb.iloc[0]
            ax.errorbar(b[f"outer_{metric}"], base + 0.36, xerr=[[b[f"outer_{metric}"] - b[f"outer_{metric}_lo"]],
                        [b[f"outer_{metric}_hi"] - b[f"outer_{metric}"]]], fmt="D", color=TASK_COLORS[task],
                        ms=4, capsize=2, lw=1)
            pm, lo, hi = procs[task][metric]
            ax.errorbar(pm, base - 0.42, xerr=[[pm - lo], [hi - pm]], fmt="o", mfc="white",
                        color=TASK_COLORS[task], ms=4, capsize=2, lw=1)
        ax.set_xlabel(xlab)
        ax.set_xlim(0.3, 1.0)
        panel(ax, "AB"[a], x=-0.05 if a else -0.35)
    axes[0].set_yticks(range(len(tasks)))
    axes[0].set_yticklabels([f"Sheet {t[-1]}\n{TASKS[t]['label']}" for t in tasks][::-1])
    handles = [Line2D([], [], marker="o", ls="", color="k", alpha=0.35, ms=3, label="each model × FS combination"),
               Line2D([], [], marker="D", ls="-", color="k", ms=4, label="CV-best combination"),
               Line2D([], [], marker="o", ls="-", color="k", mfc="white", ms=4, label="nested procedure")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.55, -0.06), fontsize=8)
    fig.subplots_adjust(wspace=0.08, bottom=0.2)
    return fig


# ---------------------------------------------------------------------------
# Figure 8 – feature-selection frequency
# ---------------------------------------------------------------------------
def fig_fs_frequency(freqs, tasks=("T1", "T2", "T3")):
    feats = list(freqs[tasks[0]].index)
    order = sorted(feats, key=lambda f: -np.mean([freqs[t].loc[f, "overall"] for t in tasks]))
    fig, axes = plt.subplots(1, len(tasks), figsize=(DOUBLE, 100 * MM), sharey=True)
    y = np.arange(len(order))[::-1]
    for k, task in enumerate(tasks):
        ax = axes[k]
        fq = freqs[task].loc[order]
        ax.barh(y, 100 * fq["overall"], color=TASK_COLORS[task], alpha=0.35, height=0.75,
                label="overall")
        for fs in FS_NAMES:
            ax.scatter(100 * fq[fs], y, marker=FS_MARKERS[fs], s=11, facecolor="none",
                       edgecolor="#333333", lw=0.7, label=fs, zorder=3)
        ax.axvline(50, ls=":", color=OI["grey"], lw=0.8)
        ax.set_xlim(0, 102); ax.set_xlabel("Selected (%)")
        ax.set_title(f"Sheet {task[-1]}: {TASKS[task]['label']}", fontsize=8)
        panel(ax, "ABC"[k], x=-0.05 if k else -0.6)
    axes[0].set_yticks(y); axes[0].set_yticklabels([flabel(f) for f in order])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, bbox_to_anchor=(0.55, -0.04), fontsize=8,
               handletextpad=0.2, columnspacing=1.0)
    fig.subplots_adjust(wspace=0.08, bottom=0.17)
    return fig


# ---------------------------------------------------------------------------
# Figure 9 – SHAP
# ---------------------------------------------------------------------------
def _beeswarm(ax, sv, Xv, names, top):
    idx = np.argsort(-np.abs(sv).mean(0))[:top]
    rng = np.random.RandomState(0)
    for r, j in enumerate(idx):
        yy = len(idx) - 1 - r
        v = sv[:, j]
        # vertical spread proportional to local density (simple swarm)
        hist, edges = np.histogram(v, bins=40)
        dens = hist[np.clip(np.searchsorted(edges, v) - 1, 0, len(hist) - 1)] / max(hist.max(), 1)
        jit = rng.uniform(-1, 1, len(v)) * 0.36 * dens
        col = np.where(Xv[:, j] > 0.5, OI["vermillion"], OI["blue"])
        ax.scatter(v, yy + jit, c=col, s=2.5, lw=0, alpha=0.7, rasterized=True)
    ax.axvline(0, color=OI["grey"], lw=0.6)
    ax.set_yticks(range(len(idx))); ax.set_yticklabels([flabel(names[j]) for j in idx][::-1])
    return idx


def fig_shap(shaps, tasks=("T1", "T2", "T3"), top=10):
    """shaps: {task: dict(values, X, names, scale, title)}"""
    fig, axes = plt.subplots(len(tasks), 2, figsize=(DOUBLE, (62 * len(tasks)) * MM),
                             gridspec_kw=dict(width_ratios=[1.35, 1]))
    axes = np.atleast_2d(axes)
    letters = iter("ABCDEFGH")
    for r, task in enumerate(tasks):
        s = shaps[task]
        ax = axes[r, 0]
        idx = _beeswarm(ax, s["values"], s["X"], s["names"], top)
        ax.set_xlabel(f"SHAP value ({s['scale']})")
        ax.set_title(f"Sheet {task[-1] if task != 'T2P' else '2 + pathogens'}: {s['title']}", fontsize=8, loc="left")
        panel(ax, next(letters), x=-0.62)
        ax2 = axes[r, 1]
        mabs = np.abs(s["values"]).mean(0)[idx]
        ax2.barh(np.arange(len(idx))[::-1], mabs, color=TASK_COLORS[task], alpha=0.8, height=0.7)
        ax2.set_yticks(np.arange(len(idx))[::-1]); ax2.set_yticklabels([])
        ax2.set_xlabel(f"mean |SHAP| ({s['scale']})")
        panel(ax2, next(letters), x=-0.08)
    handles = [Line2D([], [], marker="o", ls="", color=OI["vermillion"], ms=4, label="feature present (= 1)"),
               Line2D([], [], marker="o", ls="", color=OI["blue"], ms=4, label="feature absent (= 0)")]
    fig.subplots_adjust(hspace=0.45, wspace=0.06, top=0.93)
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.45, 0.955))
    return fig


# ---------------------------------------------------------------------------
# Figure 10 – class-wise prevalence of top features (binary predictors)
# ---------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def fig_feature_prevalence(data, tasks=("T1", "T2", "T3")):
    """data: {task: (X DataFrame, y, list_of_features)}"""
    fig, axes = plt.subplots(1, len(tasks), figsize=(DOUBLE, 82 * MM))
    for k, task in enumerate(tasks):
        X, y, feats = data[task]
        ax = axes[k]
        t = TASKS[task]
        yy = np.arange(len(feats))[::-1]
        for cls, off in ((0, 0.16), (1, -0.16)):
            sub = X[y == cls]
            est = np.array([wilson(sub[f].sum(), len(sub)) for f in feats])
            ax.errorbar(100 * est[:, 0], yy + off, xerr=100 * np.abs(est[:, 1:].T - est[:, 0]), fmt="o",
                        color=CLASS_COLORS[cls], ms=3.5, capsize=1.5, lw=0.9,
                        label=f"{t['pos_name' if cls else 'neg_name']} (n={len(sub)})")
        for i, f in enumerate(feats):
            ax.plot([100 * X[y == 0][f].mean(), 100 * X[y == 1][f].mean()], [yy[i] + 0.16, yy[i] - 0.16],
                    color="#BBBBBB", lw=0.6, zorder=0)
        ax.set_yticks(yy); ax.set_yticklabels([flabel(f) for f in feats])
        ax.set_xlim(-2, 102); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("Animals with feature (%)")
        ax.set_title(f"Sheet {task[-1]}\n{t['label']}", fontsize=8, pad=4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, handletextpad=0.2, borderaxespad=0)
        ax.grid(axis="x", lw=0.4, color="#E5E5E5")
        panel(ax, "ABC"[k], x=-0.9, y=1.0)
    fig.subplots_adjust(wspace=1.15, bottom=0.33)
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figure S1 – T2 sensitivity analysis with pathogen indicators
# ---------------------------------------------------------------------------
def fig_sensitivity(lb_p, y, curves, shap_p, delong_txt):
    """lb_p: leaderboard of T2P; curves: list of ROC-curve dicts (as in fig_task_performance);
    shap_p: dict(values, names, scale) for the T2P final model."""
    fig = plt.figure(figsize=(DOUBLE, 135 * MM))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.55, wspace=0.6)
    ax = fig.add_subplot(gs[0, :])
    rows = FS_NAMES + ["All"]
    lb = lb_p.set_index(["fs", "model"])
    M = np.array([[lb.loc[(f, m), "outer_roc_auc"] for m in MODEL_NAMES] for f in rows])
    best = lb_p.query("eligible").iloc[0]
    im = _heat(ax, M.T, MODEL_NAMES, FS_NAMES + ["None (all)"], *AUC_RANGE,
               best=(MODEL_NAMES.index(best.model), rows.index(best.fs)))
    for ln in list(ax.lines):      # _heat draws a row separator meant for the FS-by-model layout
        ln.remove()
    ax.axvline(len(rows) - 1.5, color="white", lw=2.2)
    ax.set_xticklabels(FS_NAMES + ["None (all)"], rotation=0, ha="center")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01); cb.set_label("Outer AUC"); cb.outline.set_linewidth(0.5)
    panel(ax, "A", x=-0.12)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot([0, 1], [0, 1], ls=":", color=OI["grey"], lw=0.8)
    for c in curves:
        fx, fy = roc_xy(y, c["p"])
        ax.step(fx, fy, where="post", color=c["color"], ls=c.get("ls", "-"), lw=1.3,
                label=f"{c['label']}\nAUC {c['auc']:.3f} ({c['lo']:.3f}–{c['hi']:.3f})")
    ax.set_aspect("equal"); ax.set_xlim(-0.01, 1.01); ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("1 − Specificity"); ax.set_ylabel("Sensitivity")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.25, -0.22), fontsize=8)
    ax.text(0.98, 0.04, delong_txt, transform=ax.transAxes, va="bottom", ha="right", fontsize=8)
    panel(ax, "B", x=-0.3)
    ax = fig.add_subplot(gs[1, 1])
    mabs = np.abs(shap_p["values"]).mean(0)
    idx = np.argsort(-mabs)[:10]
    cols = [OI["purple"] if shap_p["names"][j].startswith("Path_") else OI["grey"] for j in idx]
    ax.barh(np.arange(len(idx))[::-1], mabs[idx], color=cols, height=0.7)
    ax.set_yticks(np.arange(len(idx))[::-1]); ax.set_yticklabels([flabel(shap_p["names"][j]) for j in idx])
    ax.set_xlabel(f"mean |SHAP| ({shap_p['scale']})")
    ax.legend(handles=[Patch(color=OI["purple"], label="pathogen indicator"),
                       Patch(color=OI["grey"], label="host / management")], loc="upper center",
              bbox_to_anchor=(0.4, -0.2), ncol=2)
    panel(ax, "C", x=-0.85)
    return fig


# ---------------------------------------------------------------------------
# Supplementary Figure S2 – standard vs profile-grouped nested CV
# ---------------------------------------------------------------------------
def fig_grouped(rows):
    """rows: DataFrame with task, combo, design ('standard'|'grouped'), auc, lo, hi."""
    tasks = list(dict.fromkeys(rows.task))
    fig, ax = plt.subplots(figsize=(SINGLE * 1.45, 72 * MM))
    ax.axvline(0.5, ls=":", color=OI["grey"], lw=0.8)
    ylabels, ypos, yv = [], [], 0
    for task in tasks:
        sub = rows[rows.task == task]
        for combo in dict.fromkeys(sub.combo):
            for design, off, mk in (("standard", 0.15, "o"), ("grouped", -0.15, "s")):
                r = sub[(sub.combo == combo) & (sub.design == design)].iloc[0]
                ax.errorbar(r.auc, yv + off, xerr=[[r.auc - r.lo], [r.hi - r.auc]], fmt=mk, ms=3.8, capsize=2,
                            lw=1, color=TASK_COLORS[task], mfc="white" if design == "grouped" else TASK_COLORS[task])
            ylabels.append(f"Sheet {task[-1]}: {combo}"); ypos.append(yv); yv -= 1
        yv -= 0.4
    ax.set_yticks(ypos); ax.set_yticklabels(ylabels)
    ax.set_xlabel("Outer ROC-AUC (95% CI)"); ax.set_xlim(0.35, 0.9)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color="k", ms=4, label="standard stratified CV"),
                       Line2D([], [], marker="s", ls="", color="k", mfc="white", ms=4,
                              label="grouped by identical profile")],
              loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, borderaxespad=0.3)
    return fig
