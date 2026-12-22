# Draft figure captions

All figures are in `figures/` as PNG (600 dpi), PDF (vector) and TIFF (600 dpi, LZW). They are
sized for a double column (175 mm), except Figure S2 (≈125 mm). Font: Arial-metric (Liberation Sans),
≥ 8 pt. Palette: Okabe–Ito / cividis (colour-blind safe). Abbreviations used throughout: AUC, area
under the ROC curve; CI, confidence interval; CV, cross-validation; FS, feature selection;
LR, logistic regression; MCC, Matthews correlation coefficient; SVM, support vector machine;
RF, random forest; SHAP, SHapley Additive exPlanations.

---

**Figure 1. Study design.** The three in-scope sheets are pairwise contrasts of one cohort of
547 cows and buffaloes: 293 normal, 196 with subclinical mastitis and 58 with clinical mastitis.
After a data audit and leakage-safe preprocessing (case/whitespace harmonisation, removal of the
record ID and of two aliased variables), each animal is described by 18 binary host/management
features. Every sheet was analysed with nested cross-validation (seed 42). The outer stratified
5-fold loop estimates performance. Within each outer-training set, six classifiers were tuned on
all features with Optuna (TPE, 50 trials, objective = mean inner 5-fold CV-AUC; Step 1). Five
feature-selection methods were then applied with the tuned hyperparameters fixed (Step 2), and
the 30 model × FS combinations were ranked by inner-CV AUC (Step 3). Outer test folds were used
only to generate predictions. Performance was computed on the pooled outer predictions. The
final model of each sheet was obtained by repeating the same procedure on all data.

**Figure 2. Association structure and unsupervised separability.** (A) Bias-corrected Cramér's V
between the 12 recorded variables in the full cohort (n = 547). Species ≡ Breed and Breeding
system ≡ Milking system (V = 1). Breeding system, Milking.day, Cattle.farm and Location form a near-collinear block
(pairwise V = 0.71–0.94). (B–D) Non-metric multidimensional scaling of simple-matching distances between
animals' categorical profiles for sheet 1 (B), sheet 2 (C) and sheet 3 (D). Points are jittered
slightly because many animals share identical profiles. Kruskal stress-1 and one-way PERMANOVA
(999 permutations) are given below each panel. The class explains ≤ 3.6% of multivariate
dispersion, and nothing detectable in sheet 2 (R² = 0.001).

**Figure 3. Leaderboard of all model × feature-selection combinations.** Rows: FS method. The
last row (separated) is the tuned model on all 18 features, a reference that is not eligible
for selection. Columns: classifier. Left (A, C, E): mean inner-CV AUC over the five
outer-training sets, the only criterion used for model selection. Right (B, D, F): AUC of
the pooled outer (nested-CV test) predictions. The vermilion frame marks the CV-best combination
of each sheet. All panels share one colour scale (0.50–0.90). For backward and forward selection, the inner-CV AUC exceeds the outer AUC by 0.05–0.11 on
average, compared with 0.03–0.05 for the tuned all-features models. Greedy subset search
scored on the same folds is optimistic.

**Figure 4. Performance for sheet 1 (normal vs subclinical mastitis; n = 489, 196 positive).**
(A) ROC curves of the three combinations with the highest inner-CV AUC and of the nested
procedure, which repeats the selection inside each outer fold. The legend gives the AUC with its
95% bootstrap CI (1000 resamples). (B) Precision–recall curves of the same predictions. The
dotted line marks prevalence. (C) Confusion matrix of the CV-best combination
(LightGBM + backward elimination) at the a priori threshold of 0.5, with row percentages.
(D) Calibration: observed proportion versus mean predicted probability in quantile bins
(Wilson 95% CI). Calibration intercept and slope, the Brier score and the Brier score of the
prevalence-only model are shown. The histogram shows the distribution of predicted
probabilities. Balanced class weights shift probabilities towards 0.5, so calibration is
expected to be imperfect. All predictions are out-of-fold.

**Figure 5. Performance for sheet 2 (clinical vs subclinical mastitis; n = 254, 58 positive).**
Panels as in Figure 4. CV-best combination: CatBoost + backward elimination.

**Figure 6. Performance for sheet 3 (normal vs clinical mastitis; n = 351, 58 positive).**
Panels as in Figure 4. CV-best combination: CatBoost + backward elimination.

**Figure 7. Cross-sheet summary.** Outer ROC-AUC (A) and balanced accuracy (B) for each sheet.
Small points: each of the 30 model × FS combinations. Filled diamond: the CV-best
combination. Open circle: the nested procedure. Bars: 95% bootstrap CI. Dotted line: chance.
The sheets share animals and are therefore compared descriptively only.

**Figure 8. Robustness of predictors: feature-selection frequency.** Percentage of the
150 outer-fold selections per sheet (5 folds × 6 models × 5 FS methods) that retained each
feature (bars). Markers give the frequency within each FS method (30 selections each). Features
are ordered by mean frequency across sheets. Dotted line: 50%.

**Figure 9. SHAP explanations of the final models.** The final model of each sheet is the
CV-best combination re-tuned and re-selected on all data. Sheet 1: LightGBM + backward
elimination, 12 features (A, B). Sheet 2: CatBoost + backward elimination, 10 features (C, D).
Sheet 3: CatBoost + backward elimination, 10 features (E, F). Left: SHAP values per animal
(log-odds of the positive class) for the 10 most important features; vermilion = feature present,
blue = absent. Right: mean |SHAP|. Because the management variables are near-collinear
(Fig. 2A), importance attributed to one member of the block (e.g. farm system, Cattle.farm ≥ 300,
Milking.day = 3) should be read as importance of the block.

**Figure 10. Class-wise prevalence of the six most important predictors.** Percentage of
animals with each feature in the negative (blue) and positive (vermilion) class, with Wilson
95% CIs. Features are the top six by mean |SHAP| of each sheet's final model. Grey lines connect
the two classes. All predictors are binary, so proportions replace distribution plots.

**Figure S1. Sensitivity analysis: sheet 2 with eight pathogen-culture indicators.**
(A) Outer AUC of every model × FS combination when Corynebacterium, Staphylococci, CNS,
Streptococci, *Mycoplasma bovis*, *E. coli*, *Pseudomonas* and *Klebsiella* culture results are
added (26 features). The vermilion frame marks the CV-best combination (XGBoost + backward
elimination). (B) ROC curves of the CV-best combination without (host/management only) and with
pathogen indicators, with the DeLong test of the AUC difference. (C) Mean |SHAP| of the
pathogen-augmented final model. Purple: pathogen indicators; grey: host/management features.

**Figure S2. Sensitivity analysis: clustering of identical profiles.** Outer ROC-AUC (95% CI)
of each sheet's CV-best combination and of the all-features logistic regression. Filled circles:
standard stratified nested CV. Open squares: nested CV in which both outer and inner folds keep
animals with identical 18-feature profiles together (StratifiedGroupKFold), with tuning and FS
repeated inside every fold. Under standard CV, 83–89% of outer-test animals have an identical
profile in the training folds. CIs are from a cluster bootstrap over profiles (1000 resamples),
so they are wider than in Figures 4–7.
