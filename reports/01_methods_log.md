# 01 — Methods log (modelling plan and justification of every choice)

Reference implementation: `ML_Forensic/Final_code_v2.ipynb` (Int J Legal Med 2026,
doi:10.1007/s00414-026-03951-6), **Framework 2 = hyperparameter tuning → feature selection**.
This log records what was kept, what was changed and why. The reasons come from the data
audit (`00_data_audit.md`).

## 1. Scope and targets
* Three binary tasks, one per in-scope sheet. **T1** Normal vs Subclinical, **T2** Clinical vs
  Subclinical, **T3** Normal vs Clinical. Positive class = minority / more severe state.
  Sheet 4 is ignored.
* Each task is analysed independently, with the same pipeline and seed.
* Cross-task results are compared descriptively only, because the tasks share animals
  (audit §2).

## 2. Cleaning (deviation: new step, required by the data)
* Strip whitespace and lower-case every text value **before anything else**. The raw letter
  case encodes the class (audit §4). Without this, the leakage would produce near-perfect,
  meaningless accuracy.
* Drop `ID` (class-blocked → leakage).
* Drop **Species** (≡ Breed: the Egyptian-breed indicator *is* the buffalo indicator) and
  **Milking system** (≡ Breeding system). Perfectly aliased duplicates add no information.
  They would double-count one factor in FS-frequency and SHAP summaries.
* No rows removed: there are no missing values, and identical profiles are distinct animals
  (audit §5).

## 3. Encoding and feature engineering (deviation from reference)
* Every predictor is categorical. Each one is coded 0/1 with a **fixed, pre-specified
  codebook** (`src/data.py::CODEBOOK`). Binary variables get one indicator for the "exposure"
  level. The multi-level variables Breed (6 levels) and Season (4) are fully one-hot coded,
  because penalised and tree models do not need a dropped reference level. This gives
  **18 features**.
* The codebook estimates nothing from data. Applying it before splitting is therefore
  leakage-free, and it is equivalent to an encoder fitted inside each fold with the level
  list fixed in advance. All data-dependent steps (scaling, tuning, FS) are fitted inside
  training folds only.
* **No feature engineering.** The reference created ratios, bilateral means and asymmetry
  indices from continuous left/right CT measurements. None of these exist here, and no
  biologically meaningful derived variable can be built from banded categorical fields
  without inventing domain rules. Interactions (e.g. hygiene × system) are left to the
  tree-based learners.
* **No imputation**, because nothing is missing. **Scaling** (`StandardScaler` in a
  `Pipeline`) applies to LR and SVM only. Tree models receive raw 0/1 features, as in the
  reference.

## 4. Evaluation design (deviation: nested CV instead of a single 80/20 split)
* A single stratified 80/20 split would leave **12 positives** in the T2/T3 test sets. Hold-out
  AUC on 12 positives has a 95% CI roughly ±0.15 wide and depends heavily on which 12
  animals land in the test set.
* **Nested cross-validation** is used for all three tasks, for consistency:
  * **Outer loop:** stratified 5-fold (`random_state = 42`), used only for performance
    estimation. Every animal is predicted exactly once, by a model that never saw it.
  * **Inner loop:** stratified 5-fold CV inside each outer-training set, used for every
    decision: Optuna objective, FS scoring and model/FS choice. Metric = ROC-AUC, as the
    brief requires.
* The "test set" of the brief corresponds to the **outer test folds**. They are touched
  once, to produce out-of-fold predictions, and never inform tuning, FS, model choice or
  threshold.
* **Reported estimates.**
  1. **Per-combination outer performance:** pooled out-of-fold predictions of each
     (model, FS) pair. This feeds the leaderboard, with every combination reported.
  2. **CV-best combination:** the combination with the highest **mean inner-CV AUC** over
     the five outer training sets. It is chosen by CV and never by outer/test performance,
     and it is the task's **final model**.
  3. **Nested-procedure estimate:** within each outer fold, the combination with the best
     inner-CV AUC *of that fold* predicts that fold. This is the strictly unbiased estimate of
     the whole Tune→FS→select pipeline (Varma & Simon 2006; Cawley & Talbot 2010). It is
     reported as the headline "expected performance". (2) can be very slightly optimistic,
     because the selection criterion averages inner-CV scores from different outer folds.
* **Final, deployable model:** the CV-best (model, FS) pair is re-tuned and re-selected on
  **all** data of the task (same procedure). Its hyperparameters and feature subset are
  exported, and SHAP is computed on it.
* Single outer repeat. Repeating the outer loop would multiply run time with all
  6 models × 5 FS methods × 50 trials. Partition variability is shown instead as the SD of
  per-fold outer AUCs.

## 5. Models (as reference, with class weighting)
* LR (L2; `C` tuned), SVM-RBF (`C`, `gamma`), Random Forest, XGBoost, CatBoost, LightGBM.
* **Balanced class weights for every model, in every task.** The minority prevalence is 40%,
  23% and 17%, so one rule is applied throughout. XGBoost uses
  `scale_pos_weight = n_neg/n_pos`, computed on the data each fit sees.
  Consequence: predicted probabilities are shifted towards 0.5 (prevalence-corrected).
  Discrimination is unaffected and calibration is worse. Calibration is reported and
  interpreted with that in mind.
* Threshold fixed **a priori at 0.5**. With balanced weights this targets balanced
  sensitivity/specificity. No threshold is optimised.
* Search ranges are narrowed for 18 binary features and n ≤ 489: depth 2–6 for boosting,
  ≤ 400 trees, plus regularisation and leaf-size parameters. No model was dropped. All six can
  be fitted at this sample size.
* Reproducibility: `SEED = 42` for every splitter, sampler, model and bootstrap.
  Each fit is single-threaded. Parallelism is over jobs (joblib/loky), so results do not
  depend on thread scheduling.

## 6. Framework 2: Tune → FS
1. **Tuning:** Optuna TPE (`seed = 42`), **50 trials** per model per training set (brief:
   ≥ 25). The objective is the mean inner 5-fold AUC on **all 18 features**. Best trial
   parameters are kept.
2. **Feature selection with the tuned hyperparameters fixed.** Every candidate subset is
   scored by inner-CV AUC on the same inner folds as tuning:
   * **Backward elimination:** greedy removal of the feature whose removal gives the best AUC.
     The best subset seen is kept, and equal AUC with fewer features is preferred. Stops
     after 4 non-improving steps (as reference).
   * **Forward selection:** greedy addition with patience 4 (as reference).
   * **RFE (deviation):** step-1 recursive elimination ranked by the **tuned model's own
     importance** (|coef| for LR, impurity/gain importance for trees), re-fitted after each
     removal. Every subset size is scored, and the best size is kept. The reference ranked
     with a fixed Random Forest for every model. Using the tuned model is closer to the
     intent of Framework 2. SVM-RBF has no native importance and keeps an RF ranker.
   * **SelectKBest (ANOVA F):** F-statistics on the training data, with k swept 1…18.
     For 0/1 features the F-test is equivalent to a two-proportion test.
   * **LASSO:** L1-penalised logistic regression with `C` chosen by inner-CV AUC and
     balanced weights, on standardised features. Non-zero coefficients form the subset, which
     is then scored with the tuned target model.
3. **Grid:** 6 models × 5 FS = **30 combinations per task**. The tuned model on all features
   is also reported as a **reference row**. It is not eligible for selection, because
   Framework 2 prescribes FS.
4. **Selection by inner-CV AUC only** (ties → fewer features).
* Known optimism: FS rankers (RFE ranking, F-scores, LASSO) are fitted on the whole
  outer-training set and then scored by CV on that same set. This inflates **inner** AUCs
  slightly, as in the reference. Outer estimates are unaffected, because FS never sees the
  outer test fold. Inner–outer gaps are shown in the leaderboard heatmap (Fig. 3).

## 7. Metrics and statistics
* Accuracy, balanced accuracy, ROC-AUC, PR-AUC (average precision), precision, sensitivity
  (recall), specificity, F1, MCC and Brier score, all on pooled outer out-of-fold
  predictions.
* **95% CIs:** percentile bootstrap over animals, 1000 resamples, seed 42.
* **DeLong test:** pairwise AUC comparison of the top-3 combinations (and of the
  all-features LR baseline) against the CV-best combination on the same animals, with Holm
  adjustment. Pooled out-of-fold predictions are paired by animal.
* **Calibration** of the final combination: reliability curve (quantile bins, Wilson CIs),
  calibration-in-the-large (intercept with logit-offset), calibration slope, and Brier score
  vs the null Brier score (prevalence model).
* **Interpretability:** SHAP on the final model fitted on all data. TreeExplainer is used for
  the boosted trees (log-odds) and RF (probability), exact linear SHAP for LR, and
  permutation SHAP for SVM. **Selection frequency** is computed over all
  5 folds × 6 models × 5 FS = 150 selections per task, overall and per FS method.
* **Unsupervised view:** nMDS on simple-matching (Hamming) distance between animals' raw
  categorical profiles, with Kruskal stress-1 and PERMANOVA (999 permutations). Small random
  jitter is added for display only, because many animals share identical profiles.

## 8. Sensitivity analysis: T2 with pathogen indicators
* Sheet 2 includes eight culture results (Corynebacterium, Staphylococci, CNS,
  Streptococci, *Mycoplasma bovis*, *E. coli*, *Pseudomonas*, *Klebsiella*). They are
  **not** in the primary analysis, for three reasons:
  1. They do not exist for normal animals, so including them would make T2 incomparable
     with T1/T3.
  2. They are laboratory findings on the infected quarter, i.e. characteristics of the
     disease rather than host/management risk factors. Including them changes the research
     question.
  3. `Infection_type` is a deterministic function of them (audit §6).
* T2 is therefore re-run with 18 + 8 = 26 features (**T2P**) through the identical
  pipeline, as a **secondary** analysis.

## 9. Things deliberately *not* done
* No threshold optimisation, no oversampling (SMOTE etc.; class weights suffice and keep
  rows real), no removal of "outlier" or duplicate profiles.
* No grouped CV **in the primary analysis.** There is no herd identifier. Grouping by the six
  management variables would also be wrong: they take only 10 combinations, one covering 256 animals,
  so it would test extrapolation to unseen management *types*, not to unseen herds.

## 8b. Sensitivity analysis: clustering of identical profiles (added after T1/T2 had run)
* Under standard stratified CV, **83–89% of outer-test animals have an exact twin profile**
  (all 18 features identical) in the training folds. An identical breed × age band × parity ×
  season × location × management profile most plausibly marks animals of **one herd sampled on
  one visit**. Standard CV therefore partly rewards recognising a known herd-visit.
* A diagnostic run with full-data hyperparameters showed AUC drops of 0.04–0.15 when identical
  profiles were kept together. This motivated a proper analysis:
  **nested CV with `StratifiedGroupKFold` in both the outer and the inner loop, group =
  identical profile**. Tune → FS is re-run in every fold. It is applied to each sheet's
  CV-best combination and to the all-features LR baseline.
* CIs for this analysis use a **cluster bootstrap** that resamples whole profiles.
* This estimate is conservative. It answers "how well does the model do for an animal whose
  exact profile was never seen", which is closer to deployment in a new herd. The primary
  (standard-CV) estimate answers "how well does it do in the sampled population".
  Both are reported.
* **Transparency:** this analysis was added post hoc. Two things prompted it: T2 reached an
  outer AUC of about 0.70 although no variable was univariately associated and PERMANOVA
  R² = 0.001, and the profile-overlap diagnostic above showed why that could happen. It is
  reported as a sensitivity analysis. The primary analysis, its selection rule and its numbers
  were not changed.

* No claim of causal risk factors. Associations are unadjusted (Table 1) or model-based
  (SHAP), on a convenience sample with herd clustering.

## 10. Implementation map
`src/config.py` (seed, tasks, budget) · `src/data.py` (cleaning, codebook) · `src/audit.py`
(Table 1, Cramér's V, nMDS, PERMANOVA) · `src/models.py` (factory, search spaces) ·
`src/fs.py` (5 FS methods) · `src/nested.py` (nested-CV runner) · `src/results.py`
(leaderboards, selections) · `src/metrics.py` (metrics, bootstrap, DeLong, calibration) ·
`src/interpret.py` (final refit, SHAP) · `src/plotting.py` (figures) · `analysis.ipynb`
(end-to-end).
