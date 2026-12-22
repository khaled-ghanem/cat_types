# Results summary

Run: seed 42 · nested CV, outer 5 / inner 5 stratified folds · Optuna TPE with 50 trials ·
6 models × 5 FS methods · 1000 bootstrap resamples. All numbers are from `results/`
(`final_metrics_with_CI.xlsx`, `leaderboards.xlsx`, `delong_tests.xlsx`,
`sensitivity_grouped_cv.xlsx`, `key_numbers.json`). Every performance value is out-of-fold:
it comes from animals the model never saw during tuning, feature selection or model choice.

## 1. Key findings in plain language

1. **The three sheets are one cohort viewed three ways.** The data describe 547 cows and
   buffaloes (293 normal, 196 subclinical, 58 clinical mastitis) with 12 categorical
   host/management variables. They are not morphometric measurements. A data-entry artefact
   (letter case differed by group) would have let any model "predict" the class perfectly.
   It was removed before modelling.
2. **Discrimination is moderate and similar in all three sheets.** Outer AUCs are about 0.69–0.72
   for the selected models. Across the 30 model × FS combinations they span 0.69–0.74 (sheet 1),
   0.54–0.73 (sheet 2) and 0.67–0.75 (sheet 3). The data support screening-level risk
   stratification at best, not diagnosis.
3. **Model and feature-selection choice hardly matter.** In every sheet the CV-best
   combination does not differ significantly from the runners-up (DeLong, Holm-adjusted
   p ≥ 0.40). Feature selection did not beat the tuned all-features models on outer data.
4. **Wrapper feature selection is over-optimistic inside CV.** Backward and forward selection
   achieved the highest inner-CV AUCs (0.78–0.82), which is why they were selected. On outer
   data they lost 0.05–0.11 AUC on average, versus 0.03–0.05 for the all-features models. Without
   nested CV, the reported AUCs would have been about 0.78–0.82 instead of about 0.70.
5. **Part of the performance comes from recognising repeated herd-visit profiles.** 83–89% of
   test animals had an identical twin profile in the training data. When identical profiles
   were kept out of training (grouped CV), AUC fell:
   - sheet 1: 0.705 → 0.602
   - sheet 2: 0.692 → 0.618
   - sheet 3: essentially stable, 0.704 → 0.698

   For a genuinely new herd, expect AUC ≈ 0.60–0.70.
6. **Sheet 2 (clinical vs subclinical) has almost no host/management signal.** No variable
   is associated after FDR correction, and PERMANOVA gives R² = 0.001. Its AUC of about 0.69
   depends on profile recognition and drops to 0.62 under grouped CV. **Adding the
   pathogen-culture results raises AUC to 0.81** (ΔAUC = +0.12, DeLong p = 0.013).
   *Mycoplasma bovis*, *Pseudomonas* and *Corynebacterium* are the informative pathogens.
7. **The robust predictors are winter season, bad hygiene, smaller/backyard herds and breed.**
   Features retained in ≥ 90% of the 150 selections per sheet:
   - sheet 1: age 5–9 y (97%), winter (96%), bad hygiene (95%), Friesian breed (95%)
   - sheet 2: Cattle.farm ≥ 300 (95%)
   - sheet 3: Cattle.farm ≥ 300 (100%), winter (96%), bad hygiene (91%)

   The management variables are near-collinear, so "farm system", "Cattle.farm ≥ 300",
   "Milking.day = 3" and "Location" stand for one block (farm vs backyard production) rather
   than separable effects.
8. **Predicted probabilities are not calibrated** (calibration slopes 0.47–0.74). This is
   partly by design, because balanced class weights shift probabilities towards 0.5. In
   sheets 2 and 3 the Brier score is worse than the prevalence-only model (0.211 vs 0.176;
   0.186 vs 0.138). The models rank animals, but their probabilities should not be read as risks.

## 2. Final results per sheet (pooled outer predictions, 95% bootstrap CI)

**CV-best combination** = highest mean inner-CV AUC, i.e. the final model.
**Nested procedure** = model choice repeated inside each outer fold. This is the unbiased
estimate of the whole pipeline.

### Sheet 1 — Normal (293) vs Subclinical (196)

| Estimate | Model + FS | ROC-AUC | Bal. acc. | Sens. | Spec. | PPV | F1 | MCC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| CV-best | LightGBM + Backward | 0.705 (0.654–0.758) | 0.688 (0.648–0.732) | 0.602 (0.535–0.672) | 0.775 (0.725–0.821) | 0.641 (0.569–0.709) | 0.621 (0.566–0.675) | 0.381 (0.298–0.467) | 0.652 (0.586–0.720) | 0.218 (0.195–0.240) |
| Nested procedure | per-fold choice | 0.717 (0.668–0.765) | 0.692 (0.651–0.732) | 0.612 (0.543–0.678) | 0.771 (0.722–0.819) | 0.642 (0.572–0.708) | 0.627 (0.569–0.677) | 0.387 (0.303–0.466) | 0.649 (0.581–0.717) | 0.212 (0.191–0.232) |

Accuracy 0.706 (0.665–0.748). Confusion matrix: TN 227, FP 66, FN 78, TP 118. The final model
uses 12 features.

### Sheet 2 — Subclinical (196) vs Clinical (58)

| Estimate | Model + FS | ROC-AUC | Bal. acc. | Sens. | Spec. | PPV | F1 | MCC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| CV-best | CatBoost + Backward | 0.692 (0.608–0.767) | 0.633 (0.561–0.703) | 0.552 (0.413–0.677) | 0.714 (0.648–0.775) | 0.364 (0.261–0.465) | 0.438 (0.326–0.536) | 0.235 (0.106–0.362) | 0.470 (0.347–0.588) | 0.211 (0.184–0.242) |
| Nested procedure | per-fold choice | 0.715 (0.630–0.791) | 0.666 (0.591–0.734) | 0.586 (0.452–0.708) | 0.745 (0.681–0.802) | 0.405 (0.298–0.512) | 0.479 (0.364–0.576) | 0.295 (0.160–0.420) | 0.523 (0.399–0.635) | 0.197 (0.168–0.229) |
| + pathogens (S1) | XGBoost + Backward | 0.809 (0.738–0.870) | 0.733 (0.661–0.791) | 0.690 (0.571–0.797) | 0.776 (0.717–0.836) | 0.476 (0.366–0.573) | 0.563 (0.460–0.651) | 0.415 (0.288–0.527) | 0.578 (0.448–0.702) | 0.166 (0.137–0.199) |

Accuracy of the CV-best model: 0.677 (0.618–0.732). Prevalence = 0.228, which is the PR-AUC of a
random model. The pathogen nested-procedure AUC is 0.800 (0.728–0.861).

### Sheet 3 — Normal (293) vs Clinical (58)

| Estimate | Model + FS | ROC-AUC | Bal. acc. | Sens. | Spec. | PPV | F1 | MCC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| CV-best | CatBoost + Backward | 0.704 (0.612–0.788) | 0.701 (0.633–0.767) | 0.638 (0.515–0.761) | 0.765 (0.717–0.811) | 0.349 (0.260–0.441) | 0.451 (0.354–0.546) | 0.326 (0.216–0.434) | 0.370 (0.269–0.512) | 0.186 (0.166–0.207) |
| Nested procedure | per-fold choice | 0.661 (0.578–0.736) | 0.604 (0.539–0.670) | 0.328 (0.210–0.452) | 0.881 (0.844–0.918) | 0.352 (0.226–0.481) | 0.339 (0.222–0.451) | 0.214 (0.084–0.342) | 0.313 (0.223–0.448) | 0.161 (0.137–0.184) |

Accuracy of the CV-best model: 0.744 (0.698–0.789). Prevalence = 0.165. The nested procedure
chose an SVM in 2 of 5 folds. SVM probabilities come from Platt scaling, which is fitted to the
observed prevalence and so ignores class weights. At the fixed 0.5 threshold, SVM therefore
predicts few positives, which explains the low nested sensitivity (0.33). The threshold was
fixed a priori and was not changed after seeing this.

### Statistical comparisons (DeLong, Holm-adjusted within sheet)

| Sheet | CV-best vs | ΔAUC | p (Holm) |
|---|---|---|---|
| 1 | CatBoost + Backward / RF + Backward / LR all features | −0.004 / −0.001 / −0.003 | 1.00 / 1.00 / 1.00 |
| 2 | LightGBM + Backward / XGBoost + Backward / LR all features | −0.019 / −0.030 / +0.076 | 0.40 / 0.40 / 0.14 (raw 0.046) |
| 3 | XGBoost + Backward / SVM + Backward / LR all features | −0.017 / −0.002 / +0.024 | 0.96 / 0.96 / 0.80 |
| 2 + pathogens | vs host/management-only CV-best | +0.117 | 0.013 (single test) |

### Sensitivity: grouped CV by identical profile (cluster-bootstrap 95% CI)

| Sheet | Model | Standard CV | Grouped CV |
|---|---|---|---|
| 1 | LightGBM + Backward | 0.705 (0.611–0.771) | 0.602 (0.507–0.666) |
| 1 | LR, all features | 0.708 (0.630–0.764) | 0.659 (0.581–0.717) |
| 2 | CatBoost + Backward | 0.692 (0.573–0.790) | 0.618 (0.523–0.713) |
| 2 | LR, all features | 0.617 (0.507–0.705) | 0.559 (0.448–0.661) |
| 3 | CatBoost + Backward | 0.704 (0.610–0.782) | 0.698 (0.605–0.775) |
| 3 | LR, all features | 0.681 (0.589–0.760) | 0.613 (0.502–0.701) |

## 3. Draft Methods paragraph (for the manuscript)

> **Data and preprocessing.** The dataset comprised 547 cows and buffaloes from Sharkia and
> El-Dakhlia governorates, classified as normal (n = 293), subclinical mastitis (n = 196) or
> clinical mastitis (n = 58). We analysed three binary contrasts: normal vs subclinical
> (n = 489), subclinical vs clinical (n = 254) and normal vs clinical (n = 351). Predictors
> were 12 categorical host and management variables: species, breed, age class, location,
> season, breeding system, hygiene, feeding system, milking system, Milking.day, parity class
> and Cattle.farm class. Text entries were harmonised for letter case and whitespace, because
> raw spelling differed systematically between groups. Two variables were excluded as exact
> aliases (species ≡ breed; milking system ≡ breeding system), and the remaining variables
> were coded as 18 binary indicators with a fixed codebook. There were no missing values.
> Univariate associations were assessed with χ² or Fisher's exact tests, bias-corrected
> Cramér's V and odds ratios, with Benjamini–Hochberg correction. Multivariate separability
> was assessed by non-metric multidimensional scaling and PERMANOVA on simple-matching
> distances.
>
> **Modelling.** Following the "tuning → feature selection" framework of our previous work
> [ref], each contrast was analysed with nested cross-validation: an outer stratified 5-fold
> loop for performance estimation and an inner stratified 5-fold loop for all
> data-dependent decisions. Within each outer-training set, six classifiers (L2-penalised
> logistic regression, RBF-kernel support vector machine, random forest, XGBoost, CatBoost and
> LightGBM; all with balanced class weights) were tuned on all features with Optuna (TPE
> sampler, 50 trials, objective = mean inner-CV ROC-AUC). With the tuned hyperparameters
> fixed, five feature-selection methods were applied: backward elimination, forward
> selection, recursive feature elimination, SelectKBest (ANOVA F) and L1-penalised logistic
> regression. Each subset was scored by inner-CV AUC. The resulting 30 model × method
> combinations were ranked by mean inner-CV AUC; the outer test folds were never used for
> tuning, selection or threshold choice (threshold fixed at 0.5). Performance was computed on
> pooled out-of-fold predictions: accuracy, balanced accuracy, ROC-AUC, PR-AUC, precision,
> sensitivity, specificity, F1, MCC and Brier score, with 95% percentile bootstrap CIs
> (1000 resamples). We also report the nested-procedure estimate, in which model choice was
> repeated within each outer fold. AUCs were compared with DeLong's test (Holm adjustment), and
> calibration was summarised by calibration intercept and slope. Final models were refitted on
> all data with the same procedure and interpreted with SHAP. Predictor robustness was
> quantified as the selection frequency over 150 fold × model × method selections per contrast.
> Two sensitivity analyses were performed. First, the subclinical-vs-clinical contrast was
> re-analysed with eight pathogen-culture indicators added. Second, the outer and inner folds
> were grouped by identical predictor profile, as a proxy for herd × visit clustering; this
> used StratifiedGroupKFold with cluster-bootstrap CIs. The analysis used Python 3.12,
> scikit-learn 1.8, XGBoost 3.2, CatBoost 1.2.8, LightGBM 4.6, Optuna 4.7 and SHAP 0.51, with
> random seed 42.

## 4. Draft Results paragraph (for the manuscript)

> Univariate analysis showed that all 12 variables differed between normal and subclinical
> animals (FDR q < 0.05; largest effects for breed, V = 0.31, and season, V = 0.23). Seven
> differed between normal and clinical animals (season V = 0.30; Cattle.farm V = 0.20;
> hygiene V = 0.19). None differed between subclinical and clinical animals (all q ≥ 0.27).
> Class membership explained little multivariate variation (PERMANOVA R² = 0.036, 0.001 and
> 0.019, respectively).
>
> In nested cross-validation, the combination with the highest inner-CV AUC was
> LightGBM with backward elimination for normal vs subclinical mastitis (outer AUC 0.705,
> 95% CI 0.654–0.758; balanced accuracy 0.688; MCC 0.381). For subclinical vs clinical mastitis
> it was CatBoost with backward elimination (AUC 0.692, 0.608–0.767; balanced accuracy 0.633;
> MCC 0.235), and for normal vs clinical mastitis it was also CatBoost with backward
> elimination (AUC 0.704, 0.612–0.788; balanced accuracy 0.701; MCC 0.326). When model selection
> was repeated inside each outer fold, AUCs were 0.717 (0.668–0.765), 0.715 (0.630–0.791) and
> 0.661 (0.578–0.736). The outer AUCs of all 30 combinations lay within 0.69–0.74, 0.54–0.73
> and 0.67–0.75. The selected combinations did not differ significantly from the next-best
> combinations or from all-features logistic regression (Holm-adjusted DeLong p ≥ 0.14).
> Inner-CV AUCs of wrapper-selected subsets exceeded outer AUCs by 0.05–0.11 on average.
> Winter season, bad hygiene, Cattle.farm < 300, breed and age were the most frequently selected
> predictors. Predicted probabilities were poorly calibrated (slopes 0.47–0.74).
>
> When animals with identical predictor profiles were kept within the same fold, AUCs fell to
> 0.602, 0.618 and 0.698. Adding pathogen-culture indicators to the subclinical-vs-clinical
> contrast increased AUC to 0.809 (0.738–0.870; ΔAUC = +0.117, DeLong p = 0.013). *Mycoplasma
> bovis*, *Pseudomonas* and *Corynebacterium* were among the most influential features.

## 5. Limitations to state in the paper

* There is no herd identifier, so animals are clustered within herds and visits. Standard
  CV is therefore optimistic, and the grouped-CV analysis is only a proxy.
* The predictors are coarse categories (age bands, parity < 4 / ≥ 4, two-level hygiene and
  feeding). The meanings of `Milking.day`, `Cattle.farm`, "Moblih" and the hygiene/feeding
  scoring are undocumented.
* The management variables are near-collinear, so their individual effects are not identifiable.
* The subclinical group was entered separately; whether it was sampled under the same
  protocol and in the same herds is unknown.
* The sample is small for the clinical class (58), so CIs are wide.
* The analysis is single-centre and cross-sectional, with no external validation.
* Probabilities are not calibrated for clinical use.
