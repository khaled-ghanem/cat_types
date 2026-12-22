# 00 — Data audit (`Data.xlsx`, sheets 1–3)

Generated during Step 0, before any modelling. All numbers can be reproduced by
`analysis.ipynb` §1–2 (`src/audit.py`). The full Table 1 (every level, n (%) per class)
is in `results/table1.xlsx`.

## 0. The dataset is not morphometric

The task brief describes "morphometric/biological features of animals". The workbook
contains no measurements. Every predictor is **categorical**: host attributes, herd
management and sampling context recorded for dairy cows and buffaloes with or without
mastitis. Consequences for the pipeline:

* Univariate statistics are **n (%) per class with χ² / Fisher exact tests**, plus
  bias-corrected Cramér's V and odds ratios. t-tests and Mann–Whitney tests do not apply.
* Collinearity is measured with **Cramér's V** instead of Pearson/Spearman correlation.
* There are no left/right measurements, continuous ratios or indices to engineer
  (see methods log §3).
* Class-wise violin/box plots are meaningless for 0/1 variables. They are replaced by
  **class-wise prevalence plots with Wilson 95% CIs** (Figure 10).

## 1. Sheets, targets and classes

| | Sheet name in workbook | Target (`Status`) | Negative (0) | Positive (1) | n | Prevalence of positive |
|---|---|---|---|---|---|---|
| **T1** | `Normal Vs subclinical mas` | Normal vs subclinical mastitis | Normal 293 | Subclinical 196 | 489 | 40.1% |
| **T2** | `Mastitis vs subclinical mas` | Clinical vs subclinical mastitis | Subclinical 196 | Clinical ("Mastitis") 58 | 254 | 22.8% |
| **T3** | `Normal Vs mastistis` | Normal vs clinical mastitis | Normal 293 | Clinical ("Mastitis") 58 | 351 | 16.5% |

The target is unambiguous: `Status` in every sheet. "Mastitis" is read as **clinical
mastitis** because the workbook uses it as the counterpart of "subclinical mastitis". The
diagnostic criteria (clinical signs, CMT, SCC thresholds) are **not recorded in the file**.
The minority class is coded 1 in every task. The fourth sheet (`Singl vs mixed infection`) is
out of scope and was not used.

## 2. How the three sheets relate (decides whether cross-sheet comparisons are meaningful)

* All three sheets are **pairwise contrasts of a single cohort of 547 animals** with a
  three-level outcome: Normal (IDs 1–293), clinical mastitis (IDs 294–351) and subclinical
  mastitis (IDs 352–547).
* Every animal has identical predictor values in every sheet it appears in. This was
  checked for all 12 variables and every ID.
* The sheets therefore **share animals**: Normal animals appear in T1 and T3,
  subclinical in T1 and T2, clinical in T2 and T3. They also share the same 12 predictors.
  Sheet 2 additionally carries eight pathogen-culture indicators and `Infection_type`.
* **Implication:** cross-sheet comparisons are meaningful **descriptively**, because the
  population, predictors and pipeline are the same. They are **not statistically
  independent**, so no formal test compares AUCs between sheets. The three binary tasks
  are a one-vs-one decomposition of a 3-class problem.

## 3. Variables, types, missingness

| Raw column | Clean name | Type / levels | Notes |
|---|---|---|---|
| (unnamed col. 1) | `ID` | integer | **Dropped. Leakage:** IDs are blocked by class (1–293 normal, 294–351 clinical, 352–547 subclinical). |
| `Species.` | Species | cow / buffalo | **Dropped from modelling:** fully determined by Breed (buffalo ⇔ Egyptian breed, all 80 buffaloes). |
| `Breed.` | Breed | Friesian, Native, Egyptian (buffalo), Simmental, Mixed native, Moblih | "Moblih" is kept as spelled. Its meaning is not documented. |
| `Age` | Age | 2–5 y / 5–9 y | Banded. Exact ages not available. |
| `Location` | Location | Sharkia / El-Dakhlia | Governorate. |
| `Season` | Season | Autumn, Spring, Summer, Winter | Presumably the season of sampling (not documented). |
| `Breeding.system` | Breeding_system | farm / backyard | |
| `Hygien` | Hygiene | good / bad | Scoring criteria not documented. |
| `Feeding.system` | Feeding_system | good / bad | Scoring criteria not documented. |
| `Milking.system` | Milking_system | machine / manual | **Dropped from modelling:** identical to Breeding_system (farm ⇔ machine, backyard ⇔ manual in all 547 animals). |
| `Milking.day` | Milking_day | 2 / 3 | **Meaning unclear.** Probably milkings per day, but this is not documented, so it is kept under its original name. |
| `Parity` | Parity | <4 / ≥4 | |
| `Cattle.farm` | Cattle_farm | <300 / ≥300 | **Meaning unclear.** Possibly herd size (head of cattle). Kept under its original name. |
| `Status` | target | see §1 | |
| `Infection_type` (sheet 2) | — | single / mixed | **Not used.** It is the target of the out-of-scope sheet 4 and a deterministic function of the pathogen columns (see §6). |
| 8 pathogen columns (sheet 2) | `Path_*` | 0/1 | Used only in a sensitivity analysis of T2 (see methods log §8). |

* **Missing values:** none in any of the three sheets.
* **dtypes:** all predictors are text except `Milking.day` (integer 2/3) and the pathogen
  indicators (integer 0/1).
* **Constant columns:** none.
* **Near-constant levels (<5% of a sheet):** Breed = Mixed native (T1, T3), Moblih (all
  three sheets; 10 animals in total and **none** with clinical mastitis), and Simmental (T3).
  They are kept: excluding them would be a data-driven decision, and the FS methods can
  discard them.

## 4. Data-entry artefact → target leakage (critical)

The raw text spelling of several predictors **differs by class**. The subclinical group
was evidently entered separately, with different capitalisation:

| Variable | Normal / Clinical spelling | Subclinical spelling |
|---|---|---|
| Species | `Cow`, `Buffalo` | `cow`, `buffalo` |
| Breed | `Egyptian`, `Mixed native`, `Moblih` | `egyptian`, `MiXed native`, `moblih` |
| Feeding.system | `Bad` (normal) | `bad` (subclinical **and** clinical) |

In T1, for example, the spelling of `Species` alone separates the classes perfectly
(262 `Cow` + 31 `Buffalo` are all Normal; 163 `cow` + 33 `buffalo` are all subclinical).
Any encoder that treats the raw strings as categories would learn this artefact and report
near-perfect accuracy. **All text is stripped and lower-cased before encoding.** Trailing
spaces (e.g. `"Friesian "`, `"Good "`, `"El-Dakhlia "`) are also removed.

> **Action for the authors:** please confirm with whoever entered the data that
> the subclinical records were collected under the same protocol and in the same herds as the
> others. Separate data entry is harmless in itself. If the groups also came from different
> farms or time periods, the management variables partly encode *where/when an animal was
> sampled* rather than risk. The file cannot tell us which.

## 5. Duplicates and herd structure

* There are **no duplicated IDs**.
* Many animals share an **identical predictor profile**, because 12 low-cardinality
  categorical variables allow only a limited number of combinations: T1 has 105 distinct
  profiles among 489 animals, T2 84 among 254, and T3 98 among 351. These are different
  animals (distinct IDs), so they are **retained**. Profiles containing both classes cover
  359/489 (T1), 116/254 (T2) and 214/351 (T3) animals. Even a perfect model on these
  features cannot separate those animals.
* The six management variables (Location, Breeding system, Hygiene, Feeding, Milking.day,
  Cattle.farm) take only **10 distinct combinations** across the 547 animals. One of them
  covers 256 animals. They behave like **herd-level** attributes, but **there is no herd/farm
  identifier**. Animals from the same herd are therefore not independent, and the effective
  sample size for the management variables is far smaller than n. Clustered (grouped) CV or
  mixed models cannot be applied without a herd ID. This is reported as a limitation, and
  odds ratios in Table 1 should be read as unadjusted, animal-level associations.

## 6. Other inconsistencies

* Sheet 2, **ID 329** (clinical): `Infection_type = mixed` but all eight pathogen
  indicators are 0. In every other animal, "single" ⇔ exactly one pathogen and "mixed" ⇔ ≥2.
  The record is kept (the field is not used in the primary analysis). Please verify it.
* In the shared master cohort, Species ⇔ Breed (Egyptian) and Breeding_system ⇔
  Milking_system are perfectly aliased (Cramér's V = 1.00). Milking_day is near-aliased with
  Breeding_system (V = 0.94) and Cattle_farm (V = 0.87), and Cattle_farm with
  Breeding_system (V = 0.93).

## 7. Association structure (master cohort, n = 547; bias-corrected Cramér's V)

| | Breed | Location | Season | Breeding | Hygiene | Feeding | Milking.day | Cattle.farm | Parity | Age |
|---|---|---|---|---|---|---|---|---|---|---|
| Breed | 1 | 0.66 | 0.26 | 0.84 | 0.62 | 0.50 | 0.77 | 0.81 | 0.21 | 0.07 |
| Location | | 1 | 0.43 | 0.77 | 0.55 | 0.57 | 0.82 | 0.71 | 0.14 | 0.03 |
| Breeding system | | | | 1 | 0.65 | 0.47 | 0.94 | 0.93 | 0.15 | 0.00 |
| Hygiene | | | | | 1 | 0.72 | 0.65 | 0.60 | 0.16 | 0.04 |
| Milking.day | | | | | | | 1 | 0.87 | 0.18 | 0.04 |

The management variables form one **highly collinear block**. All 276 *farm*-system animals
are machine-milked, have Milking.day = 3, come from Sharkia, and have good hygiene and good
feeding. 93% of them have Cattle.farm ≥ 300 and 82% are Friesian. The 271 *backyard* animals
are manually milked, 94% have Milking.day = 2, and all have Cattle.farm < 300. They are mostly
Native (48%) or Egyptian buffalo (30%), and 74% come from El-Dakhlia. **Bad hygiene (59% of
backyard animals) and bad feeding (36%) occur only in backyard herds.** Age and Parity are
nearly independent of the block. Consequences:

* Individual management "effects" are **not separately identifiable**. A model can use any
  member of the block interchangeably, which is why feature-selection frequencies (Fig. 8)
  and SHAP rankings (Fig. 9) spread importance across the block.
* L2-penalised LR is used (not unpenalised), and interpretation focuses on the block rather
  than single coefficients.

## 8. Table 1 — univariate associations (summary)

Tests: Pearson χ² (Fisher exact for 2×2 tables with an expected count <5). Effect sizes are
bias-corrected Cramér's V and the OR (Woolf 95% CI) for binary variables, with the OR given
as odds of the positive class in the exposed level. q = Benjamini–Hochberg FDR over the 12
variables within each sheet.

**T1 — Normal (293) vs Subclinical (196).** All 12 variables have q < 0.05.

| Variable | V | OR (95% CI), exposed level | q |
|---|---|---|---|
| Breed | 0.31 | — (6 levels; Friesian 62% of normal vs 31% of subclinical) | <0.001 |
| Season | 0.23 | — (winter 4% vs 16%; spring 42% vs 26%) | <0.001 |
| Hygiene | 0.23 | bad: 2.86 (1.90–4.28) | <0.001 |
| Location | 0.17 | Sharkia: 0.48 (0.33–0.70) | <0.001 |
| Feeding | 0.16 | bad: 2.38 (1.48–3.83) | <0.001 |
| Milking.day | 0.15 | 3: 0.52 (0.36–0.75) | 0.001 |
| Age | 0.14 | 5–9 y: 0.34 (0.18–0.66) | 0.002 |
| Cattle.farm, Breeding system, Parity, Species | 0.08–0.14 | ≥300: 0.55; farm: 0.56; ≥4: 0.58; buffalo: 1.71 | 0.002–0.044 |

**T2 — Subclinical (196) vs Clinical (58).** **No variable reaches q < 0.05** (smallest
q = 0.27: Breed, Species, Age, Cattle.farm). All Cramér's V values are ≤ 0.15.

**T3 — Normal (293) vs Clinical (58).**

| Variable | V | OR (95% CI) | q |
|---|---|---|---|
| Season | 0.30 | — (winter 26% of clinical vs 4% of normal) | <0.001 |
| Cattle.farm | 0.20 | ≥300: 0.31 (0.17–0.58) | <0.001 |
| Hygiene | 0.19 | bad: 2.92 (1.61–5.31) | 0.001 |
| Species | 0.18 | buffalo: 3.22 (1.62–6.39) | 0.002 |
| Breed | 0.16 | — | 0.030 |
| Breeding system / Milking system | 0.11 | farm: 0.53 (0.30–0.93) | 0.044 |
| Feeding, Milking.day, Location, Parity, Age | ≤0.074 | — | ≥0.13 |

## 9. Unsupervised separability (nMDS on simple-matching distance, 12 variables)

| Task | Kruskal stress-1 | PERMANOVA pseudo-F | R² | p (999 perm.) |
|---|---|---|---|---|
| T1 Normal vs Subclinical | 0.122 | 18.25 | 0.036 | 0.001 |
| T2 Clinical vs Subclinical | 0.120 | 0.29 | 0.001 | 0.733 |
| T3 Normal vs Clinical | 0.132 | 6.81 | 0.019 | 0.004 |

The class explains **≤ 3.6%** of the multivariate dispersion in every sheet, so the classes
overlap heavily. For T2 there is **no detectable multivariate difference at all**. Expect at
best moderate discrimination for T1 and T3, and near-chance discrimination for T2.

## 10. Audit conclusions that drive the modelling plan

1. Harmonise case and whitespace first. This is mandatory to remove the leakage.
2. Drop the ID, and drop the two aliased variables (Species and Milking system), leaving
   12 − 2 = 10 source variables → **18 binary model features**.
3. n is modest and the minority class is small (58 in T2/T3), so use nested CV rather than a
   single 80/20 split (methods log §4).
4. Imbalance (prevalence 16–40%) calls for balanced class weights, PR-AUC, MCC and balanced
   accuracy alongside AUC.
5. T2 is expected to be close to chance, and this will be reported as such.
