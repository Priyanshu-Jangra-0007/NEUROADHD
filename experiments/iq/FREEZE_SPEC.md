# Freeze Specification: Phenotype + Full4 IQ Model (`experiments/iq/`)

**Status:** Exploratory Freeze Spec (No training performed in creating this spec)  
**Reference Implementation:** [run_iq_experiment.py](file:///Users/apple/Documents/Codex/2026-09-29/down/experiments/iq/run_iq_experiment.py) | **Exploratory Results:** [RESULTS.md](file:///Users/apple/Documents/Codex/2026-09-29/down/experiments/iq/RESULTS.md)

> [!CAUTION]
> **Previously Used Subjects Cannot Count as External Validation**  
> All **564** Study 2 subjects and all **153** Study 1 subjects have already been used in model development, LOIO tuning, and exploratory evaluations. Any confirmatory or external validation must use **only** previously unused subjects (Section 6).

---

## 1. Exact Input Features (Zero ADHD Symptom / Diagnosis-Derived Fields)

| Feature | Source Column (`adhd200_preprocessed_phenotypics.tsv`) | Coding & Recoding Rule |
|---|---|---|
| `age_num` | `Age` | Numeric float (years); `-999` or non-numeric → `NaN`. |
| `sex_num` | `Gender` | Numeric (`0` = Female, `1` = Male); `-999` → `NaN`. |
| `hand_num` | `Handedness` | `-999` or `NaN` → `NaN`; categorical ambidextrous `{2, 3}` → `0.5`; continuous negative EHI (`< 0`) → `0.0`; `> 1` → `1.0`; `[0, 1]` preserved (`0` = left, `1` = right, `0.5`/continuous intermediate). |
| `iq_num` | `Full4 IQ` | Numeric float; `-999` or blank/`NaN` → `NaN`. *(Note: IQ instruments differ across sites: `1 = WISC-IV` [KKI], `2 = WASI` [NYU, OHSU], `3 = WISCC-R` [Peking].)* |
| `missing_iq` | Derived from `iq_num` | Binary float: `1.0` if `iq_num` is `NaN`, else `0.0`. |

---

## 2. Frozen Pipeline, Imputation, Scaling & Inner-CV Threshold Selection

- **Preprocessing & Model (fitted strictly on training data):**
  1. `SimpleImputer(strategy="median")`
  2. `StandardScaler()`
  3. `LogisticRegression(C=1.0, l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=1000, random_state=42)`
- **Inner-CV Threshold Selection (used during LOIO evaluation):** Within each outer training fold, `LeaveOneGroupOut()` (site-grouped) generates inner out-of-fold probabilities across training sites, and `τ` is chosen from `np.linspace(0.25, 0.75, 21)` to maximize inner OOF Balanced Accuracy.

---

## 3. Fixed Threshold Rule for New Data (No Tuning on New Data)

- **Fixed Rule:** Prior to scoring any new/unseen dataset, fit the `5`-feature pipeline above on the frozen training cohort (`N=564` or `N=522` 4-site sensitivity) and freeze a single scalar threshold `τ_frozen` computed strictly from that training cohort's site-grouped `LeaveOneGroupOut()` inner OOF probabilities (maximizing Balanced Accuracy over `0.25..0.75` in `0.025` steps).
- **Hard Constraint:** Apply `ŷ = (p >= τ_frozen)` **once** to new data. **Never tune, sweep, or adjust `τ_frozen` on new data.**

---

## 4. Fallback Rule When IQ Is Missing (`PROPOSED AND UNTESTED`)

- **Status:** **`PROPOSED AND UNTESTED`** (this dynamic routing rule was not evaluated in `run_iq_experiment.py`).
- **Rule:** If an entire new site or individual subject lacks `Full4 IQ` (`missing_iq = 1`), route to the `3`-feature Model `(a)` (`age_num`, `sex_num`, `hand_num` only, without `iq_num` or `missing_iq`), using the same `SimpleImputer("median") → StandardScaler() → LogisticRegression(C=1.0, l1_ratio=0.0, class_weight="balanced")` pipeline and its own frozen training-cohort `τ_a`. *(Motivation: in `N=564`, `missing_iq = 1` shifted all `42` `NeuroIMAGE` subjects uniformly to `Sens=0.158, Spec=0.957`.)*

---

## 5. Required Metrics on New Data

- **Primary Metric:** **`ROC-AUC`** with **95% stratified bootstrap CI** (`2,000` resamples, vs. `0.50` chance).
- **Secondary Metrics:** `Balanced Accuracy`, `Accuracy`, `Sensitivity` (ADHD recall), `Specificity` (TDC recall), confusion matrix (`TN/FP/FN/TP`), per-site breakdown, and majority-class accuracy baseline.

---

## 6. Unused ADHD-200 Subjects (Not in `564` Study 2 nor `153` Study 1)

From `adhd200_preprocessed_phenotypics.tsv` (`973` unique subjects total; `564` in Study 2, `153` in Study 1, `95` in both → **`622` previously used**, **`351` unused**):

| Site | Unused $N$ | TDC (`DX=0`) | ADHD (`DX∈{1,2,3}`) | Pending/Other DX | `Full4 IQ` Available | With IQ (`TDC / ADHD`) |
|---|---:|---:|---:|---:|---:|---:|
| `KKI` | 12 | 8 | 4 | 0 | **12 / 12** | `8 / 4` |
| `NYU` | 67 | 20 | 47 | 0 | **65 / 67** | `20 / 45` |
| `OHSU` | 42 | 24 | 18 | 0 | **42 / 42** | `24 / 18` |
| `Peking` | 42 | 23 | 19 | 0 | **42 / 42** | `23 / 19` |
| `NeuroIMAGE` | 24 | 12 | 12 | 0 | **0 / 24** | `0 / 0` |
| `Pittsburgh` | 77 | 73 | 4 | 0 | **77 / 77** | `73 / 4` |
| `WashU` | 61 | 61 | 0 | 0 | **61 / 61** | `61 / 0` |
| `Brown` | 26 | 0 | 0 | 26 | **26 / 26** | `0 / 0` *(pending DX in TSV)* |
| **Total Unused** | **351** | **221** | **104** | **26** | **325 / 351** | **`209 / 90`** (`299` labeled+IQ) |

---

## 7. External Test Set Definition & Governance

- **Included Cohort (`N = 163`):** All previously unused subjects (not in `564` Study 2 nor `153` Study 1) from **`KKI`, `NYU`, `OHSU`, and `Peking`** with a valid diagnosis (`DX ∈ {0, 1, 2, 3}`):
  - **`KKI`:** `N = 12` (`8` TDC, `4` ADHD) — **`12`** with `Full4 IQ` (`8` TDC / `4` ADHD) → frozen Model `(b)`; **`0`** without `Full4 IQ`.
  - **`NYU`:** `N = 67` (`20` TDC, `47` ADHD) — **`65`** with `Full4 IQ` (`20` TDC / `45` ADHD) → frozen Model `(b)`; **`2`** without `Full4 IQ` (`0` TDC / `2` ADHD) → untested fallback Model `(a)`.
  - **`OHSU`:** `N = 42` (`24` TDC, `18` ADHD) — **`42`** with `Full4 IQ` (`24` TDC / `18` ADHD) → frozen Model `(b)`; **`0`** without `Full4 IQ`.
  - **`Peking`:** `N = 42` (`23` TDC, `19` ADHD) — **`42`** with `Full4 IQ` (`23` TDC / `19` ADHD) → frozen Model `(b)`; **`0`** without `Full4 IQ`.
  - **Total External Test Set:** **`N = 163`** (`75` TDC, `88` ADHD) — **`161`** (`75` TDC, `86` ADHD) scored by frozen Model `(b)`, and **`2`** (`0` TDC, `2` ADHD) scored by the `PROPOSED AND UNTESTED` fallback Model `(a)`.
- **Excluded Sites (and Reasons):**
  - **`Pittsburgh` (`N = 77` unused):** Excluded due to extreme class imbalance (`73` TDC vs. `4` ADHD in unused; `94` TDC vs. `4` ADHD across all `98` Pittsburgh subjects) and absence from Study 2 training sites.
  - **`WashU` (`N = 61` unused):** Excluded because it contains **0 ADHD cases** (`61` TDC, `0` ADHD), making per-site ROC-AUC and sensitivity undefined.
  - **`Brown` (`N = 26` unused):** Excluded because all `26/26` subjects have `DX = "pending"` (no valid diagnosis label).
  - *(`NeuroIMAGE`, `N = 24` unused, `12` TDC / `12` ADHD, has `0/24` `Full4 IQ` and is therefore outside the `Full4 IQ` test set; if evaluated separately, it would route solely to the untested fallback `(a)`.)*
- **Governance Rules:**
  1. **Lock Subject IDs First:** The exact `163` subject IDs (`ScanDir ID`s) must be locked in a manifest before any evaluation is run.
  2. **Zero Post-Hoc Tuning:** No hyperparameter, feature, imputation, scaling, or decision-threshold tuning is permitted after seeing any external test results.

VERDICT: PASS — Freeze specification written to `experiments/iq/FREEZE_SPEC.md` without training or modifying any existing files.
