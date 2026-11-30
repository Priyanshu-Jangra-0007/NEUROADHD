# Exploratory Hybrid & Class-Balanced Modeling Protocol (`HYBRID_PLAN.md`)

> [!WARNING]
> **STRICTLY EXPLORATORY FOLLOW-UP — NO CONFIRMATORY CLAIMS**  
> This experiment is **purely exploratory**: **NYU was scored once in Study 2 and is no longer sealed**, and the outcomes of both Study 2 (`Section 8.1 not met; sealed NYU Inconclusive Zone`) and Study 2b (`"no evidence of incremental connectivity signal in this design"`, OSF [https://osf.io/eqcsb](https://osf.io/eqcsb)) are already known.  
> Any positive signal observed here is strictly a **hypothesis for a new, untouched external cohort**, **not** a confirmatory finding, and **must never be placed on the production dashboard without an explicit exploratory label**.

---

## 1. Research Questions (Two Pre-Registered Pools, `97.5%` CIs)

On the primary clean 5-site cohort (**$N = 564$**; **$N = 620$** as sensitivity), we pre-register **two separate nested questions**, each evaluated against the **`motion_age_sex` covariate-only baseline** (`motion + age + sex`) and the **majority-class dummy accuracy** (`56.91%` [`321 / 564`] on $N = 564$; `54.84%` [`340 / 620`] on $N = 620$), with **paired `97.5%` confidence intervals** (`[1.25%, 98.75%]`, two-sided $\alpha/2 = 0.025$ across two questions):

1. **Question 1 (`Q1_CONN_ONLY`, pool size = `32`):** Can purely connectivity-based pipelines (`HYB_01`–`HYB_29` [`29` base configs] + `ENS_01`–`ENS_03` [`3` connectivity ensembles] = `32` candidates, excluding `*_plus_motion` and covariate ensembles) improve held-out-institution accuracy, balanced accuracy, pooled ROC-AUC, and mean per-site ROC-AUC beyond the **`motion_age_sex` covariate baseline** (historical Study 2b $N = 564$ reference in `RESULTS_SUMMARY.md`: pooled `0.6487`, unweighted mean per-site **`0.6467`** across KKI `0.5149`, NYU `0.6369`, NeuroIMAGE `0.7117`, OHSU `0.6824`, Peking `0.6874`; `RESULTS_SUMMARY.md` records pooled `motion` `0.6110` and `age_sex` `0.5697` without per-institution tables for those two sub-baselines) and majority-class accuracy?
2. **Question 2 (`Q2_COV_INCLUDED`, pool size = `6`):** Can hybrid neuroimaging + covariate pipelines (**`6` candidates**: `HYB_30`, `HYB_31`, `HYB_32` [`3` `*_plus_motion` base configs] + `ENS_04`, `ENS_05`, `ENS_06` [`3` covariate-including ensembles: late fusion and stacking with covariates]) improve held-out-institution accuracy, balanced accuracy, pooled ROC-AUC, and mean per-site ROC-AUC **beyond the `motion_age_sex` covariate-only baseline ONLY** (never vs. `motion`-only or `age_sex`-only) and majority-class accuracy?

---

## 2. Cohorts & Baselines

Reuses the exact label-free Athena CC200 cache (`NeuroADHD/data/athena/features/exploratory_label_free_cache.npz`) and cohort definitions from `scripts/run_exploratory.py` (`rest_1` only):
- **Primary Cohort ($N = 564$):** Quality-controlled cohort after Study 2 Section 5.3 FD exclusion (Peking `189`, KKI `79`, NeuroIMAGE `42`, OHSU `58`, NYU `196`; `321` TDC / `243` ADHD; **majority-class accuracy = `56.91%`**).
- **Sensitivity Cohort ($N = 620$):** Full scanned cohort without motion exclusion (Peking `194`, KKI `83`, NeuroIMAGE `48`, OHSU `79`, NYU `216`; `340` TDC / `280` ADHD; **majority-class accuracy = `54.84%`**).
- **Non-Imaging Baselines (Evaluated on Identical Outer LOIO Folds):**
  - Majority-class dummy baseline (`56.91%` / `54.84%`, AUC `0.5000`)
  - Motion-only Logistic Regression (`[mean_fd_mm, max_disp_mm]`)
  - Age/Sex Logistic Regression (`[age, sex]`, in-fold median-imputed + scaled)
  - Primary covariate baseline & improvement bar: Motion + Age + Sex Logistic Regression (`[mean_fd_mm, max_disp_mm, age, sex]`), recomputed inside each outer LOIO fold (`N = 564` pooled & per-site mean AUC; historical Study 2b reference: pooled `0.6487`, mean per-site `0.6467`)

---

## 3. Nested Leave-One-Institution-Out (LOIO) Design

To prevent hyperparameter-selection optimism ("winner's curse") and threshold overfitting:

1. **Outer Loop (5 Outer Folds):** Each of the 5 institutions (KKI, NeuroIMAGE, OHSU, Peking, NYU) is held out once as the outer test set $S_{\text{outer}}$; the remaining 4 institutions form $S_{\text{train}}$.
2. **Inner Loop (4 Inner Folds Inside Each $S_{\text{train}}$):** Inside $S_{\text{train}}$, leave-one-institution-out CV across the 4 training institutions produces strict out-of-fold (OOF) probability predictions for every base configuration in the fixed budget.
3. **Strict Label-Isolation Boundary:** Every transformation that inspects training features or labels is fitted **strictly inside the inner training set (for inner OOF predictions) and strictly inside $S_{\text{train}}$ (for outer $S_{\text{outer}}$ predictions)**—**never** touching held-out inner validation rows or outer test rows:
   - `SimpleImputer(strategy="median")` and `StandardScaler()`
   - OLS motion residualization coefficients (`[1, mean_fd_mm, max_disp_mm]`)
   - Riemannian tangent space Fréchet geometric mean $\bar{\Sigma}$ (Ledoit-Wolf covariances precomputed per subject without labels; Fréchet mean fitted only on training folds across the 15 unique 3- and 4-site subsets)
   - `SelectKBest(f_classif, k=100)` ANOVA edge selection
   - `PCA(n_components=30 or 60, random_state=42)` fit on standardized training edges
   - Class balancing / resampling (`SMOTE`, `BorderlineSMOTE`, `ADASYN`, `RandomUnderSampler`) — applied **ONLY after dimension reduction (`30`, `60`, `100`, or `190` dims; never on `17,955` raw edges)**, ONLY on training fold rows, and **never on held-out folds**
   - Stacking logistic meta-learners (`LogisticRegression(C=1.0, class_weight="balanced", random_state=42)`) fitted strictly on inner OOF probabilities (and inner 4-fold cross-fitted OOF meta-probabilities for threshold selection)
   - **Decision threshold $\tau^* \in [0.05, 0.95]$** (`0.01` step): chosen strictly from **inner OOF predictions** maximizing inner OOF balanced accuracy (tie-break: closest to `0.50`). No outer test labels ever influence $\tau^*$.
4. **Separate Nested Selection Inside Each Pre-Registered Pool:**
   - Nested inner-LOIO selection runs **independently inside each pool** inside every outer training fold $S_{\text{train}}$ (maximizing **inner OOF ROC-AUC**, tie-break: inner OOF balanced accuracy, then canonical ID), applying that pool's $S_{\text{train}}$-fitted pipeline and inner-selected $\tau^*_k$ to $S_{\text{outer}}$ and pooling the 5 outer fold predictions:
     - **Q1 Pool (`nested_q1_conn_only`, `32` candidates):** `HYB_01`–`HYB_29` (`29` connectivity-only base configs) + `ENS_01`–`ENS_03` (`3` connectivity-only ensembles).
     - **Q2 Pool (`nested_q2_cov_included`, `6` candidates):** `HYB_30`, `HYB_31`, `HYB_32` (`3` `*_plus_motion` base configs) + `ENS_04`, `ENS_05`, `ENS_06` (`3` covariate-including ensembles: late fusion + stacking with covariates).
   - Each pool receives its own separate `"improvement"` verdict against **`motion_age_sex` ONLY** using `97.5%` paired-bootstrap intervals (`[1.25%, 98.75%]`). Individual candidate outer LOIO scores are also reported diagnostically.

---

## 4. Explicit Fixed Budget (`38` Total Across Two Disjoint Pools: `Q1 = 32`, `Q2 = 6`)

> **Per-Pool Budget & Justification (`Q1 = 32`, `Q2 = 6`, Total = `38`; Zero Free Grids):**  
> The runner and protocol fix two mutually disjoint pre-registered selection pools totaling **`32` base configurations (`HYB_01`–`HYB_32`)** and **`6` hybrid ensembles (`ENS_01`–`ENS_06`)** (`38` total candidates; every candidate uses `random_state = 42`):
> - **`Q1_CONN_ONLY_IDS` (`32` candidates):** `29` connectivity-only base configs (`HYB_01`–`HYB_29`, consisting of `24` core representation/learner/balancing configs `HYB_01`–`HYB_24` + `3` within-institution $z$-scoring configs `HYB_25`–`HYB_27` replacing ComBat 1-for-1 + `2` stricter low-motion training subsets `mean FD <= 0.20 mm` `HYB_28`–`HYB_29`) plus `3` connectivity-only ensembles (`ENS_01`–`ENS_03`).
> - **`Q2_COV_INCLUDED_IDS` (`6` candidates):** `3` paired `"with motion"` ablation base configs (`HYB_30`–`HYB_32`, matched to `HYB_12`/`HYB_22`, `HYB_01`, and `HYB_25`) plus `3` covariate-including ensembles (`ENS_04`–`ENS_06`: late fusion with `motion_age_sex` and stacking including covariates).

### 4.1 Feature Representations (Including Within-Site Standardization & Motion Variants)
1. `pearson_k100`: Fisher-$z$ Pearson upper-triangle edges ($17,955$) $\to$ in-fold `SelectKBest(f_classif, k=100)` ($100$ features)
2. `graph_deg`: Node-level graph features — signed weighted nodal degree (row-mean Fisher-$z$ connectivity to the $K-1=189$ other CC200 ROIs per node; $190$ features, label-free, avoids $17,955$-edge noise)
3. `pca_30`: Standardized Pearson Fisher-$z$ edges $\to$ in-fold `PCA(n_components=30)` ($30$ features)
4. `pca_60`: Standardized Pearson Fisher-$z$ edges $\to$ in-fold `PCA(n_components=60)` ($60$ features)
5. `tangent_k100`: Ledoit-Wolf shrinkage covariance (per subject) $\to$ in-fold Fréchet mean tangent projection ($18,145$, strictly fit and projected separately on training vs. held-out rows) $\to$ `SelectKBest(f_classif, k=100)` ($100$ features)
6. `resid_k100`: Motion-residualized Fisher-$z$ edges (in-fold OLS against `[mean_fd_mm, max_disp_mm]`) $\to$ `SelectKBest(f_classif, k=100)` ($100$ features)
7. `site_z_k100` / `site_z_pca30` *(replaces ComBat 1-for-1 without changing budget size)*: **Why ComBat was replaced:** In strict LOIO, an unseen held-out institution receives neutral batch parameters ($\gamma^* = 0, \delta^* = 1$, i.e., **no site-specific adjustment**), so ComBat harmonizes training institutions only and leaves test-site scanner offset uncorrected. Instead, **label-free within-institution standardization** (`within_institution_zscore`) $z$-scores every edge using strictly the target institution's own feature distribution ($\mu_s, \sigma_s$), applied **identically** to every training institution and the held-out institution (zero label access, zero cross-institution leakage), followed by in-fold `SelectKBest(k=100)` or `PCA(30)` fit on training sites only. **Transductive limitation:** within-institution $z$-scoring is strictly **transductive** (it relies on the held-out institution's own unlabeled feature batch statistics) and therefore **cannot be applied to a single new subject** without a site calibration cohort.
8. `strict_fd_020_pearson_k100` / `strict_fd_020_resid_k100`: **Stricter-FD training filter** fitted strictly on training scans with `mean_fd_mm <= 0.20 mm` (applied before feature selection/residualization/training; evaluated on all held-out test subjects for apples-to-apples outer comparison).
9. `*_plus_motion`: Appends `[mean_fd_mm, max_disp_mm]` (standardized in-fold) directly to connectivity/harmonized features for direct with-vs-without-motion comparison.

### 4.2 Learners (6 Model Families)
Every learner is wrapped in `make_pipeline(StandardScaler(), estimator)` fit strictly on training data (re-standardizing post-SMOTE/RUS arrays) with raised, uniform iteration budgets so linear solvers converge deterministically:
- `l2_lr`: `LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, tol=1e-4, random_state=42)`
- `enet_lr`: `LogisticRegression(C=1.0, l1_ratio=0.5, solver="saga", max_iter=10000, tol=1e-3, random_state=42)` (Elastic-Net via `l1_ratio=0.5` in scikit-learn 1.9+)
- `linear_svm`: `CalibratedClassifierCV(LinearSVC(C=1.0, dual="auto", max_iter=20000, tol=1e-3, random_state=42), method="sigmoid", cv=3)` (Platt calibration on training data only)
- `rf`: `RandomForestClassifier(n_estimators=50, max_depth=3, max_features="sqrt", random_state=42, n_jobs=1)`
- `et`: `ExtraTreesClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1)`
- `hgb`: `HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.05, l2_regularization=1.0, random_state=42)`

### 4.3 Balancing Strategies (6 Modes)
- `none`, `class_weight` (`class_weight="balanced"`), `smote` (`SMOTE`), `borderline_smote` (`BorderlineSMOTE`), `adasyn` (`ADASYN`, falling back to unchanged `(X_tr, y_tr)` if ADASYN raises `"No samples will be generated"` on balanced sub-folds), and `rus` (`RandomUnderSampler`). All synthetic/undersampling methods act exclusively post-dimension-reduction on training folds.

### 4.4 The 32 Pre-Declared Base Configurations (`HYB_01`–`HYB_32`)

Selected systematically across the `24` core representation/learner/balancing pairs plus `8` site-harmonization and motion-handling comparisons:

| ID | Representation | Learner | Balancing | Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `HYB_01` | `graph_deg` (`190`) | `l2_lr` | `class_weight` | Low-dim nodal connectivity baseline |
| `HYB_02` | `graph_deg` (`190`) | `rf` | `smote` | Nonlinear nodal hubs + SMOTE (`190`d) |
| `HYB_03` | `graph_deg` (`190`) | `hgb` | `none` | Unweighted gradient-boosted nodal degrees |
| `HYB_04` | `graph_deg` (`190`) | `enet_lr` | `rus` | Sparse/dense linear nodal model + undersampling |
| `HYB_05` | `pca_30` (`30`) | `l2_lr` | `none` | Unbalanced linear on top 30 connectivity PCs |
| `HYB_06` | `pca_30` (`30`) | `l2_lr` | `smote` | Linear + SMOTE in dense 30-PC manifold |
| `HYB_07` | `pca_30` (`30`) | `enet_lr` | `borderline_smote` | Elastic-Net + boundary oversampling (30 PCs) |
| `HYB_08` | `pca_30` (`30`) | `linear_svm` | `class_weight` | Platt-calibrated SVM on 30 PCs |
| `HYB_09` | `pca_60` (`60`) | `et` | `adasyn` | Randomized trees + ADASYN on 60 PCs |
| `HYB_10` | `pca_60` (`60`) | `hgb` | `class_weight` | Balanced gradient boosting on 60 PCs |
| `HYB_11` | `pearson_k100` (`100`) | `rf` | `class_weight` | Locked Study 1/2 RF reference |
| `HYB_12` | `pearson_k100` (`100`) | `l2_lr` | `class_weight` | Linear comparator on top-100 Fisher-$z$ edges |
| `HYB_13` | `pearson_k100` (`100`) | `enet_lr` | `smote` | Elastic-Net + SMOTE post-ANOVA (`k=100`) |
| `HYB_14` | `pearson_k100` (`100`) | `linear_svm` | `borderline_smote` | Platt SVM + BorderlineSMOTE post-ANOVA |
| `HYB_15` | `pearson_k100` (`100`) | `et` | `rus` | ExtraTrees + RandomUnderSampler post-ANOVA |
| `HYB_16` | `pearson_k100` (`100`) | `hgb` | `smote` | HistGradientBoosting + SMOTE post-ANOVA |
| `HYB_17` | `tangent_k100` (`100`) | `l2_lr` | `class_weight` | Riemannian tangent linear baseline |
| `HYB_18` | `tangent_k100` (`100`) | `enet_lr` | `smote` | Tangent Elastic-Net + SMOTE post-`k=100` |
| `HYB_19` | `tangent_k100` (`100`) | `linear_svm` | `class_weight` | Tangent Platt SVM |
| `HYB_20` | `tangent_k100` (`100`) | `et` | `borderline_smote` | Tangent ExtraTrees + BorderlineSMOTE |
| `HYB_21` | `resid_k100` (`100`) | `rf` | `class_weight` | Study 2b `CFG_09` residualized RF reference |
| `HYB_22` | `resid_k100` (`100`) | `l2_lr` | `class_weight` | Motion-deconfounded linear model |
| `HYB_23` | `resid_k100` (`100`) | `hgb` | `adasyn` | Deconfounded HistGB + ADASYN post-`k=100` |
| `HYB_24` | `resid_k100` (`100`) | `linear_svm` | `rus` | Deconfounded Platt SVM + undersampling |
| `HYB_25` | `site_z_k100` (`100`) | `l2_lr` | `class_weight` | Label-free within-site $z$-score + ANOVA `L2 LR` |
| `HYB_26` | `site_z_pca30` (`30`) | `l2_lr` | `smote` | Label-free within-site $z$-score + PCA(30) + SMOTE |
| `HYB_27` | `site_z_k100` (`100`) | `rf` | `class_weight` | Label-free within-site $z$-score + Balanced RF |
| `HYB_28` | `strict_fd_020_pearson_k100` (`100`) | `rf` | `class_weight` | Stricter-FD (`<= 0.20 mm`) training filter + RF |
| `HYB_29` | `strict_fd_020_resid_k100` (`100`) | `l2_lr` | `class_weight` | Stricter-FD (`<= 0.20 mm`) training filter + OLS resid LR |
| `HYB_30` | `pearson_k100_plus_motion` (`102`) | `l2_lr` | `class_weight` | Direct with-motion counterpart to `HYB_12` / `HYB_22` |
| `HYB_31` | `graph_deg_plus_motion` (`192`) | `l2_lr` | `class_weight` | Direct with-motion counterpart to `HYB_01` |
| `HYB_32` | `site_z_k100_plus_motion` (`102`) | `l2_lr` | `class_weight` | Direct with-motion counterpart to `HYB_25` |

### 4.5 The 6 Pre-Declared Hybrid Ensembles (`ENS_01`–`ENS_06`)

All meta-learners (`ENS_03`–`ENS_06`) use `LogisticRegression(C=1.0, class_weight="balanced", random_state=42)` fitted strictly on inner 4-fold OOF probabilities inside $S_{\text{train}}$ (using nested 4-fold inner cross-fitting of the meta-learner to select $\tau^*$), never touching outer test data:
1. `ENS_01`: **Soft Voting (Connectivity Diverse Fixed Set)** — equal-weight probability average across `[HYB_01, HYB_06, HYB_11, HYB_17, HYB_21]`.
2. `ENS_02`: **Soft Voting (Connectivity Top-3 Inner OOF)** — equal-weight probability average of the top 3 non-failed connectivity base configs selected strictly on inner OOF AUC inside $S_{\text{train}}$.
3. `ENS_03`: **Stacking Meta-Learner (Connectivity Only)** — logistic meta-learner fit on inner OOF probabilities of `[HYB_01, HYB_06, HYB_11, HYB_14, HYB_17, HYB_21]`.
4. `ENS_04`: **Late Fusion (Best Inner Connectivity + Combined Covariate Model)** — 2-feature logistic meta-learner on `[p_motion_age_sex, p_best_conn_base]`.
5. `ENS_05`: **Stacking Including Combined Covariates** — logistic meta-learner on inner OOF probabilities from `[p_motion_age_sex, HYB_01, HYB_06, HYB_11, HYB_17, HYB_21]`.
6. `ENS_06`: **Stacking Including Separate Confound Models + Top-3 Connectivity** — logistic meta-learner on `[p_motion, p_age_sex, p_top3_conn_inner...]`.

---

## 5. Metrics & Pre-Declared "Improvement" Criterion

### Reported Metrics (Pooled & Per-Institution, Dual `97.5%` Bootstrap CIs with $B_{\text{boot}} = 2,000$)
- **ROC-AUC (Co-Primary: Pooled ROC-AUC and Mean Per-Institution ROC-AUC):**
  - **Pooled Outer ROC-AUC** across all held-out outer predictions (`pooled.roc_auc`).
  - **Mean Per-Institution ROC-AUC (Co-Primary):** Unweighted mean of the `5` within-institution held-out ROC-AUCs (`mean_site(per_institution[site].roc_auc)` and contrast `mean_site(per_institution[site].vs_motion_age_sex.delta_auc)`). Because pooled ROC-AUC across institutions with differing ADHD prevalences can be artificially inflated by between-site score/calibration offsets even when within-site discrimination is at chance (`~0.50`), **mean per-site ROC-AUC is a co-primary metric** alongside pooled ROC-AUC so any claimed improvement must hold within sites rather than merely separating higher- vs. lower-prevalence sites.
- **Accuracy** (always reported side-by-side with the **majority-class accuracy**: `56.91%` on $N = 564$, `54.84%` on $N = 620$, plus each site's majority-class accuracy)
- **Balanced Accuracy**, **Sensitivity**, **Specificity**
- **Baselines:** `motion`, `age_sex`, `motion_age_sex` (recomputed inside every outer fold of this experiment)
- **Dual Bootstrap Uncertainty Quantification (`97.5%` CIs, `[1.25%, 98.75%]`):**
  1. **Subject-Level Paired Stratified Bootstrap ($B_{\text{boot}} = 2,000$):** Resamples subjects within class across pooled predictions.
  2. **Institution-Level Cluster Bootstrap ($B_{\text{boot}} = 2,000$):** Resamples the **`5` institutions with replacement** as a sensitivity check. Because $G = 5$ institutions provides far fewer independent cluster degrees of freedom than $N = 564$ subjects, **the institution-level CI is explicitly the more conservative interval**.
- **Paired Bootstrap Contrasts vs. `motion_age_sex` Baseline (`97.5%` CIs):** $\Delta\text{AUC}$ (pooled and per-institution), $\Delta\text{Accuracy}$, $\Delta\text{Balanced Accuracy}$ plus $\text{Accuracy} - \text{Majority Accuracy}$ under **both** subject-level and institution-level bootstraps. For **both Q1 and Q2**, the comparator baseline is **`motion_age_sex` ONLY**.

### Pre-Declared Criterion for "Improvement" (Separate Verdict for Q1 and Q2 on Primary $N = 564$ Outer LOIO)
Evaluated **separately** for `nested_q1_conn_only` (`Q1`) and `nested_q2_cov_included` (`Q2`) against **`motion_age_sex` ONLY**, using **`97.5%` bootstrap intervals (`[1.25%, 98.75%]`)**:
- **(a) Pooled Outer ROC-AUC vs. `motion_age_sex`:** Pooled outer ROC-AUC beats the recomputed `motion_age_sex` baseline with `97.5%` paired stratified bootstrap CI **lower bound strictly $> 0$**.
- **(b) Co-Primary Within-Site Mean ROC-AUC & Cross-Site Consistency:** Unweighted **mean per-institution ROC-AUC** beats the `motion_age_sex` baseline's mean per-institution ROC-AUC with a **within-institution stratified paired-bootstrap** (resampling subjects within each institution, recomputing per-site AUCs and averaging them across all 5 institutions) `97.5%` CI **lower bound strictly $> 0$**, **AND** the model beats the `motion_age_sex` baseline in **at least 4 of the 5 institutions** ($\text{AUC}_{\text{site}} > \text{AUC}_{\text{cov,site}}$ in $\ge 4/5$ sites).
- **(c) Classification Utility Beyond Majority Class & Chance Balanced Accuracy:** Pooled outer **Accuracy** exceeds the majority-class accuracy with `97.5%` bootstrap CI **lower bound strictly $> \text{majority\_acc}$**, **AND** pooled outer **Balanced Accuracy** exceeds `0.50` with `97.5%` bootstrap CI **lower bound strictly $> 0.50$**.

- **Pre-Declared Mandatory Outcome Sentences (`Q1` and `Q2`, Always Reported With Power Table):**
  - If all three criteria **(a)**, **(b)**, and **(c)** hold for that question (`Q1` or `Q2`): **`"a hypothesis for a new cohort; NYU is not sealed, so this is not confirmation"`**
  - Otherwise: **`"no improvement over covariates in this design"`**
  - Both the **`Q1`** and **`Q2`** outcome sentences must **always be reported together alongside the statistical power table below** (so any `"no improvement over covariates in this design"` result is explicitly paired with the detectable-effect limits). (Institution-level $G = 5$ cluster-bootstrap CIs are also reported alongside as a conservative cluster-level sensitivity summary.)

- **Why No Permutation Test Is Used:** No outer permutation $p$-value is computed because the outer LOIO scores produced by the nested inner-LOIO selection procedure already account for configuration and hyperparameter selection (no optimistic in-sample selection bias leaks into the outer test predictions), while paired `97.5%` bootstraps directly evaluate contrast uncertainty against `motion_age_sex` and majority-class accuracy.

### Pre-Freeze Statistical Power & False-Positive Estimates (`Q2` Only; Real Site Sizes)
All values below are **synthetic power estimates** (`50` fixed-seed synthetic datasets per regime, zero early stopping) evaluated using `Q2` nested selection at the real `primary_564` site sizes (`Peking = 189`, `KKI = 79`, `NeuroIMAGE = 42`, `OHSU = 58`, `NYU = 196`; $N = 564$) under the **full three-criterion `(a)+(b)+(c)` verdict** against `motion_age_sex` at `97.5%` paired-bootstrap intervals:

- **Simulation Simplifications:** Each replicate used `n_boot = 200` bootstrap resamples (vs. `2,000` in real execution), a compact surrogate connectivity space (`253` edges from `K = 23` ROIs with `40` signal-carrying edges and no time-series tangent precompute) feeding `HYB_01`, `HYB_12` and all `6` `Q2` candidates (`HYB_30`–`HYB_32`, `ENS_04`–`ENS_06`), and an additive orthogonal Gaussian-latent logistic signal model ($\text{cov\_mean} \approx 0.66$) without scanner-shift batch artifacts.

| Synthetic Regime (50 Fixed Seeds Each, `Q2` Full 3-Criterion Estimate) | Seed Range | Mean Covariate AUC (`motion_age_sex`) | Mean Conn-Only AUC (`Q1` Estimate) | Mean `Q2` Pooled AUC | Criterion Counts `(a)` / `(b)` / `(c)` | Estimated Verdict Rate (`FPR` or `Power`) | Wilson 95% CI |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Null** (`0` connectivity signal; FPR) | `1000–1049` | `0.6589` | `0.4988` | `0.6501` | `0/50` / `0/50` / `26/50` | **`0.0%` (`0/50` FPR estimate)** | **`[0.0%, 7.1%]`** |
| **Additive small signal** (target `~0.55`; realized `0.531`) | `2000–2049` | `0.6637` | `0.5309` | `0.6609` | `2/50` / `0/50` / `29/50` | **`0.0%` (`0/50` power estimate)** | **`[0.0%, 7.1%]`** |
| **Additive modest signal** (target `~0.60`; realized `0.585`) | `3000–3049` | `0.6584` | `0.5854` | `0.6796` | `10/50` / `7/50` / `38/50` | **`10.0%` (`5/50` power estimate)** | **`[4.3%, 21.4%]`** |
| **Additive moderate signal** (realized `0.649`) | `4000–4049` | `0.6642` | `0.6489` | `0.7228` | `37/50` / `26/50` / `49/50` | **`48.0%` (`24/50` power estimate)** | **`[34.8%, 61.5%]`** |
| **Additive strong signal** (realized `0.700`) | `5000–5049` | `0.6751` | `0.6999` | `0.7680` | `50/50` / `49/50` / `50/50` | **`98.0%` (`49/50` power estimate)** | **`[89.5%, 99.6%]`** |

- **Interpretation & Detectable Effect Ceiling:** Under these synthetic estimates, **`a negative result cannot rule out effects smaller than additive connectivity-only AUC ~0.68–0.70`** (where estimated `Q2` full-verdict power reaches `~80%+`; for incremental connectivity signals corresponding to connectivity-only AUC `0.55–0.65`, estimated `Q2` power is `0.0%–48.0%`).
- **Expected `Q1` Outcome:** Because **`Q1`'s comparison bar (`0.649` from `motion_age_sex`) is far above the best connectivity-only AUC seen in Study 2b (`0.551`)**, `Q1` is expected to report `"no improvement over covariates in this design"` (requiring connectivity alone without covariates to exceed covariate-level discrimination across $\ge 4/5$ sites at `97.5%` confidence).

---

## 6. Execution Controls, Failure Policy, Privacy & Runtime Budget

- **Hard Guards (`scripts/run_hybrid_exploration.py`):** Refuses to read any diagnostic label (`DX`) unless `--execute-real` is passed AND annotated Git tag `hybrid-frozen` is an ancestor of `HEAD`. Labels are loaded **only last**, after all label-free inputs are loaded.
- **Privacy:** Subject IDs are never printed to stdout, stderr, checkpoints, or JSON outputs.
- **Stdout Contract:** Prints progress counters only (`[nested ...]`) to stdout during runs (never AUCs, accuracies, or labels).
- **Write-Once Output & Null-Only Checkpointing:** Refuses to overwrite existing `--output` files; optional `--checkpoint` stores only permutation/bootstrap null progress (or completed outer-fold metadata without outer scores) for safe crash recovery.
- **Failure & Non-Convergence Policy:** If a configuration raises an error OR emits a `ConvergenceWarning` during fitting on any fold, the runner logs the `ConvergenceWarning` count per configuration ID and fold (`convergence_warnings_by_config`, `convergence_warnings_by_fold`; counts only), marks that configuration `status = "failed"` (non-converged fits count as failed configurations), and excludes it from inner selection and ensemble inputs so unconverged optimizer states cannot be selected. If all candidates fail on a cohort/fold, raise `RuntimeError`.
- **Resource Budget & >4 Hour Cutoff Rule:** Configured for `--n-workers 1` on an `8 GiB` RAM host with total extrapolated runtime strictly bounded **$\le 4$ hours** (real `n_boot = 2,000` runtime is estimated from measured rehearsal phases prior to freeze). If the extrapolated runtime estimate exceeds `4 hours`, freeze tagging and `--execute-real` execution must stop so candidate budget or bootstrap reductions can be proposed first.
- **Pre-Freeze Null Calibration Rule & Slightly Conservative Offset (10 Synthetic-Label Seeds on Real Label-Free Arrays, `primary_564`, `n_boot = 5`):** Declared prior to running the multi-seed null calibration check: across `10` independent synthetic-label seeds (`--rehearsal` stratified 45%-positive random labels per site on the real `exploratory_label_free_cache.npz` arrays), the **mean outer pooled ROC-AUC** and the **mean per-site ROC-AUC** (averaged across the `10` seeds) must each lie in **`[0.47, 0.53]`**, and **no single seed's pooled outer ROC-AUC may exceed `0.56`**. Because leave-one-institution-out linear/regularized models on unmatched random labels can exhibit slight negative minority/majority score anti-alignment, the observed pure-null calibration offset (**mean per-site AUC around `~0.48`**) is explicitly noted as **slightly conservative** relative to nominal `0.50`. If any calibration criterion fails, halt and investigate for leakage, confounding, or selection instability before creating any freeze tag.
