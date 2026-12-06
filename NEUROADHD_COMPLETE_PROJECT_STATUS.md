# NeuroADHD Complete Project Progress Audit

**Audit Date:** December 1, 2026  
**Scope:** End-to-end technical, scientific, governance, and repository audit of the **NeuroADHD** multi-repository workspace (`NEUROADHD` root repository and sibling `NeuroADHD_RawMRI-PipeLine` repository).  
**Privacy & Verification Policy:** Every claim, count, metric, commit hash, and timestamp below is verified directly from source code, saved experiment artifacts, Git metadata, and repository documentation. Zero individual subject IDs are printed; all paths are repo-relative.

---

## 1. Project Overview

### 1.1 What Is NeuroADHD?
**NeuroADHD** is an academic resting-state functional MRI (rs-fMRI) neuroimaging, machine-learning benchmarking, and safety-gated raw-MRI preprocessing project investigating functional connectivity correlates of Attention-Deficit/Hyperactivity Disorder (ADHD) using the public multi-site **ADHD-200** consortium dataset (shared via FCP-INDI / NITRC).

Over October–December 2026, the project evolved across two coordinated GitHub repositories and five functional layers:
1. **`NeuroADHD/`** (Core ML preprocessing & single-subject inference package on Study 1 C-PAC CC200 derivatives).
2. **`NeuroADHD_ModelBenchmark/`** (Site-disjoint model benchmarking, imbalance/covariate/representation ablation studies, locked `Peking_2` test gating, and offline SHAP explainability).
3. **`NeuroADHD_ModelDashboard/`** (FastAPI `:8000` + React 19 / Vite `:5173` interactive research dashboard presenting benchmark results, Study 2 / Study 2b summaries, and live single-subject CSV inference).
4. **Root `scripts/`, `docs/study2/`, `docs/exploratory/`, and `tests/`** (Pre-registered Study 2 Athena replication, Study 2b late-fusion exploratory test, and the pending two-pool Hybrid nested LOIO protocol).
5. **Sibling Repository `NeuroADHD_RawMRI-PipeLine`** (23-stage pure-Python BIDS raw-fMRI preprocessing PoC V2, DICOM-to-BIDS intake, fail-closed HMAC-SHA256 research authorization gate, IEC/DUA governance dossier, and local workbench `:8765`).

### 1.2 What Problem Are We Solving?
Resting-state fMRI ADHD classification suffers from three foundational failure modes in published literature:
1. **Site, Scanner, and Preprocessing Confounding:** Multi-site datasets mix scanners (Siemens, Philips, GE), field strengths, TRs, acquisition protocols, and ADHD/Control prevalence ratios. Random k-fold cross-validation leaks site identity, producing inflated accuracies that collapse under Leave-One-Institution-Out (LOIO) evaluation.
2. **Head Motion and Demographic Confounding:** Pediatric ADHD cohorts exhibit systematically higher framewise head motion than neurotypical controls (verified in Study 2: Section 5.3 FD exclusion eliminated 14.8% of ADHD vs. 5.0% of controls, two-sided Fisher exact $p = 0.0011$). Models can achieve $\text{AUC} \approx 0.60\text{--}0.65$ purely from head motion, age, and biological sex without extracting any neural connectivity signal.
3. **Raw-MRI Reproducibility & Governance Gaps:** Reproducing legacy C-PAC 0.3.9.1 preprocessing from raw DICOM/NIfTI scans on consumer hardware (`8 GB` RAM) without data leakage, geometric distortion/interpolation blurring, missing-metadata fabrication, or unauthorized PHI/real-scan processing proved impossible using off-the-shelf legacy containers (`NO-GO` in `ADHD200_Official/experiments/raw_pilot_18/pilot_report.md`).

### 1.3 Research Objective
1. **Primary Scientific Question:** Does resting-state CC200 functional connectivity classify ADHD vs. typically developing controls across unseen institutions/scanners cleanly above chance **and** incrementally beyond head motion, age, and biological sex under strict leakage-free protocols?
2. **Primary Engineering Question:** Can a self-contained, memory-bounded ($\le 2.5\text{ GB}$ RAM), scientifically auditable raw rs-fMRI preprocessing and governance pipeline convert BIDS/DICOM scans to Fisher-$z$ CC200 connectomes under strict fail-closed institutional authorization?

### 1.4 Complete Technical & Research Architecture

```text
+-----------------------------------------------------------------------------------+
|                        ADHD-200 PUBLIC CONSORTIUM DATA                            |
|   Study 1: C-PAC freq-filter CC200       Study 2/2b/Hybrid: Athena filtfix CC200 |
|   (200 ROIs -> 19,900 edges, N=153)      (190 populated ROIs -> 17,955 edges)    |
+-----------------------------------+-----------------------------------------------+
                                    |
          +-------------------------+-------------------------+
          v                                                   v
+-------------------------------+               +-----------------------------------+
| STUDY 1 & MODEL BENCHMARK     |               | STUDY 2 -> 2b -> HYBRID           |
| NeuroADHD/ + ModelBenchmark/  |               | scripts/ + docs/{study2,expl}/    |
| - In-fold Impute->Var->Scale  |               | - OSF Pre-reg (grbt2, db7nv, eqcsb)|
|   -> SelectKBest(f_classif)   |               | - Dev LOIO (N=368/404) + Sealed   |
| - Balanced RF (50, depth=3)   |               |   NYU (N=196/216)                 |
| - Peking_2 Holdout (N=20)     |               | - 12+4 Late Fusion (N=564/620)    |
| - 126-Config Nested Candidate |               | - 38-Config Two-Pool Nested LOIO  |
| - Offline TreeExplainer SHAP  |               |   (Q1=32 conn, Q2=6 cov-incl)     |
+---------------+---------------+               +-----------------+-----------------+
                |                                                 |
                +------------------------+------------------------+
                                         v
+-----------------------------------------------------------------------------------+
|                NEUROADHD_MODELDASHBOARD (FastAPI :8000 + React/Vite :5173)        |
| - 9 static visualization tabs (compiled JSONs) + Live Single-Subject Predict tab  |
| - Inference via NeuroADHD/src/inference/predict_subject.py + final_locked.joblib |
+-----------------------------------------------------------------------------------+

+-----------------------------------------------------------------------------------+
| SIBLING REPO: NeuroADHD_RawMRI-PipeLine (../untitled folder, Local Workbench:8765)|
| - ResearchAuthorizationGate (HMAC-SHA256) + AuthorizationEvidenceValidator (14)   |
| - IntakeService (BIDS ZIP / DICOM inspection + gated dcm2niix / PDF OCR separate) |
| - 23-Stage PoC V2 Raw fMRI -> Defacing -> STC -> SDC -> SyN MNI -> CC200 (<=2.5GB)|
| - Strictly Synthetic-Only (real_data_authorized=false; 23/23 items PENDING)       |
+-----------------------------------------------------------------------------------+
```

### 1.5 Intended Final Outcome
- A **reproducible, publication-grade empirical evaluation** settling whether CC200 functional connectivity adds multi-site diagnostic value over motion and demographics across C-PAC and Athena ADHD-200 releases (or rigorously documenting null/inconclusive evidence with power bounds).
- A **leakage-free, frozen ML benchmark and interactive visualization dashboard** for transparent academic inspection.
- An **ethics-ready, fail-closed 23-stage raw-MRI preprocessing pipeline** capable of running an authorized $N=6$ feasibility pilot and C-PAC concordance audit once institutional IEC, DUA, and host defacing/FSL dependencies are satisfied.

---

## 2. Work Completed So Far (Chronological Step-by-Step)

Verified from Git commit logs (`NEUROADHD`: 176 commits; `NeuroADHD_RawMRI-PipeLine`: 161 commits) and timestamped manifests/reports:

1. **2026-09-29 — Official C-PAC Derivative Acquisition & Local Feature Extraction (`NeuroADHD/`):**
   - Downloaded 502 S3 files (`161` `roi_CC200.csv`, `322` motion traces, `19` phenotype tables) from FCP-INDI `pipeline_adhd200-benchmark__freq-filter` after NITRC AAL download blocked on login (`manifest.csv`).
   - Built `extract_cc200_connectivity.py`, `create_cc200_splits.py`, `cc200_ml_preprocessing.py`, generating the 153-subject `19,900`-edge feature matrix (`103` Control / `50` ADHD) and Train (`114`) / Val (`19`, `NeuroIMAGE`) / Test (`20`, `Peking_2`) splits.
2. **2026-10-04 to 2026-10-05 — Study 1 Model Benchmarks, `Peking_2` Locking, SHAP, & Raw Pilot Assessment (`a1c9368`..`c847a76`):**
   - Ran 26 tracked runs under `NeuroADHD_ModelBenchmark/runs/`, including 9 baseline RF evaluations and 1 final locked Balanced RF run (`run_20261004_182318_final_locked`) on `Peking_2` (`60.0%` accuracy, `0.5600` ROC-AUC).
   - Ran offline `shap.TreeExplainer` + `run_atlas_mapping.py` (`run_20261004_184605` / `184658` / `185219`).
   - Built `NeuroADHD_ModelDashboard/` v1 (`a1c9368`).
   - Audited official S3 ADHD-200 (`ADHD200_Official/docs/ADHD200_dataset_audit.md`) and downloaded `18` raw BIDS subjects (`85` files, `1.07 GiB`) across `9` sites (`raw_pilot_18`), returning **NO-GO** because historical C-PAC 0.3.9.1 YAML/environment could not be reproduced and C-PAC 1.8.6 (`modern_pilot`) lacked equivalence proof and exceeded `8 GB` RAM limits.
3. **2026-10-11 to 2026-10-21 — Transfer & Backup Packaging:**
   - Assembled `NeuroADHD_NewPC_Transfer/`, `NeuroADHD_NewPC_Transfer_v2.zip` (`5.03 GB`, Oct 11), and `NeuroADHD_Portable_Backup_FINAL.zip` (`5.10 GB`, Oct 21).
4. **2026-10-21 to 2026-11-17 — `NeuroADHD_RawMRI-PipeLine` Engineering (`8dddb5c`..`1bce052`, `154` commits on `main`):**
   - **Nov 2 (`8dddb5c`..`f0c0933`):** Replaced rejected V1 (`scripts/run_single_scan_poc.py`) with memory-guarded PoC V2 (`19` stages initially, `run_poc_v2.py`), added HMAC-SHA256 authorization gate (`Phase A.6`), security/reproducibility audits (`Phase A.7`), and isolated container inference tests (`Phase A.4`).
   - **Nov 10–15 (`4be77d0`..`24a1555`):** Expanded PoC V2 from `19` to **`23` stages** via Step 4 (`DEC-STC-01` cubic-spline STC + raw-BOLD motion ordering), Step 5 (`DEC-SDC-02` B0 SDC + composed resampling), Step 6 (`DEC-DEF-03` Quickshear defacing + privacy export gate), Step 7–8 (14-criterion governance & `AuthorizationEvidenceValidator`), DICOM-to-BIDS gated intake (`src/intake/service.py`), and Step 9 (`N=6` synthetic pilot rehearsal + local dashboard `:8765`).
   - **Nov 17 (`ce9514e`..`1bce052`):** UI spec refresh in `frontend/index.html` inadvertently removed `#pilot-readiness` warning & inline-broken CSP on `main` (later diagnosed and fixed on branch `fix/dashboard-pilot-warning`).
5. **2026-11-10 to 2026-11-17 — Study 1 Follow-Up Studies, Leakage Fixes & Dashboard Overhaul (`6c38dbf`..`856754c`):**
   - Executed `balancing_study` (10 classifiers × 12 balancers), `followup_study` (confound/site audits on `N=153` and `N=118`, showing site-only in-sample AUC `0.7221` and non-significant `p = 0.0859` on `N=153`), `final_candidate` (126+1 nested LOIO grid on `N=118`, `0.6253` AUC, `p = 0.2685` vs demographics), and `model_comparison` (`ΔAUC = +0.0003, p = 0.4960` over locked RF).
   - Double-gated `Peking_2` test eval (`test_test_set_locking.py`, `281a7fc`), built React/Vite v2.2 UI (`344c2ac`..`856754c`), and moved legacy views to `_legacy/`.
6. **2026-11-17 to 2026-11-18 — Study 2 Preregistered Athena Replication (`29eced6`..`c215114`):**
   - Locked `docs/study2/PREREGISTRATION.md` (`2d7ed3b`), registered twice on OSF (`db7nv` at `14:56 UTC`, `grbt2` at `~14:58 UTC`), downloaded NITRC Release 1600 Athena CC200 archive (`274.4 MB`) + motion CSVs (`athena_verify_acquisition.py`).
   - Discovered missing AFNI `rp_*.1D` traces, invoked pre-registered Branch (b) with NIAK volume-centered transforms (`compute_athena_fd.py`), froze cohorts (`N=368` / `N=404` dev; `N=196` / `N=216` NYU), executed dev LOIO (`study2-dev-results`: `0.5241` primary, Section 8.1 not met) and one-shot sealed NYU (`study2-sealed-results`: `0.5765` CI `[0.4962, 0.6565]`, Inconclusive Zone), and published `STUDY2_REPORT.md` + `study2Data.json`.
7. **2026-11-22 to 2026-11-27 — Study 2b Exploratory Late Fusion (`68df23a`..`119da33`):**
   - Froze 12 connectivity + 4 multi-run late-fusion protocol (`exploratory-frozen` on `393ed6d`), registered OSF `eqcsb`, ran `run_exploratory.py` on `N=564`/`620` (`2h 09m 22s`, `200` perms, `2000` boots), observing `CFG_09` $\Delta\text{AUC} = -0.0024$, $p = 0.9303$ (`"no evidence of incremental connectivity signal in this design"`, tag `exploratory-results`). Added `Study2bExploratorySection.jsx`.
8. **2026-11-28 to 2026-11-30 — Hybrid Two-Pool Protocol & RawMRI UI Security Fix (`7ec4424`..`01a962a`; RawMRI `0af739a`..`43905f0`):**
   - Designed 38-config two-pool nested LOIO Hybrid benchmark (`HYBRID_PLAN.md`: `Q1=32` conn-only, `Q2=6` cov-included, `97.5%` CIs, within-site z-scoring replacing ComBat, 3-part improvement rule, synthetic power/FPR simulations, 10-seed null calibration). Rehearsal completed cleanly; **`hybrid-frozen` tag and `--execute-real` NOT yet run**.
   - Fixed `NeuroADHD_RawMRI` dashboard (`fix/dashboard-pilot-warning`: restored fail-closed warning, moved inline CSS/JS to external files with `0` CSP errors, removed `52.4%`/`47.6%`/`Math.sin` client simulations, verified `524 passed, 7 skipped`, `82%` `src/` coverage).

---

## 3. Dataset and Data Processing

### 3.1 ADHD-200 Dataset Source & Cohort Funnel

#### Study 1 — C-PAC Preprocessed Derivatives (`NeuroADHD/data/adhd200/`)
- **Source:** FCP-INDI S3 (`s3://fcp-indi/data/Projects/ADHD200/Outputs/cpac/raw_outputs/pipeline_adhd200-benchmark__freq-filter/`), bandpass `0.01–0.1 Hz`, GSR OFF (`global0`), nuisance selectors `pc10.linear1.wm0.global0.motion1.quadratic1.gm0.compcor1.csf0`, Craddock CC200 (`200` ROIs).
- **Download & Filtering Counts (`validation_summary.json`, `cc200_extraction_summary.json`, `cc200_split_validation_report.json`):**
  - Official S3 CC200 audit (`ADHD200_Official/reports/cc200_availability_report.md`): `162` unique S3 subjects (`647` ROI objects across 2 C-PAC trees); `1` Peking_3 candidate lacked frequency-filtered `global0`.
  - Locally downloaded & phenotype-matched: **`161` subjects** across 10 site labels (`Peking_1` 38, `KKI` 24, `Pittsburgh` 21, `Peking_2` 20, `NeuroIMAGE` 19, `OHSU` 14, `Peking_3` 11, `Brown` 7, `NYU` 6, `WashU` 1).
  - Diagnostic label exclusion: `7` `Brown` subjects dropped (`DX = pending`) -> **`154` labeled subjects** (`50` ADHD, `104` Control).
  - Constant-ROI exclusion: `1` `WashU` subject dropped (`83` of `200` ROIs had `std == 0.0`, Pearson correlation undefined) -> **`153` usable subjects** (**`103` Control [`67.32%`], `50` ADHD [`32.68%`]**).
  - **Study 1 Fixed Splits (`N=153`):**
    - **Train (`N=114`: 84 Control, 30 ADHD):** `KKI` (24), `NYU` (6), `OHSU` (14, Control-only), `Peking_1` (38), `Peking_3` (11), `Pittsburgh` (21, Control-only).
    - **Validation (`N=19`: 9 Control, 10 ADHD):** `NeuroIMAGE` (19).
    - **Locked Test (`N=20`: 10 Control, 10 ADHD):** `Peking_2` (20; same institution/scanner as Peking_1/3).
  - **Study 1 Exploratory Clean Subset (`N=118`):** Excludes Control-only `OHSU` (`14`) and `Pittsburgh` (`21`) and merges `Peking_1/2/3` (`69`) -> `N=118` (**`68` Control [`57.63%`], `50` ADHD [`42.37%`]** across `Peking` 69, `KKI` 24, `NeuroIMAGE` 19, `NYU` 6).

#### Study 2, Study 2b & Hybrid — Athena Preprocessed Derivatives (`NeuroADHD/data/athena/`)
- **Source:** NITRC Release 1600 (`https://www.nitrc.org/frs/?group_id=383&release_id=1600`), `ADHD200_CC200_TCs_filtfix.tar.gz` (`287,773,725` bytes), `sfnwmrda*_session_1_rest_1_cc200_TCs.1D` (bandpass `0.009–0.08 Hz`, GSR OFF, 200-ROI Craddock atlas).
- **Multi-Class Inclusion (`COHORT_COUNTS_2026-11-18.md`, `STUDY2_REPORT.md`):** Excluded single-class/pending institutions a priori (`WashU` 61 TDC/0 ADHD, `Pittsburgh` 94 TDC/4 ADHD in TSV [0 ADHD in archive], `Brown` 26 pending). Remaining **`620` complete `rest_1` scans** (`340` TDC, `280` ADHD; `126` dev + `6` NYU subjects overlapped Study 1):
  - **Study 2 Dev (`no_exclusion_404`):** **`N=404`** (`242` TDC, `162` ADHD): `KKI` `83` (61/22), `NeuroIMAGE` `48` (23/25), `OHSU` `79` (42/37), `Peking` `194` (116/78).
  - **Study 2 Primary Dev (`primary_368`, Section 5.3 FD exclusion: `mean_fd > 0.50 mm` or `>20%` frames `>0.50 mm`):** **`N=368`** (`230` TDC, `138` ADHD; `36` excluded: `12` [5.0%] TDC vs. `24` [14.8%] ADHD, Fisher exact $p = 0.0011$).
  - **Study 2 Sealed NYU:** `216` complete `rest_1` scans (`98` TDC, `118` ADHD); FD exclusion removes `20` (`7` TDC, `13` ADHD, $p = 0.3568$) -> **`N=196`** (`91` TDC, `105` ADHD) for governing `primary_sealed`.
  - **Study 2b & Hybrid Cohorts:** Combine all 5 sites (`Peking`, `KKI`, `NeuroIMAGE`, `OHSU`, `NYU`): Primary **`N=564`** (`321` TDC / `243` ADHD; majority-class `56.91%`: Peking `189`, KKI `79`, NeuroIMAGE `42`, OHSU `58`, NYU `196`) and Sensitivity **`N=620`** (`340` TDC / `280` ADHD; majority-class `54.84%`). Study 2b also evaluated age/sex/site/FD matched pairs (`207` pairs = `414`; `219` pairs = `438`) and multi-run `rest_1`+`rest_2` subsets (`N=295`, `NYU`+`OHSU`).

### 3.2 CC200 ROI Extraction, Connectivity, Fisher-Z & Feature Generation
- **Study 1 (`NeuroADHD/src/features/extract_cc200_connectivity.py`):**
  - Reads `roi_CC200.csv` (**`200` ROI rows × `T` timepoint columns** with `T` ranging `77..261`; root `README.md:L96` inaccurately states "$T$ rows and 200 columns", whereas code verifies 200 rows and transposes to `(T, 200)`).
  - Computes `(200, 200)` Pearson correlation `np.corrcoef(..., rowvar=False)`, symmetrizes `(C + C.T)/2`, sets diagonal to `1.0`, extracts row-major strict upper triangle (`np.triu_indices(200, k=1)` = **`19,900` edges**), clips to `[-1 + 1e-7, 1 - 1e-7]` (`0` clipped across 153 subjects), applies `np.arctanh` (Fisher-$z$).
- **Study 2 / 2b / Hybrid (`scripts/extract_study2_dev_features.py`):**
  - Athena `templates/ADHD200_parcellate_200.nii.gz` contains **`190` populated ROIs** (`10` cluster IDs have 0 voxels). Valid ROI mask defined exclusively on the 404 dev scans (`0` dropped, min `std = 0.004031`), yielding `190 * 189 / 2 =` **`17,955` Fisher-$z$ edges** (`clip(1e-7)`).
  - Hybrid protocol (`scripts/run_hybrid_exploration.py`, `HYBRID_PLAN.md`) adds `graph_deg` (`190` nodal means), `pca_30` (`30`), `pca_60` (`60`), `tangent_k100` (in-fold Ledoit-Wolf + Fréchet geometric mean tangent projection), `resid_k100` (in-fold OLS on `[mean_fd_mm, max_disp_mm]`), and `site_z_k100`/`site_z_pca30` (transductive label-free within-institution $z$-scoring).

### 3.3 Missing Values, Preprocessing, Feature Selection & Data Leakage Prevention
- **Raw Time-Series Missingness:** `0` missing/non-numeric BOLD cells in Study 1 (`validation_summary.json:35-36`); `0` NYU scans required zero-filling in Study 2 (`STUDY2_REPORT.md:102`).
- **Standard ML Preprocessing (`cc200_ml_preprocessing.py`):** `SimpleImputer(strategy="median", keep_empty_features=True)` -> `VarianceThreshold(threshold=0.0)` -> `StandardScaler()` -> `SelectKBest(f_classif, k=100)`. **No PCA** is used in Study 1, Study 2, or Study 2b (PCA `30`/`60` exists only in the Hybrid pipeline).
- **Leakage Safeguards:**
  - `fit_transform_splits()` accepts only `y_train`, asserts unique disjoint subject IDs across splits, strips non-`ROI_*` columns from `X`.
  - In Study 2 / 2b / Hybrid, every imputer, variance threshold, scaler, OLS residualizer, Fréchet tangent mean, `SelectKBest`, `PCA`, SMOTE/BorderlineSMOTE/ADASYN/RUS resampler (always post-dim-reduction, never on `17,955` raw edges), stacking meta-learner, and decision threshold $\tau^* \in [0.05, 0.95]$ fits **strictly inside training folds**. Verified by `NeuroADHD/tests/test_cc200_preprocessing_leakage.py`, `tests/test_run_exploratory.py`, and `tests/test_run_hybrid_exploration.py` (including row-ID audit & 7 negative-control mutation tests).

---

## 4. Machine Learning Pipeline

### 4.1 Models Implemented & Validation Strategies
- **Implemented Classifiers:**
  - `NeuroADHD_ModelBenchmark` core + experiments: `LogisticRegression` (`L1`, `L2`, `ElasticNet`), calibrated `LinearSVC` / `SVC(linear, probability=True)`, `SVC(rbf, probability=True)`, `RandomForestClassifier`, `ExtraTreesClassifier`, `XGBClassifier`, `GradientBoostingClassifier`, `KNeighborsClassifier`, `LinearDiscriminantAnalysis(lsqr, shrinkage="auto")`, `VotingClassifier` (`soft` & `hard`), and `StackingClassifier`. **Absent:** `LightGBM`, `CatBoost`, `MLP`/neural nets.
  - `Hybrid` (`scripts/run_hybrid_exploration.py`): `l2_lr`, `enet_lr`, `linear_svm` (Platt-calibrated), `rf`, `et`, `hgb` (`HistGradientBoostingClassifier`), plus soft-vote and stacking ensembles (`ENS_01`–`ENS_06`).
- **CV & Resampling:** Study 1 fixed site holdout (`114/19/20`), 5-fold Stratified CV (`opt1`/`opt2`, balancing), 8-repeat 5-fold Stratified CV (`133` dev subjects), 6-fold (`N=153`) & 4-fold (`N=118`) LOIO, nested 3-fold/4-fold inner LOIO (`followup_study`, `final_candidate`, `hybrid`), within-institution label/row permutations (`200`–`1,000`), and `2,000`-resample stratified + cluster bootstraps.
- **Metrics Tracked:** `ROC-AUC`, `PR-AUC`, `Accuracy` (vs. majority-class), `Balanced Accuracy`, `Sensitivity`, `Specificity`, `Precision`, `F1`, `MCC`, `Brier Score`, confusion matrices, and Wilson/bootstrap CIs.

### 4.2 Saved Benchmark, Study 2, and Study 2b Metrics (Exact Verified Values)

| Study / Cohort | Configuration / Baseline | ROC-AUC [95% CI] | Accuracy | Balanced Acc | Perm $p$ / Outcome |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Study 1 C-PAC (`N=153`, LOIO)** | Majority Class (`103/153` Ctrl) | `0.5000` | `67.32%` | `50.00%` | Ref baseline |
| **Study 1 C-PAC (`N=153`)** | Site-Only LogReg (`followup_study` report) | In-sample `0.7221` / 5F `0.6745` / LOIO `0.3326` | `69.28%` / `67.58%` / `67.32%` | — | Proves severe site confounding |
| **Study 1 C-PAC (`N=153`, LOIO)** | Connectivity Only (nested, `followup_study_results.json`) | `0.5342` (`[0.439, 0.633]` siteConfound) | `58.82%` | `51.92%` | $p = 0.0859$ (`1,000` perms on `RF+K100+Age/Sex`: `0.5122`) |
| **Study 1 C-PAC (`N=153`, LOIO)** | Age + Sex Only (`followup_study_results.json`) | `0.4457` `[0.359, 0.547]` | `50.33%` | `39.44%` | — |
| **Study 1 Clean (`N=118`, LOIO)** | Demographics Fixed LogReg (`model_comparison_results.json`) | `0.5857` `[0.489, 0.685]` | `61.02%` | `63.26%` | $p = 0.0498$ (`200` perms) |
| **Study 1 Clean (`N=118`, LOIO)** | Locked Production RF (`SelectKBest k=100`) | `0.6250` `[0.518, 0.726]` | `61.86%` | `60.82%` | $p = 0.0100$; vs Age/Sex $p = 0.2670$ (`Δ=+0.0397`) |
| **Study 1 Clean (`N=118`, LOIO)** | 126+1 Nested `final_candidate` Ensemble | `0.6253` `[0.521, 0.728]` | `58.47%` | `56.03%` | $p = 0.0050$; vs RF $\Delta=+0.0003$ ($p = 0.4960$) |
| **Study 1 Held-Out `Peking_2` (`N=20`)** | 9 Baseline Unweighted RF runs (`100` trees, `d=5`) | `0.6300` (PR-AUC `0.7052`) | `55.00%` (`11/20`) | `55.00%` | `TP=3, TN=8, FP=2, FN=7` |
| **Study 1 Held-Out `Peking_2` (`N=20`)** | **Final Locked Balanced RF** (`50` trees, `d=3`) | **`0.5600`** `[0.290, 0.830]` (PR `0.6341`) | **`60.00%`** (`12/20`) | **`60.00%`** | `TP=6, TN=6, FP=4, FN=4`; 2-sided binom $p \approx 0.5034$ |
| **Study 2 Athena Dev (`primary_368`)** | Locked fMRI RF vs Motion (`0.6038`) / Age+Sex (`0.6163`) | **`0.5241`** `[0.4691, 0.5797]` | — | — | $p = 0.2298$; $\Delta_{\text{motion}} = -0.0797$ (**Sec 8.1 NOT MET**) |
| **Study 2 Athena Dev (`no_excl_404`)** | Locked fMRI RF vs Motion (`0.6158`) / Age+Sex (`0.5857`) | **`0.5740`** `[0.5243, 0.6243]` | — | — | $p = 0.0050$; $\Delta_{\text{motion}} = -0.0418$ (**Sec 8.1 NOT MET**) |
| **Study 2 Sealed NYU (`primary_196`)** | Locked fMRI RF vs Motion (`0.6069`) / Age+Sex (`0.5806`) | **`0.5765`** `[0.4962, 0.6565]` | — | — | **Inconclusive Zone** (CI lower $\le 0.50$) |
| **Study 2 Sealed NYU (`sens_216`)** | Locked fMRI RF vs Motion (`0.6076`) / Age+Sex (`0.6150`) | **`0.5770`** `[0.499996, 0.6528]` | — | — | **Inconclusive Zone** |
| **Study 2b Exploratory (`N=564`, 5-site)** | Motion (`0.6110`) / Age+Sex (`0.5697`) / **Motion+Age+Sex (`0.6487`)** | Max conn (`CFG_01`): `0.5511`; Best $\Delta$ (`CFG_09` fused): `0.6463` | — | — | $\Delta_{\text{cov}} = -0.0024$ (`[-0.0144, +0.0096]`), $p_{\text{Test2}} = 0.9303$; **"no evidence..."** |
| **Hybrid Two-Pool (`N=564/620`, `38` cfg)** | Pre-registered `Q1 (32)` / `Q2 (6)` vs `motion_age_sex` | **NOT EXECUTED ON REAL LABELS** | — | — | Synthetic rehearsal only (`710.5s`, `1804.8 MB`); Q2 power $48\%$ at conn AUC `0.649` |

### 4.3 Locked Production Model & SHAP Status
- **Locked Artifact:** `NeuroADHD_ModelBenchmark/results/final_locked/final_model.joblib` (`74,409` bytes) + `final_preprocessing_pipeline.joblib` (`1,115,825` bytes), verified identical (SHA-256 `d8eb23eb...`) to `runs/run_20261004_182318_final_locked/`. Parameters: `RandomForestClassifier(n_estimators=50, max_depth=3, max_features='sqrt', class_weight='balanced', random_state=42)`.
- **SHAP Explainability Status:** **Offline precomputed only; NOT live at runtime.**
  - `NeuroADHD_ModelBenchmark/scripts/run_explainability.py` ran `shap.TreeExplainer` + `permutation_importance` offline on the `133` Train+Val subjects (in-sample relative to `SelectKBest`+`RF` fit) and `20` `Peking_2` subjects (`run_20261004_184605` / `184658`), mapped to anatomical ROIs (`run_20261004_185219_atlas_mapping`).
  - Neither `NeuroADHD/src/inference/predict_subject.py` nor `NeuroADHD_ModelDashboard/backend/server.py` imports `shap`. Live inference returns only probabilities; dashboard SHAP views (`ExplainabilityView`, `IndividualSubjectView`, `NetworkGraphView`) read compiled static `benchmarkData.{js,json}` (with `Case A`–`Case H` anonymized IDs).

---

## 5. Research Methodology and Reproducibility

- **Protocol & Design Evolution:** Moved from post-hoc exploratory benchmarking (Study 1 `N=153 -> N=118` + `Peking_2` holdout) to strict OSF-preregistered out-of-site replication (Study 2 Athena), frozen exploratory confounding/late-fusion test (Study 2b `12+4`), and a two-pool nested LOIO design (Hybrid `32+6`, Bonferroni `97.5%` CIs, co-primary unweighted mean per-site AUC + $\ge 4/5$ site consistency rule).
- **Double-Gating & Sealed Holdouts:**
  - Study 1 `Peking_2` requires `--evaluate-test --confirm-test-eval` (`test_test_set_locking.py`, `5` tests passing); however, historically it was scored `10` times (`9` baseline runs + `1` final) and belongs to the same institution (`Peking`) as training `Peking_1/3`.
  - Study 2 **sealed NYU (`N=196/216`)** was scored once and is **permanently spent/unsealed**. Study 2b and Hybrid explicitly warn that any positive finding is exploratory hypothesis generation for a new external cohort.
- **Reproducibility & Governance Measures:**
  - Deterministic seeding (`random_state=42`), exact version pinning (`requirements.txt`, `requirements-lock.txt`), write-once result files + null-only checkpoints, runtime Git tag ancestry + SHA-256 self-verification (`enforce_exploratory_guards`, `enforce_hybrid_guards`).
  - **Audit Caveats Discovered:** (1) Study 2 git tags (`study2-*`) were pushed to `origin` *after* the sealed NYU run, so only OSF timestamps (`db7nv`, `grbt2`) externally pre-date data inspection; (2) Study 2 OSF foreknowledge option understated the `126` dev + `6` NYU overlap with Study 1 (disclosed in `docs/study2/OSF_RECORD.md`); (3) Study 2b `docs/exploratory/OSF_RECORD.md` omits the `IST` timezone label on `10:26:42 AM` (equals `04:56:42Z`, 12 min before `05:08:46Z` run start).

---

## 6. Raw MRI Pipeline (`NeuroADHD_RawMRI-PipeLine`)

Inspected directly in sibling directory `../untitled folder` (remote: `https://github.com/Priyanshu-Jangra-0007/NeuroADHD_RawMRI-PipeLine.git`).

### 6.1 Repository Architecture & Processing Stages
- **`src/` Packages:**
  - `preprocessing/`: `motion.py`, `slice_timing.py`, `susceptibility_distortion.py`, `defacing.py`, `segmentation.py`, `registration.py`, `nuisance.py`, `qc.py`.
  - `parcellation/`: `extractor.py` (`roi_CC200.csv`, 200 parcels).
  - `features/`: `connectivity.py` (`19,900` Fisher-$z$ vector).
  - `intake/`: `service.py` (`2,000+` lines, path-contained upload, ZIP/bomb checks, DICOM inspection, authorization-gated `dcm2niix` conversion, separate OCR report pipeline).
  - `validation/`: `bids_validator.py`, `memory_guard.py` (`<= 2.5 GB`), `authorization_gate.py` (HMAC-SHA256), `authorization_evidence.py` (14 documentary criteria).
  - `integration/`: `model_verifier.py` (frozen SHA-256 verification + zero-refit RF wrapper).
  - `dashboard/`: `service.py` + `scripts/serve_dashboard.py` (`:8765`, stdlib HTTP server, strict `style-src 'self'; script-src 'self'` CSP).
- **The 23 Implemented Pipeline Stages (`scripts/run_poc_v2.py:L987-1612`):**
  1. BIDS Input Validation (`t_vol >= 50`, `0.5 <= TR <= 5.0 s`)
  2. 3D Rigid Motion Estimation on raw uncorrected BOLD (6-DOF + Power FD)
  3. Metadata-Driven Slice-Timing Correction (`DEC-STC-01`: SciPy C2 spline to `TR/2`, 4-TR odd reflection; `SKIPPED_MISSING_METADATA` if missing)
  4. B0 Susceptibility Distortion Correction (`DEC-SDC-02`: B0FieldIdentifier/IntendedFor, direct Hz unwarping, Jacobian `J > 0`; `SKIPPED_TOOL_UNAVAILABLE` if FSL `topup`/`prelude`/`fugue` absent)
  5. Motion Transform (+ optional SDC) Application to Native Reference
  6. 3D Functional Reference Generation
  7. Anatomical MRI Defacing & De-Identification (`DEC-DEF-03`: pure-Python Quickshear face mask / `pydeface` probe, BIDS denylist purge, `SKIPPED_TOOL_UNAVAILABLE` if `pydeface` absent)
  8. Anatomical Brain Extraction (Otsu skull stripping)
  9. 3D Legendre Log-Polynomial Bias-Field Correction
  10. 3-Class GMM Tissue Segmentation (CSF/GM/WM)
  11. Tissue Mask 1-Voxel 3D Erosion
  12. EPI-to-T1w 6-DOF Rigid Coregistration (Mutual Information)
  13. T1w-to-MNI152 SyN Nonlinear Normalization (DIPY SyN + CCMetric)
  14. Single-Step Composed Pullback Resampling (4D: Motion + SDC + Coreg + SyN)
  15. Tissue Mask Standard Grid Resampling
  16. 5 aCompCor Physiological Noise Components (eroded WM/CSF)
  17. Friston-24 Motion Regressor Expansion
  18. Confound Matrix Assembly (`31` columns) & SVD Collinearity Check
  19. Simultaneous OLS Nuisance Regression (GSR OFF) + Bandpass Filtering (`0.01–0.10 Hz`)
  20. CC200 Atlas Parcellation (`roi_CC200.csv`, `200 × (T+1)` including `"node/volume"`)
  21. `19,900` Fisher-$z$ Pairwise Connectivity Extraction
  22. 4 Multi-Planar Orthogonal QC PNG Overlays
  23. Schema-Validated `provenance.json` (`configs/provenance_schema.json`) & SHA-256 `output_manifest.json`

### 6.2 Authorization, Governance & Synthetic-Only Restrictions
- **Cryptographic Gate (`configs/research_authorization_register.json`):** `overall_authorization_state = "NOT_AUTHORIZED"`, `execution_policy = "STRICTLY_SYNTHETIC_ONLY"`, `real_data_authorized = false`. **All `23/23` items (`12` supervisor decisions, `5` institutional/legal, `6` operational safeguards) are `PENDING`.**
- **Governance Dossier (`docs/governance/`):** `14` documentary files + `APPROVAL_TRACKER.csv` (**`12/12` `GOV-APP-*` approvals `PENDING`**) checked by `AuthorizationEvidenceValidator` across `14` criteria (`DRAFT_INCOMPLETE`/`REQUEST_EMAIL`/`SELF_GENERATED_PDF` blocked; `READY_FOR_AUTHORIZATION_REVIEW` never unlocks execution without valid `NEUROADHD_HMAC_KEY` signature).
- **Host Tooling Reality Checked on Host:** Only `/opt/homebrew/bin/dcm2niix` (`1/7`) is installed; `pydeface`, `flirt`, `topup`, `prelude`, `fugue`, and `3dTshift` are all missing -> defacing & PEPOLAR SDC emit `SKIPPED_TOOL_UNAVAILABLE`.

### 6.3 Test Coverage, Current Branches & Commits, Implementation Status
- **Git State:** `25` local branches, `0` tags.
  - **`main` (at `1bce052`, 2026-11-17):** Broken UI regression (`ce9514e` / `1bce052` dropped `#pilot-readiness` warning & put CSS/JS inline against `'self'` CSP). `test_13_dashboard_pilot_readiness_endpoint_and_ui_warnings` **fails** (`515 passed, 1 failed, 7 skipped`, `82%` `src/` coverage). `README.md` on `main` inaccurately claims `516 passed, 0 failed, 83% coverage`.
  - **`fix/dashboard-pilot-warning` (HEAD `43905f0`, 2026-11-30, active local branch, 7 commits ahead of `main`, unpushed):** Restores endpoint-driven fail-closed warning, extracts CSS/JS into `workbench.css`/`workbench.js`/`pilot-readiness.js` (`0` CSP errors in headless Chrome), strips `52.4%`/`47.6%`/`Math.sin` client simulations, aligns API tab, and updates `README.md` to measured **`531` collected: `524 passed, 7 skipped` (5 Docker + 2 `NEUROADHD_MODEL_DIR` unset), `0 failed`, `82%` `src/` coverage (`5851` stmts, `1039` missed)**.
- **Implementation Breakdown:**
  - **Implemented & Tested (Synthetic Only):** 23-stage PoC V2 pipeline (`0.29 GB` phantom / `0.50 GB` canonical peak RSS), `N=6` synthetic dry-run cohort runner (`6/6 OK`, `max 0.2774 GB`, `77.01s`), DICOM staging & inspection, HMAC/evidence gates, CI workflow (`.github/workflows/ci.yml`), hardened `:8765` workbench (on `fix/dashboard-pilot-warning`).
  - **Partially Implemented / Blocked:** Real DICOM-to-BIDS conversion & real MRI processing (implemented behind gate, blocked on missing IEC/DUA/HMAC approvals); TOPUP/pydeface/3dTshift execution paths (implemented, untested on real binaries because missing on host).
  - **Pending / Not Started:** Merging `fix/dashboard-pilot-warning` to `main`; installing FSL + `pydeface` + `3dTshift`; real IEC/DUA approvals; executing $N=6$ feasibility pilot; **C-PAC concordance validation (`historical_concordance_status: NOT_ASSESSED` on real scans)**.

---

## 7. Study 2 – Athena

- **OSF Preregistration:**
  - Primary Plan: `https://osf.io/grbt2` (DOI `10.17605/OSF.IO/GRBT2`, `2026-11-17 ~14:58 UTC`, CC0 1.0).
  - Open-Ended Metadata/Hashes: `https://osf.io/db7nv` (DOI `10.17605/OSF.IO/DB7NV`, `2026-11-17 14:56 UTC`).
  - Protocol SHA-256 (`docs/study2/PREREGISTRATION.md`, commit `2d7ed3b`): `e227005c1386dddef3d8b265579f293483769c249cccf31d1cf7f8ec8e09e7ec`.
- **Athena Acquisition & Target Configuration:**
  - **Acquired (`COMPLETED`):** `ADHD200_CC200_TCs_filtfix.tar.gz` (`274.4 MB`, NITRC Release 1600), 7 `*_motion.csv` files, 6 dev `*_preproc_xfms.tar`, 5 `intermediate_*.tar`, `adhd200_preprocessed_phenotypics.tsv` (`1.3 GB` total in `NeuroADHD/data/athena/`).
  - **Target Config:** `rest_1` only, `0.009–0.08 Hz` bandpass, GSR OFF, **`190` populated CC200 ROIs** (`17,955` Fisher-$z$ edges), locked Study 1 RF (`50` trees, `max_depth=3`, `k=100`).
- **Execution & Blockers:**
  - Study 2 completed both Dev (`N=368`/`404`) and one-shot Sealed NYU (`N=196`/`216`) runs -> **Section 8.1 criteria NOT MET; Sealed NYU Inconclusive Zone (`0.5765`, CI lower `0.4962 <= 0.50`)**.
  - Study 2b follow-up (`N=564`/`620`) completed -> **negative** (`ΔAUC = -0.0024, p = 0.9303`).
  - **Blockers & Next Steps:** (1) NYU is spent/unsealed, preventing confirmatory claims within ADHD-200; (2) Hybrid 38-config protocol (`HYBRID_PLAN.md`) is engineered, power-estimated, and rehearsal-tested, awaiting explicit freeze (`hybrid-frozen`) and `--execute-real`; (3) Q1 is already expected to report no improvement because `motion_age_sex` reaches `0.6487` vs. best connectivity AUC `0.5511` (`HYBRID_PLAN.md:L177`), and Q2 power is only `10%` at connectivity AUC `~0.585` (`48%` at `~0.649`), requiring external cohorts (e.g., ABCD / Healthy Brain Network) for confirmatory validation.

---

## 8. Dashboard and Frontend

Two separate dashboard applications exist in the workspace:

### 8.1 ML Benchmark Dashboard (`NeuroADHD_ModelDashboard/`)
- **Architecture & Tech Stack:**
  - **Backend (`backend/server.py`, `268` lines):** FastAPI `v2.0.0`, serves REST `/api/*` via `uvicorn` on `:8000`, wraps `BenchmarkService` + `NeuroADHD/src/inference/predict_subject.py`.
  - **Frontend (`frontend/`):** React `19.2.8` + Vite `8.3.0` (`:5173`, proxies `/api` -> `127.0.0.1:8000`), `lucide-react` icons, custom CSS tokens (`dark`/`light`), zero third-party charting libraries (visuals use custom HTML/CSS cards, gauges, and inline 520×420 `<svg>`). Lint via `oxlint`. Prebuilt bundle exists in `frontend/dist/`.
- **Available Views (`10` active tabs + `11` archived `_legacy/` files):**
  1. `OverviewView` (Study 2 + `<Study2bExploratorySection />` + Study 1 site-confound/LOIO/126-config/holdout summaries)
  2. `ModelView` (8-step pipeline + hyperparams)
  3. `SingleSubjectPredictView` (**ONLY live-API-wired tab**: `GET /api/predict/sample`, `POST /api/predict/subject` 10 MB CSV limit)
  4. `PerformanceView` (8-seed CV + `Peking_2` confusion matrix)
  5. `HybridComparisonView` (Soft/Hard voting, Stacking on `N=133`)
  6. `ExplainabilityView` (precomputed global SHAP + permutation importance tables)
  7. `NetworkGraphView` (static 520×420 SVG connectome of top 15 SHAP edges)
  8. `IndividualSubjectView` (`Case A`–`Case H` precomputed SHAP breakdowns)
  9. `MethodologyView` (`114/19/20` splits + leakage rules)
  10. `LimitationsView` (8 scientific/governance limitation cards)
- **Integration Status & Bugs Found:**
  - **`OverviewView.jsx` `models[2]` lookup:** Currently happens to align at runtime because `modelComparisonData.json` puts `demographics_candidate` at index `2`, **but `OverviewView.jsx:L519–621` still relies on brittle positional `models[0..4]` indexing** without `.id` lookup or uniform null-guarding.
  - **Static vs Live Disconnect:** `9/10` tabs import static JSONs (`benchmarkData.{js,json}`, `siteConfoundData.json`, `finalCandidateData.json`, `modelComparisonData.json`, `study2Data.json`, `study2bData.json`). Endpoints `/api/run-all`, `/api/models/{model_name}/run`, `/api/runs`, `/api/results` are **unused by the active React UI** (`run_single_model_async` also writes `metrics/{model}.json` without `run_report.json`/`index.json`).
  - **Backend Security/State Issues:** `allow_origins=["*"]` with `allow_credentials=True` (`server.py:L50-56`); no auth/rate limiting on `POST /api/run-all`; global `CURRENT_JOB` lacks `threading.Lock`; `StaticFiles` imported but unused; `frontend/index.html` still titled `<title>frontend</title>`.

### 8.2 Raw MRI Research Workbench (`NeuroADHD_RawMRI-PipeLine/frontend/` & `scripts/serve_dashboard.py :8765`)
- Stdlib HTTP server serving `/`, `/workbench.css`, `/workbench.js`, `/pilot-readiness.js`, `/api/health`, `/api/authorization`, `/api/authorization/readiness`, `/api/pilot/readiness`, `/api/pipeline/verification`, `/api/runs`, `/api/intake/sessions*`.
- Hardened on branch `fix/dashboard-pilot-warning` (`43905f0`, unmerged to `main`); `frontend/website_design.html` and `project_documentation/website_design.html` carry `"static design prototype - not functional"` banners.

---

## 9. GitHub and Project Management

| Aspect | Repository 1: `NEUROADHD` (`down/`) | Repository 2: `NeuroADHD_RawMRI-PipeLine` (`../untitled folder`) |
| :--- | :--- | :--- |
| **GitHub URL** | `https://github.com/Priyanshu-Jangra-0007/NEUROADHD.git` | `https://github.com/Priyanshu-Jangra-0007/NeuroADHD_RawMRI-PipeLine.git` |
| **Current Branch** | `exploratory/hybrid-models` (`01a962a`, 176 commits) | `fix/dashboard-pilot-warning` (`43905f0`, 161 commits; `main` at `1bce052`) |
| **Branches Count** | `8` local (`5` on `origin`) | `25` local (`28` remote refs on `origin`) |
| **Annotated / Other Tags** | **6** (`study2-dev-analysis-frozen`, `study2-dev-results`, `study2-sealed-frozen`, `study2-sealed-results`, `exploratory-frozen`, `exploratory-results`); `hybrid-frozen` not yet created | **0** |
| **Latest Commits** | `01a962a` Hybrid freeze 4-file SHA-256; `86f671a` pre-declared Q1/Q2 sentences; `022c5b9` Q2 power table; `dab6c85` slow rehearsal script | `43905f0` UI hardening tests + README metrics; `aff6f1a` API tab + prototype banners; `bb0cc40` auth pill/KPI; `88f0933` live verif/defacing; `c74710e` simulation removal; `008d2d9` external CSP CSS/JS; `0af739a` pilot warning |
| **Uncommitted / Untracked** | **4 untracked files:** `docs/PR_DESCRIPTION.md`, `docs/exploratory/EXPLORATORY_WORK_SUMMARY.pdf`, `docs/exploratory/FULL_PROJECT_REPORT_0_TO_NOW.pdf`, `docs/study2/INDEX.md`; `0` modified tracked files | Working tree clean on `fix/dashboard-pilot-warning` (gitignored `outputs/` contains verification PNGs & validation JSONs) |
| **`LICENSE` File** | **None** | **None** |
| **Relationship** | ML research, Study 1/2/2b/Hybrid evaluations & benchmark dashboard (`final_locked.joblib`) | Upstream raw BIDS/DICOM -> CC200 preprocessing & safety/IEC gate (consumes `final_locked` read-only via `NEUROADHD_MODEL_DIR`) |

### Documentation & Implementation Discrepancies Summary
1. **`NeuroADHD/README.md`** says *"No ADHD-200 data was downloaded"* and excludes data from Git, yet `502` files were downloaded and `interim/` (`10` files) + `manifest.csv` are tracked.
2. **Root `README.md:L96`** describes `roi_CC200.csv` as `$T$ rows x 200 cols`; actual C-PAC files are `200 rows x T cols`.
3. **Root `README.md:L164,L185,L210`** attributes `0.6221` to Balanced RF (actually nested selector picking `L2-LogReg-K100` 3/4 folds), calls bootstrap paired `p`-values "paired permutation", and lists `k in {50,100,200,300}` (code tested `{50,100,200}`).
4. **`NeuroADHD_ModelBenchmark/reports/final_locked_test_report.md`** & **`runs/.../run_report.md`** still call `Peking_2` `0.5600` AUC "solid" / evaluated "ONCE", contradicting `run_final_test_evaluation.py` (`10` times, indistinguishable from chance).
5. **Split Count Bugs:** `run_tracker.py` fallback, `generate_report.py`, and `complete_experiment_history.html` misstate `Peking_2` as `6 ADHD / 14 Ctrl` or `NeuroIMAGE` as `10 Ctrl / 9 ADHD` (actual: `10/10` and `9 Ctrl / 10 ADHD`).
6. **`NeuroADHD_RawMRI` `main` (`1bce052`)** is broken (`test_13` fails) and `README.md` claims `516 passed / 83%` (actual on `main`: `515 passed, 1 failed, 7 skipped / 82%`; fixed on unmerged `fix/dashboard-pilot-warning` at `524 passed, 7 skipped, 0 failed / 82%`). `docs/PHASE_A_9_SYNTHETIC_END_TO_END_REPORT.md` says "19-stage" and `docs/STEP6_DEFACING_DESIGN.md` says "Stage 8 `DEC-DEF-01`", whereas code runs 23 stages with defacing at Stage 7 `DEC-DEF-03`.
7. **`NeuroADHD_ModelDashboard`** active UI has `9/10` static tabs disconnected from `/api/run-all`/`/api/runs`, `OverviewView.jsx` uses brittle `models[0..4]` indexing, and `predict_subject.py` passes an `ndarray` to a pipeline expecting numeric arrays (different contract from `cc200_ml_preprocessing.py`'s `DataFrame` API).

---

## 10. Current Project Status

| Component | Status | Evidence | Remaining Work |
| :--- | :--- | :--- | :--- |
| **Dataset** | **COMPLETED** | Study 1 (`153` C-PAC), Study 2 (`368`/`404` Athena dev + `196`/`216` NYU), Study 2b (`564`/`620`) downloaded, audited, SHA-256 verified | None for ADHD-200; external independent dataset (e.g., ABCD/HBN) needed for future confirmation |
| **Preprocessing** | **COMPLETED** | `cc200_ml_preprocessing.py`, Study 2 NIAK FD + 190-ROI extractor, Hybrid z-score/tangent/PCA/residualization in-fold pipelines + leakage tests | Complete C-PAC concordance audit on real scans once RawMRI gate unlocked |
| **Feature extraction** | **COMPLETED** | `19,900` Study 1 edges (`0` clipped) & `17,955` Study 2/2b edges generated & verified in `.npz`/`.csv` | Live real-MRI CC200 extraction waiting on RawMRI authorization |
| **ML models** | **IN PROGRESS** | Study 1 (`126+1` grid, balancing, `RF` locked), Study 2 (locked eval), Study 2b (`12+4` late fusion) complete; Hybrid (`38` cfg `Q1/Q2`) implemented & rehearsal-tested (`710.5s`) | Freeze (`hybrid-frozen`) and run `run_hybrid_exploration.py --execute-real` + compile results |
| **Optimization** | **COMPLETED** | Exhaustive inner-CV grids (`train_model.py`, `opt1`/`opt2`, `final_candidate` 126-cfg, Hybrid 38-cfg nested LOIO + threshold selection) | Optional execution of already-built Hybrid nested LOIO optimization |
| **Model evaluation** | **IN PROGRESS** | Study 1 (`Peking_2` `0.5600`, LOIO `0.5342`/`0.6250`), Study 2 (`0.5241` dev / `0.5765` NYU), Study 2b (`-0.0024, p=0.9303`) scored & documented | Run Hybrid final real-label evaluation (`n_boot=2000`), fix stale `ModelBenchmark/reports/` |
| **SHAP explainability** | **COMPLETED** *(offline)* / **NOT STARTED** *(live)* | Offline `shap.TreeExplainer` + ROI mapping completed (`run_20261004_184658` / `185219`); runtime live inference lacks SHAP | Decide if runtime SHAP is needed for single-subject inference; fix in-sample bias note if published |
| **Dashboard** | **IN PROGRESS** | `ModelDashboard` (`:8000`/`:5173`, live `/api/predict/subject` + 9 static tabs) & `RawMRI` workbench (`:8765`, hardened on `fix/dashboard-pilot-warning`) functional | Merge `fix/dashboard-pilot-warning` -> `main`; replace `models[2]` positional lookup in `OverviewView.jsx`; secure CORS/locks in `server.py`; integrate Hybrid tab |
| **Raw MRI pipeline** | **BLOCKED** *(real MRI)* / **COMPLETED** *(synthetic 23-stage)* | 23-stage PoC V2 (`0.29–0.50 GB` RSS), DICOM intake, CI, & `524/524` active tests (`7` skipped) verified on `fix/dashboard-pilot-warning` (`82%` cov) | Merge UI branch; install FSL (`flirt`/`topup`/`prelude`/`fugue`), `pydeface`, `3dTshift`; obtain IEC/DUA approvals + HMAC signoff; run `N=6` pilot & C-PAC concordance |
| **Study 2 / Athena** | **COMPLETED** | OSF `db7nv`/`grbt2`, `N=368`/`404` dev + `N=196`/`216` NYU (`0.5765` Inconclusive Zone), `STUDY2_REPORT.md` & `study2Data.json` finalized | Sealed NYU is permanently spent; write up Study 2 + 2b + Hybrid null synthesis |
| **Governance** | **BLOCKED** | `23/23` register items & `12/12` `GOV-APP-*` tracker items `PENDING`; `14` documentary drafts in `docs/governance/`; zero `LICENSE` files | Supervisor, IEC (DHR NECRBHR), ADHD-200 DUA, InfoSec/DPO signoffs, offline `NEUROADHD_HMAC_KEY` signing; add repo `LICENSE` |
| **Research publication** | **NOT STARTED** | Comprehensive internal reports (`STUDY2_REPORT.md`, `RESULTS_SUMMARY.md`, `HYBRID_PLAN.md`), presentation & AI Expo PDFs exist | Execute Hybrid final run, reconcile stale Study 1 reports, draft manuscript with null/power-bound framing & independent external cohort plan |

---

## 11. Pending Work (Priority Order)

1. **Priority 1 — Reconcile Branch State & Execute Pre-Registered Hybrid Run (`NEUROADHD` `exploratory/hybrid-models`):**
   - *Task:* Run 10-seed null calibration on the two-pool `Q1/Q2` design (per `HYBRID_PLAN.md:L189`), run all verification test suites (`tests/`, `NeuroADHD/tests/`, `test_test_set_locking.py`, `backend/tests/`, experiment leakage tests) + `npm run build`, tag `hybrid-frozen` (only upon approval), run `scripts/run_hybrid_exploration.py --execute-real --n-boot 2000 --n-workers 1`, record `HYBRID_RESULTS.md`, tag `hybrid-results`, and add a Hybrid view to `NeuroADHD_ModelDashboard`.
   - *Why:* Tests the final missing ML hypothesis (within-institution $z$-scoring, nodal degree, PCA, SMOTE/RUS, gradient boosting, stacking with covariates under strict nested LOIO).
   - *Dependencies:* Explicit signoff to tag `hybrid-frozen` and unblind labels (`~16.4 min` estimated runtime).
   - *Verification:* All suites green, `hybrid_results.json` written once, Q1 & Q2 outcome sentences reported alongside the Section 5 power table.

2. **Priority 2 — Merge `fix/dashboard-pilot-warning` into `main` (`NeuroADHD_RawMRI-PipeLine`):**
   - *Task:* Merge `43905f0` into `main` so `main` passes `test_13`, has zero CSP violations on `:8765`, removes client simulations, and reflects accurate `524 passed, 7 skipped / 82%` docs.
   - *Why:* `main` (`1bce052`) currently has a broken test (`test_13`), `45` CSP console errors in Chrome, and inaccurate README metrics.
   - *Verification:* Full `pytest --cov=src` passes (`0` failed) on `main`, and headless Chrome reports `0` CSP errors.

3. **Priority 3 — Fix Repository Hygiene, Licensing & Dashboard Code Fragilities (`NEUROADHD`):**
   - *Task:* Triage the 4 untracked files (`docs/PR_DESCRIPTION.md`, `docs/study2/INDEX.md`, `docs/exploratory/*.pdf`); add `LICENSE` file(s) clarifying code license vs. ADHD-200 NITRC CC-BY-NC data restrictions; refactor `OverviewView.jsx` (`models[2]` -> `.find(m => m.id === ...)` with uniform optional chaining); fix `server.py` CORS (`allow_origins` loopback list instead of `*` + `allow_credentials=True`), add `threading.Lock` on `CURRENT_JOB`, and reconcile stale Study 1 reports (`final_locked_test_report.md`, `run_tracker.py` fallback, root `README.md` discrepancies).
   - *Why:* Prevents silent frontend regressions, closes security/race bugs, and eliminates contradictory documentation prior to external review/publication.
   - *Verification:* `npm run build`, `oxlint`, `backend/tests/`, and markdown cross-check script pass cleanly.

4. **Priority 4 — Provision Missing External Neuroimaging Binaries (`NeuroADHD_RawMRI-PipeLine` Host/Docker):**
   - *Task:* Install/containerize `pydeface`, FSL (`flirt`, `topup`, `prelude`, `fugue`), and AFNI `3dTshift` (currently `6/7` clinical binaries missing on host; only `dcm2niix` present).
   - *Why:* Strict real-data mode (`--strict-defacing --require-export-ready --strict-sdc`) fails closed without `pydeface` and `topup`.
   - *Verification:* `GET /api/pilot/readiness` reports `7/7` host/container tools present and integration tests execute real defacing/TOPUP paths.

5. **Priority 5 — Complete Institutional Governance & Cryptographic Authorization (`docs/governance/` + `configs/research_authorization_register.json`):**
   - *Task:* Obtain Academic Supervisor signoff (`GOV-APP-001`), verify DHR NECRBHR IEC registration (`GOV-APP-002`), obtain formal IEC review/consent waiver (`GOV-APP-003`), archive signed ADHD-200 DUA (`GOV-APP-005`), complete DPO DPDP Act 2023 / Rules 2025 compliance memo (`GOV-APP-006`) & IT AES-256 audit (`GOV-APP-009`), and externally sign `configs/research_authorization_register.json` using offline `NEUROADHD_HMAC_KEY` (`23/23` items).
   - *Why:* Legal, ethical, and technical hard prerequisite to unlock any real MRI scan or $N=6$ pilot slot.
   - *Verification:* `AuthorizationEvidenceValidator` returns `READY_FOR_AUTHORIZATION_REVIEW` -> `APPROVED_SCOPED`; `ResearchAuthorizationGate.evaluate_register()` returns `real_data_authorized = True`.

6. **Priority 6 — Execute Authorized $N=6$ Feasibility Pilot & Historical C-PAC Concordance Audit:**
   - *Task:* Run the 23-stage PoC V2 pipeline on `6` authorized BIDS sessions (`--strict-slice-timing --strict-defacing --require-export-ready`), complete mandatory manual orthoslice QC visual review, and run `docs/pilot/CPAC_CONCORDANCE_PLAN.md` comparing `PoC V2` Fisher-$z$ vectors against archival C-PAC `roi_CC200.csv`.
   - *Why:* Proves real-scan stability (`<= 2.5 GB` RSS) and answers the known scientific limitation (`historical_concordance_status: NOT_ASSESSED`).
   - *Verification:* `6/6` pilot manifest `SUCCESS`, signed orthoslice QC log, and concordance correlation report archived.

7. **Priority 7 — Paper Writing & Independent External Validation Strategy:**
   - *Task:* Synthesize Study 1 (C-PAC), Study 2 (Athena preregistered null/inconclusive), Study 2b (late-fusion null), Hybrid (two-pool nested LOIO), and RawMRI engineering into a transparent methods/null-benchmark manuscript; identify an independent untouched pediatric cohort (e.g., ABCD / HBN) if any Hybrid exploratory signal exceeds covariates.
   - *Verification:* Complete manuscript draft with OSF DOIs (`grbt2`, `db7nv`, `eqcsb`), power/MDE disclosures, and artifact archive.

---

## 12. Final Assessment

### 1. What percentage of the overall project is completed?
- **Reasoned Estimate: ~78% overall completion** (weighted across engineering, empirical ML evaluation, governance readiness, and publication):
  - **ML Benchmarks & Empirical Studies (`85%` complete):** Study 1 (`N=153` + `N=118` + `Peking_2`), Study 2 (`N=368`/`404` + sealed NYU `196`/`216`), and Study 2b (`N=564`/`620`) are `100%` complete; only the Hybrid real-label execution (`~16 min` runtime after freeze) remains (`HYBRID_PLAN.md` + rehearsal already done).
  - **Dashboards (`82%` complete):** `ModelDashboard` works cleanly for static exploration + single-subject inference, and `RawMRI` workbench is fixed on branch `fix/dashboard-pilot-warning`, needing branch merge, `models[2]` hardening, CORS cleanup, and Hybrid UI integration.
  - **Raw MRI Pipeline (`85%` synthetic software / `10%` real-MRI operational):** All `23` stages, DICOM intake, security gates, and `524` tests are complete in Python on synthetic phantoms, but external clinical binaries (`pydeface`/FSL/AFNI) and C-PAC concordance on real scans remain unexecuted.
  - **Governance & Ethics (`35%` complete):** Complete draft dossier (`14` criteria, `12` tracker entries) and HMAC verification engine exist, but `0/23` real institutional/IEC/DUA approvals are signed.
  - **Research Publication (`25%` complete):** Rigorous technical reports (`STUDY2_REPORT.md`, `RESULTS_SUMMARY.md`) exist, but no formal manuscript has been drafted.

### 2. What are our strongest technical achievements?
1. **Uncompromising Scientific Honesty & Leakage Elimination:** Catching site-confound overfitting (`0.7221` site-only in-sample AUC vs. `0.5342` LOIO), pre-registering Study 2 on OSF prior to data download, keeping sealed NYU one-shot (`0.5765` Inconclusive Zone), and transparently reporting negative incremental findings (`Study 2b: ΔAUC = -0.0024, p = 0.9303`) rather than cherry-picking post-hoc metrics.
2. **Methodological Rigor in the Hybrid Design:** Enforcing two pre-registered disjoint pools (`Q1/Q2`) with Bonferroni `97.5%` CIs, co-primary unweighted mean per-site AUC to block site-prevalence traps, nested inner-LOIO selection, strict in-fold resampling/scaling/residualization/Fréchet tangent projection, negative-control mutation tests, and explicit `Q2` power + MDE bounds (`HYBRID_PLAN.md`).
3. **Production-Grade Raw-MRI Safety & Memory Engineering (`NeuroADHD_RawMRI-PipeLine`):** Implementing a `23`-stage raw BIDS pipeline under a `2.5 GB` ceiling (`0.29–0.50 GB` measured), single-step composed pullback resampling, Quickshear zero-brain-loss defacing, honest `SKIPPED_TOOL_UNAVAILABLE` fallbacks, fail-closed HMAC-SHA256 authorization gates, and `524` passing tests (`82%` `src/` coverage) with strict `'self'` CSP enforcement.

### 3. What are the biggest research weaknesses?
1. **Sample Size & Statistical Power Limitations:** Study 1 (`N=153`, `Peking_2 N=20`) had minimal power (~`0.30–0.83` ROC-AUC CI width). Even at `N=564`, `Q2` Hybrid power simulations show only **`0%` power at connectivity AUC `0.55`**, **`10%` at `0.585`**, and **`48%` at `0.649`** (`80%+` only at `~0.68–0.70`), leaving moderate true effects undetectable under multi-site LOIO shifts.
2. **Severe Motion & Demographic Confounding (`p = 0.0011`):** Motion (`0.6110`) and age+sex (`0.5697`; combined `0.6487`) strongly predict ADHD status across ADHD-200 sites, while stricter motion scrubbing (`<= 0.20 mm`) discards `67%` of development data (`78.4%` of ADHD cases).
3. **Prior Exposure & Spent Holdouts:** `126` dev subjects + `6` NYU subjects in Study 2 overlapped Study 1 (`153`); `Peking_2` was scored `10` times and shares scanner hardware with training; and sealed NYU (`N=196/216`) is now permanently spent—leaving **zero untouched external confirmatory test set** inside ADHD-200.
4. **Preprocessing & Feature Generalizability Unknowns:** Precomputed Athena derivatives lacked framewise `rp_*.1D` traces (requiring NIAK matrix conjugation and a 3-vs-4 frame sensitivity disclosure), and `PoC V2` has `historical_concordance_status: NOT_ASSESSED` against C-PAC.

### 4. What could prevent this project from becoming a publication-quality research paper?
1. **Reporting Contradictions:** Unfixed discrepancies in older Study 1 reports (`final_locked_test_report.md` calling `0.5600` "solid" / "ONCE", wrong `Peking_2` `6/14` counts in `model_comparison.html`) or `NeuroADHD_RawMRI` `main` failing `test_13` would undermine peer-review credibility immediately if cited unedited.
2. **Lack of an Untouched External Cohort:** Because all 5 multi-class ADHD-200 institutions (`N=620`) have been observed across Study 1/2/2b, any Hybrid result—positive or negative—is strictly exploratory unless corroborated on an independent cohort (e.g., ABCD, HBN) or clearly framed as a **pre-registered multi-site null benchmark & methodological audit** (which is publishable as a rigorous null/benchmark paper!).
3. **In-Sample SHAP Attribution:** Study 1 `run_explainability.py` computed global SHAP/permutation importance on the same `133` subjects used to fit `SelectKBest(k=100)`, disqualifying biomarker interpretation claims from those edge rankings.
4. **Missing Raw-Data Concordance:** Without an authorized $N=6$ real-MRI pilot + C-PAC concordance run, `NeuroADHD_RawMRI-PipeLine` can only be claimed as a **synthetically verified engineering framework** (`SYNTHETIC_VERIFIED != CLINICALLY_VALIDATED`).

### 5. What should we do next?
1. **Reconcile and execute the Hybrid benchmark:** Decide cleanly from `HEAD = 01a962a` whether to run the 10-seed null calibration + suites, tag `hybrid-frozen`, and execute `run_hybrid_exploration.py --execute-real` (`~16.4 min`), then document `HYBRID_RESULTS.md` + `hybrid-results`.
2. **Merge `fix/dashboard-pilot-warning` into `main` in `NeuroADHD_RawMRI-PipeLine`** so `main` is green (`524 passed`) and CSP-clean.
3. **Fix repository hygiene & stale reports** in `NEUROADHD` (`OverviewView.jsx` `models[2]` lookup, `server.py` CORS/locks, `LICENSE` files, `README.md` + Study 1 report corrections, triage 4 untracked files).

### 6. What should be our roadmap for the next 30 days?
- **Days 1–5 (Close Empirical ML Loop & Clean Repos):** Run Hybrid 10-seed null check + `--execute-real`, update `ModelDashboard` with `HYBRID_RESULTS.md`, merge `fix/dashboard-pilot-warning` to `main` in `RawMRI`, fix `OverviewView.jsx` / `server.py` / `README.md` / stale Study 1 HTML reports, and add `LICENSE` files.
- **Days 6–15 (Governance Filing & Tooling Provisioning):** Provision containerized/local `pydeface`, FSL (`flirt`/`topup`), and AFNI `3dTshift`; submit DHR NECRBHR IEC application + retrospective/pilot consent-waiver + NITRC DUA + DPDP Act 2023 privacy dossier (`GOV-APP-001`..`012`).
- **Days 16–22 (Constrained Feasibility Audit upon Authorization, or Manuscript Drafting if Pending):** If IEC/DUA/HMAC approvals clear, execute the authorized $N=6$ pilot (`CPAC_CONCORDANCE_PLAN.md`); concurrently freeze figures, consortia flowcharts, power tables, and OSF provenance into a unified paper draft (*Null/Methodological Benchmark of Multi-Site Resting-State fMRI ADHD Classification + Fail-Closed BIDS Preprocessing Architecture*).
- **Days 23–30 (Manuscript Polish & External Cohort Planning):** Complete internal review of the manuscript, ensure every number matches frozen JSONs/reports (`100%` audit traceability), and prepare data-access application for an independent external pediatric cohort (e.g., HBN or ABCD) if future confirmatory testing is pursued.

### 7. What is the exact current state of the project as of December 1, 2026?
- **`NEUROADHD` (`down/`):** On branch `exploratory/hybrid-models` at commit `01a962a` (`176` total commits, `6` annotated tags, `4` untracked doc/PDF files, `0` `LICENSE` files). Study 1 (`N=153`/`118`/`Peking_2 N=20`), Study 2 (`N=368`/`404` dev + spent sealed NYU `N=196`/`216`, `0.5765` Inconclusive Zone), and Study 2b (`N=564`, `ΔAUC = -0.0024, p = 0.9303`, `"no evidence..."`) are complete and recorded. Hybrid 38-config two-pool exploration is frozen-ready and synthetically rehearsed (`710.5s`, `0` warnings), **not yet frozen (`hybrid-frozen` absent) and never run on real labels**. `NeuroADHD_ModelDashboard` runs on `:8000`/`:5173` with `1` live inference tab and `9` static JSON tabs (`models[2]` fragile positional indexing still present).
- **`NeuroADHD_RawMRI-PipeLine` (`../untitled folder`):** On branch `fix/dashboard-pilot-warning` at commit `43905f0` (`7` commits ahead of `main` `1bce052`, unpushed, `0` tags, `0` `LICENSE` files). The 23-stage PoC V2 pipeline, DICOM intake, and `:8765` local workbench pass `524` tests (`7` skipped, `0` failed, `82%` `src/` coverage) with `0` CSP violations on synthetic phantoms, while **`real_data_authorized = false` (`23/23` register items and `12/12` `GOV-APP-*` approvals `PENDING`), clinical host binaries (`6/7`) are missing, and zero real participant MRI scans have been processed.**
