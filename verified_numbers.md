# Verified Ground-Truth Numbers — `NeuroADHD` Research Project Only

> **Scope Policy:** Strictly covers the **NeuroADHD Research Project** (`Study 1`, `Study 2`, and `Study 2b`) across `NeuroADHD/`, `NeuroADHD_ModelBenchmark/`, `NeuroADHD_ModelDashboard/`, `docs/study2/`, and `docs/exploratory/`. Zero raw-MRI pipeline items are included.  
> **Zero-Guessing Policy:** Every figure below is copied directly from primary repository JSON, CSV, or Markdown report files. Any number missing from primary saved artifacts or conflicting across files is flagged explicitly under **Section 6 (`UNVERIFIED / MISSING / DISCREPANCIES`)** before any slides are constructed.

---

## 1. Cohort Sizes, Splits & Exclusion Funnel

| Value | Metric Name | Study | N / Split Details | Exact Source File & Line / JSON Key |
|---:|---|---|---|---|
| `162` | Official S3 CC200 subjects audited (`1` Peking_3 lacked `global0` variant) | Study 1 | Pre-download S3 manifest | `ADHD200_Official/reports/cc200_availability_report.md` (cited in audit); downloaded matched = `161` in `validation_summary.json` |
| `161` | Downloaded & phenotype-matched CC200 subjects (`10` sites) | Study 1 | `Peking_1` 38, `KKI` 24, `Pittsburgh` 21, `Peking_2` 20, `NeuroIMAGE` 19, `OHSU` 14, `Peking_3` 11, `Brown` 7, `NYU` 6, `WashU` 1 | `NeuroADHD/data/adhd200/interim/validation_summary.json:L5,L109-111,L172-183` |
| `7` | Dropped `Brown` subjects (`DX = pending`) | Study 1 | Diagnostic filter (`161 -> 154`) | `NeuroADHD/data/adhd200/interim/validation_summary.json:L113-163` (`missing_or_pending_diagnosis: 7`) & `inspection_report.md:L16-20` |
| `154` | Usable labeled subjects (`104` Control, `50` ADHD) | Study 1 | Post-DX exclusion (`154 -> 153`) | `NeuroADHD/data/adhd200/interim/validation_summary.json:L169-171` & `cc200_extraction_summary.json:L6` |
| `1` | Dropped `WashU` subject (`83` constant ROIs, `std == 0`) | Study 1 | Signal QC filter | `NeuroADHD/data/adhd200/features/cc200/cc200_extraction_summary.json:L8-14,L42` |
| `153` | Extracted usable subjects (`103` Control [`67.32%`], `50` ADHD [`32.68%`]) | Study 1 | Full Study 1 extracted table `(153, 19903)` | `NeuroADHD/data/adhd200/features/cc200/cc200_extraction_summary.json:L7,L18-19,L29-32`; majority acc `67.32%` in `followup_study/REPORT.md:L5` |
| `114` | Train split (`84` Control, `30` ADHD) | Study 1 | `Peking_1` 38, `KKI` 24, `Pittsburgh` 21, `OHSU` 14, `Peking_3` 11, `NYU` 6 | `NeuroADHD/data/adhd200/processed/splits/subject_split_manifest.csv` (`partition == "train"`) & `run_20261004_182834_ensemble/logs/run.log:L2` |
| `19` | Validation split (`9` Control, `10` ADHD) | Study 1 | `NeuroIMAGE` site | `NeuroADHD/data/adhd200/processed/splits/subject_split_manifest.csv` & `run_20261004_182834_ensemble/logs/run.log:L3` |
| `133` | Refit Train + Validation subjects | Study 1 | `114 + 19` combined prior to single `Peking_2` test | `NeuroADHD_ModelBenchmark/runs/run_20261004_182318_final_locked/final_model_metadata.json:L15` |
| `20` | Locked Test split (`10` Control, `10` ADHD) | Study 1 | `Peking_2` site | `NeuroADHD/data/adhd200/processed/splits/subject_split_manifest.csv` & `final_test_results.json:L3-4` |
| `118` | Clean Config 2 subset (`68` Control [`57.63%`], `50` ADHD [`42.37%`]) | Study 1 | Excludes zero-ADHD `OHSU` (`14`) & `Pittsburgh` (`21`); `4` institutions (`Peking` 69, `KKI` 24, `NeuroIMAGE` 19, `NYU` 6) | `NeuroADHD_ModelBenchmark/experiments/followup_study/REPORT.md:L6` & `MODEL_COMPARISON_REPORT.md:L3-4` |
| `404` | Study 2 Development complete `rest_1` scans (`242` TDC, `162` ADHD) | Study 2 | `Peking` 194, `KKI` 83, `OHSU` 79, `NeuroIMAGE` 48 (`no_exclusion_404`) | `NeuroADHD/data/athena/results/study2_dev_results.json:L78` & `docs/study2/STUDY2_REPORT.md:L100` |
| `36` | Primary FD exclusions in Dev (`12` [`5.0%`] TDC vs `24` [`14.8%`] ADHD) | Study 2 | Two-sided Fisher exact $p = 0.0011$ (`mean FD > 0.50 mm` or `>20%` frames `>0.50 mm`) | `docs/study2/STUDY2_REPORT.md:L98` (Table 1) |
| `368` | Primary Dev retained cohort (`230` TDC [`62.50%`], `138` ADHD) | Study 2 | `Peking` 189, `KKI` 79, `OHSU` 58, `NeuroIMAGE` 42 (`primary_368`) | `NeuroADHD/data/athena/results/study2_dev_results.json:L3` & `docs/study2/STUDY2_REPORT.md:L98` |
| `216` | Sealed NYU complete `rest_1` scans (`98` TDC, `118` ADHD) | Study 2 | Excluded `20` scans (`7` TDC `7.1%`, `13` ADHD `11.0%`, Fisher $p = 0.3568$) | `NeuroADHD/data/athena/results/study2_sealed_results.json:L2-12` & `docs/study2/STUDY2_REPORT.md:L102` |
| `196` | Primary Sealed NYU retained cohort (`91` TDC, `105` ADHD [`53.57%`]) | Study 2 | Governing `primary_sealed` external test | `NeuroADHD/data/athena/results/study2_sealed_results.json:L9-11,L18-20` & `docs/study2/STUDY2_REPORT.md:L102,L164` |
| `132` | Subject overlap Study 1 ↔ Study 2 (`126` Dev + `6` NYU) | Study 2 | Shared ADHD-200 participants | `docs/study2/STUDY2_REPORT.md:L23,L215` |
| `564` | Primary clean 5-site cohort (`321` TDC [`56.91%`], `243` ADHD) | Study 2b | `NYU` 196, `Peking` 189, `KKI` 79, `OHSU` 58, `NeuroIMAGE` 42 (`rest_1` only) | `NeuroADHD/data/athena/results/exploratory_results.json` (`primary_analysis.n_subjects`) & `docs/exploratory/EXPLORATORY_PLAN_DRAFT.md:L72` |
| `620` | All-scans sensitivity cohort (`340` TDC [`54.84%`], `280` ADHD) | Study 2b | `404` Dev + `216` NYU (`56` total FD exclusions) | `NeuroADHD/data/athena/results/exploratory_results.json` (`sensitivity_analyses.all_620.n_subjects`) & `EXPLORATORY_PLAN_DRAFT.md:L64-73` |
| `295` | Multi-run subset (`CFG_13`–`CFG_16`, `NYU` + `OHSU`) | Study 2b | Averaged `rest_1`/`rest_2`/`rest_3` | `NeuroADHD/data/athena/results/exploratory_results.json` (`multirun_family_cfg13_16.n_subjects`) & `RESULTS_SUMMARY.md:L192` |
| `414` / `438` | Motion-matched sensitivity cohorts (`207` / `219` pairs) | Study 2b | `matched_215` (`N=414`), `matched_226` (`N=438`) | `NeuroADHD/data/athena/results/exploratory_results.json` (`sensitivity_analyses`) & `RESULTS_SUMMARY.md:L152,L171` |

---

## 2. Feature Extraction, Preprocessing & Model Architecture Parameters

| Value | Parameter / Metric Name | Study | Notes | Exact Source File & Line / JSON Key |
|---:|---|---|---|---|
| `200` | Atlas ROIs (Craddock CC200); `T` `77–261` timepoints (`0` missing cells) | Study 1 | C-PAC `0.01–0.10 Hz`, GSR OFF (`global0`), Friston/CompCor/trends | `NeuroADHD/data/adhd200/interim/validation_summary.json:L6-36` & `extract_cc200_connectivity.py:L21` |
| `19,900` | Pairwise Fisher-$z$ edges ($\binom{200}{2}$, clipped $\epsilon = 10^{-7}$, `0` clipped) | Study 1 | Strict upper triangle `k=1` | `NeuroADHD/data/adhd200/features/cc200/cc200_extraction_summary.json:L16,L36-41` |
| `190` | Populated Athena CC200 ROIs (`10` cluster IDs empty) | Study 2 / 2b | Athena `0.009–0.08 Hz`, GSR OFF; `0` dropped across `404` scans | `docs/study2/STUDY2_REPORT.md:L199` |
| `17,955` | Athena pairwise Fisher-$z$ edges ($\binom{190}{2}$, clipped $\epsilon = 10^{-7}$) | Study 2 / 2b | Used identically in Study 2 & Study 2b | `NeuroADHD/data/athena/results/study2_dev_results.json:L4` & `docs/study2/STUDY2_REPORT.md:L199-200` |
| `100` | Selected features via in-fold `SelectKBest(f_classif, k=100)` | Study 1 / 2 | Preceded by `SimpleImputer(median) -> VarianceThreshold(0.0) -> StandardScaler` | `NeuroADHD_ModelBenchmark/runs/run_20261004_182318_final_locked/final_model_metadata.json:L5` & `docs/study2/PREREGISTRATION.md:L22-25` |
| `50 / 3` | Locked `RandomForestClassifier`: `n_estimators=50`, `max_depth=3`, `max_features='sqrt'`, `class_weight='balanced'`, `random_state=42` | Study 1 / 2 | Frozen artifact (`final_model.joblib` = `74,409` bytes) | `NeuroADHD_ModelBenchmark/runs/run_20261004_182318_final_locked/final_model_metadata.json:L6-14`, `README.md:L31` |
| `126+1` / `12+4` | Exploration budgets: `127` (`126` + ensemble) in `final_candidate`; `12` primary + `4` multi-run late-fusion in Study 2b | Study 1 / 2b | Seed `42`; `2,000` bootstrap resamples (`1,000` in Study 1 followup); `200`/`1,000` perms | `NeuroADHD_ModelBenchmark/experiments/final_candidate/REPORT.md:L7`, `docs/exploratory/RESULTS_SUMMARY.md:L7,L10` |

---

## 3. Study 1 Results (C-PAC, `19,900` Edges)

| Value | Metric Name | Split / Config | N / CI / p-value | Exact Source File & Line / JSON Key |
|---:|---|---|---|---|
| `68.42%` (`0.6842`) | Locked Balanced RF Validation Accuracy (`13 / 19`) | Val (`NeuroIMAGE`) | `N=19` (`9` Ctrl, `10` ADHD); Sens `0.7000`, Spec `0.6667`, F1 `0.7000`, BalAcc `68.33%` | `NeuroADHD_ModelBenchmark/runs/run_20261004_182318_final_locked/run_report.json:L9` & `run_20261004_182834_ensemble/logs/run.log:L7` |
| `0.7000` | Locked Balanced RF Validation ROC-AUC | Val (`NeuroIMAGE`) | `N=19` | `NeuroADHD_ModelBenchmark/runs/run_20261004_182318_final_locked/run_report.json:L8` & `run_20261004_182834_ensemble/logs/run.log:L7` |
| `36.84%–47.37%` | Unweighted Baseline Validation Accuracy (`full_benchmark_01`) | Val (`NeuroIMAGE`, `N=19`) | RF `42.11%` (Sens `0.10`, AUC `0.7333`); XGBoost `47.37%` (Sens `0.0`, AUC `0.7111`); LogReg `42.11%` (Sens `0.0`, AUC `0.6889`); LinSVM `36.84%` (Sens `0.0`, AUC `0.6889`); RBF SVM `47.37%` (Sens `0.0`, AUC `0.6889`); ExtraTrees `47.37%` (Sens `0.10`, AUC `0.6889`) | `NeuroADHD_ModelBenchmark/runs/full_benchmark_01/run_report.json` (`models.*.validation_metrics`) |
| `63.16%` / `68.42%` | Balanced Single & Voting Validation Accuracy (`run_..._ensemble`) | Val (`NeuroIMAGE`, `N=19`) | Balanced XGB `63.16%` (`0.6333` AUC); Balanced ExtraTrees `63.16%` (`0.6111` AUC); Soft Voting `RF+XGB` `68.42%` (`0.6889` AUC, Sens `0.60`, F1 `0.6667`) | `NeuroADHD_ModelBenchmark/runs/run_20261004_182834_ensemble/logs/run.log:L8-11` & `validation_results.csv:L9` |
| `55.00%` (`0.55`) | Baseline Unweighted RF Test Accuracy (`9` baseline runs) | Test (`Peking_2`, `N=20`) | BalAcc `55.00%`, AUC `0.6300`, Sens `0.3000`, Spec `0.8000`, F1 `0.4000` (`TP=3, TN=8, FP=2, FN=7`) | `NeuroADHD_ModelBenchmark/results/run_20261004_171321/final_test_results.json:L5-20` |
| `60.00%` (`0.60`) | **Locked Balanced RF Final Test Accuracy** (`12 / 20`) | Test (`Peking_2`, `N=20`) | BalAcc `60.00%`, Sens `0.6000`, Spec `0.6000`, F1 `0.6000` (`TP=6, TN=6, FP=4, FN=4`) | `NeuroADHD_ModelBenchmark/results/final_locked/final_test_results.json:L6-19` |
| `0.5600` (`0.56`) | **Locked Balanced RF Final Test ROC-AUC** | Test (`Peking_2`, `N=20`) | PR-AUC `0.6341` | `NeuroADHD_ModelBenchmark/results/final_locked/final_test_results.json:L12-13` |
| `0.7221` / `0.6745` / `0.3326` | Site-Only LogReg ROC-AUC (`In-sample` / `5-Fold` / `LOIO`) | Full (`N=153`) | Acc `69.28%` / `67.58%` / `67.32%` vs Majority `67.32%` (proves zero-ADHD site confounding) | `NeuroADHD_ModelBenchmark/experiments/followup_study/REPORT.md:L57-59` |
| `0.5342` (`[0.439, 0.633]`) | Nested Connectivity LOIO ROC-AUC on Full Cohort | Full (`N=153` LOIO) | Acc `58.82%`, BalAcc `51.92%`, perm $p = 0.0859$ (not significant; `RF+K100` perm obs `0.5122`) | `NeuroADHD_ModelBenchmark/experiments/followup_study/REPORT.md:L32,L89` |
| `0.6250` (`[0.518, 0.726]`) | **Locked Balanced RF Clean LOIO ROC-AUC** | Clean 4-site (`N=118`) | Acc **`61.86%`** `[53.4%, 70.3%]`, BalAcc **`60.82%`** `[51.8%, 69.9%]`, Sens `54.00%`, Spec `67.65%`, perm $p = 0.0100$ | `NeuroADHD_ModelBenchmark/experiments/model_comparison/MODEL_COMPARISON_REPORT.md:L14-20` |
| `0.6253` (`[0.521, 0.728]`) | 126-Config Nested Candidate Ensemble LOIO ROC-AUC | Clean 4-site (`N=118`) | Acc **`58.47%`** `[48.3%, 67.8%]`, BalAcc `56.03%`, Sens `40.00%`, Spec `72.06%`, perm $p = 0.0050$ | `NeuroADHD_ModelBenchmark/experiments/model_comparison/MODEL_COMPARISON_REPORT.md:L14-20` & `final_candidate/REPORT.md:L13-15` |
| `0.5857` (`[0.489, 0.685]`) | Age & Sex Only (`LogisticRegression`) LOIO ROC-AUC | Clean 4-site (`N=118`) | Acc **`61.02%`**, BalAcc `63.26%`, Sens `78.00%`, perm $p = 0.0498$ | `NeuroADHD_ModelBenchmark/experiments/model_comparison/MODEL_COMPARISON_REPORT.md:L14-20` |
| `+0.0003` / `+0.0397` | Paired $\Delta\text{AUC}$: Candidate vs RF (`+0.0003`, $p=0.4960$) & RF vs Age/Sex (`+0.0397`, $p=0.2670$) | Clean 4-site (`N=118`) | CIs `[-0.0633, +0.0639]` and `[-0.1061, +0.1695]` (both cross 0) | `NeuroADHD_ModelBenchmark/experiments/model_comparison/MODEL_COMPARISON_REPORT.md:L28-38` |
| `0.6063` / `0.6253` | `balancing_study` top LOIO (`KNN+BorderlineSMOTE` AUC `0.6063`, Acc `51.63%`, BalAcc `57.90%`) & top Stratified-5F (`RBF SVM+SMOTEENN` AUC `0.6253`, Acc `50.33%`) | Full (`N=153`) | Note `Linear SVM` LOIO Acc `67.32%` had `Sens=0.0000`, `AUC=0.2990` | `NeuroADHD_ModelBenchmark/experiments/balancing_study/REPORT.md:L29,L59,L73-74` |

---

## 4. Study 2 Results (Pre-Registered Athena Replication, `17,955` Edges)

| Value | Metric Name | Cohort / Split | 95% Bootstrap CI / p-value | Exact Source File & Line / JSON Key |
|---:|---|---|---|---|
| `0.5241` (`0.524134`) | Primary Dev fMRI LOIO ROC-AUC (Locked RF) | `primary_368` (`N=368`) | `[0.4691, 0.5797]`, $p_{\text{perm}} = 0.2298$ (`229/1000`, Section 8.1 NOT MET) | `study2_dev_results.json:L6-9,L72-75` & `docs/study2/STUDY2_REPORT.md:L114` |
| `0.6038` / `0.6163` | Primary Dev Motion-Only & Age/Sex Baseline AUCs | `primary_368` (`N=368`) | Motion `[0.5508, 0.6585]`; Age/Sex `[0.5650, 0.6672]` | `study2_dev_results.json:L33-48` & `docs/study2/STUDY2_REPORT.md:L115-116` |
| `-0.0797` / `-0.0921` | Primary Dev $\Delta\text{AUC}$ (fMRI − Motion & fMRI − Age/Sex) | `primary_368` (`N=368`) | `[-0.1520, -0.0099]` and `[-0.1649, -0.0169]` | `study2_dev_results.json:L55-66` & `docs/study2/STUDY2_REPORT.md:L117-118` |
| `0.5500` / `0.5698` / `0.6048` / `0.5346` | Primary Dev Per-Institution LOIO AUCs (`KKI`, `NeuroIMAGE`, `OHSU`, `Peking`) | `primary_368` | CIs `[0.3930, 0.7026]`, `[0.3959, 0.7529]`, `[0.4521, 0.7430]`, `[0.4537, 0.6152]` | `study2_dev_results.json:L11-31` & `docs/study2/STUDY2_REPORT.md:L124-127` |
| `0.5740` (`0.574023`) | Sensitivity Dev fMRI LOIO ROC-AUC (Motion `0.6158`, Age/Sex `0.5857`) | `no_exclusion_404` (`N=404`) | `[0.5243, 0.6243]`, $p_{\text{perm}} = 0.0050$, $\Delta_{\text{motion}} = -0.0418$ `[-0.0890, +0.0087]` | `study2_dev_results.json:L81-150` & `docs/study2/STUDY2_REPORT.md:L141-145` |
| `0.5765` (`0.576452`) | **Primary Sealed NYU fMRI ROC-AUC** | `primary_sealed` (`N=196`) | `[0.496177, 0.656518]` -> **Inconclusive Zone** (`CI_lo <= 0.50`) | `study2_sealed_results.json:L23-28` & `docs/study2/STUDY2_REPORT.md:L168` |
| `0.6069` / `0.5806` | Sealed NYU Motion-Only & Age/Sex Descriptive AUCs | `primary_sealed` (`N=196`) | Motion `[0.527556, 0.680484]`; Age/Sex `[0.500044, 0.659267]` | `study2_sealed_results.json:L29-38` & `docs/study2/STUDY2_REPORT.md:L169-170` |
| `0.5770` (`0.576963`) | Sensitivity Sealed NYU fMRI ROC-AUC (Motion `0.6076`, Age/Sex `0.6150`) | `sensitivity_no_exclusion` (`N=216`) | `[0.499996, 0.652819]` -> **Inconclusive Zone** (`CI_lo <= 0.50`) | `study2_sealed_results.json:L47-62` & `docs/study2/STUDY2_REPORT.md:L176-178` |
| `~18%` / `~26%` | Pre-registered power for $\Delta\text{AUC}=+0.04$ (`N=404` / `N=620`) | Protocol power note | Two-sided $\alpha = 0.05$ | `docs/study2/STUDY2_REPORT.md:L214` & `PREREGISTRATION.md` Sec 7.2 |

---

## 5. Study 2b Results (Exploratory 12+4 Late Fusion on Athena `N=564` / `620`)

| Value | Metric Name | Cohort / Config | 95% Bootstrap CI / p-value | Exact Source File & Line / JSON Key |
|---:|---|---|---|---|
| `0.6110` / `0.5697` / `0.6487` | Non-Imaging Baselines (`Motion`, `Age+Sex`, `Motion+Age+Sex`) | Primary (`N=564`, 5-site LOIO) | `[0.5639, 0.6585]`, `[0.5233, 0.6154]`, `[0.6047, 0.6917]` | `exploratory_results.json` (`primary_analysis.baselines`) & `RESULTS_SUMMARY.md:L33-35` |
| `0.5511` | Max Connectivity-Only AUC (`CFG_01`: Pearson `k=100` + Balanced RF) | Primary (`N=564`) | `[0.5050, 0.5969]`; Fused `0.6426`; Test 1 $p = 0.4378$ (`200` perms) | `exploratory_results.json` (`CFG_01`, `permutation_tests`) & `RESULTS_SUMMARY.md:L38,L49` |
| `0.5371` / `0.5372` / `0.5040` | Representative Connectivity-Only AUCs (`CFG_02` Pearson+L2 LR; `CFG_06` Tangent+L2 LR; `CFG_09` Motion-Resid+RF) | Primary (`N=564`) | `CFG_02` `[0.4916, 0.5863]`, `CFG_06` `[0.4898, 0.5864]`, `CFG_09` `[0.4558, 0.5538]` | `exploratory_results.json` (`primary_analysis.configs`) & `RESULTS_SUMMARY.md:L50,L54,L57` |
| `0.6463` / `-0.0024` | Chosen Config (`CFG_09`) Fused AUC & $\Delta\text{AUC}_{\text{vs\_cov}}$ | Primary (`N=564`) | Fused `[0.6030, 0.6904]`; $\Delta$ `[-0.0144, +0.0096]`, Test 2 $p = 0.9303$; `1/5` sites positive (`Peking +0.0118`) | `exploratory_results.json` (`CFG_09`, `interesting_conjunction`) & `RESULTS_SUMMARY.md:L39-43,L57` |
| `0.5783` / `0.6440` / `+0.0093` | All-Scans Sensitivity (`N=620`): Max Conn (`CFG_03`), Chosen (`CFG_06`) Fused & $\Delta\text{AUC}$ | `all_620` (`N=620`) | Baseline `Motion+Age+Sex = 0.6347`; $\Delta$ `[-0.0121, +0.0286]` | `exploratory_results.json` (`sensitivity_analyses.all_620`) & `RESULTS_SUMMARY.md:L134-144` |
| `0.5560` / `0.6503` / `-0.0209` | Multi-Run Family (`N=295`, NYU+OHSU): Max Conn (`CFG_13`), Chosen (`CFG_15`) Fused & $\Delta\text{AUC}$ | `multirun_family_cfg13_16` (`N=295`) | Baseline `Motion+Age+Sex = 0.6712`; Bonferroni $\alpha = 0.0125$, `0` significant (`p >= 0.2587`) | `exploratory_results.json` (`multirun_family_cfg13_16`) & `RESULTS_SUMMARY.md:L194-205` |
| `0.0%` / `8.0%` / `22.0%` | Pre-frozen 3-part conjunction power estimates (Null `0.50`, Weak `0.55`, Weak `0.60`) | `50` synthetic reps each | `0/50`, `4/50`, `11/50` pass full conjunction | `docs/exploratory/RESULTS_SUMMARY.md:L24-26` |

---

## 6. `UNVERIFIED / MISSING / DISCREPANCIES` (Please Confirm Before Building Slides)

1. **Study 1 Train Class-Count Metadata Typo (`84/30` vs `37/77`):**  
   - `NeuroADHD_ModelBenchmark/runs/full_benchmark_01/run_report.json:L37-38` lists `"adhd_count": 37, "control_count": 77` in its top-level `splits.train` metadata, **whereas** the authoritative split file `NeuroADHD/data/adhd200/processed/splits/subject_split_manifest.csv` merged with `cc200_connectivity_features.csv` and `run_20261004_182834_ensemble/logs/run.log:L2` both verify **`84` Control / `30` ADHD** (`84+9+10 = 103` Control; `30+10+10 = 50` ADHD = `153` total). *Plan: use the verified `84 Control / 30 ADHD`.*
2. **Study 2 (`N=368`/`196`) & Study 2b (`N=564`/`620`) Raw Accuracy % Not Recorded in Primary JSONs:**  
   - Official Study 2 (`study2_dev_results.json`, `study2_sealed_results.json`) and Study 2b (`exploratory_results.json`) primary result files report **`ROC-AUC`** (with 95% CIs and permutation $p$-values) and **did not save raw `% Accuracy` or `Balanced Accuracy`** for those models (unlike Study 1, which recorded both Accuracy and ROC-AUC).  
   - *Plan: On Slides 10, 11, and 12 (Study 2, Study 2b, Cross-Study Comparison), plot **ROC-AUC** (with 95% CI error bars) rather than mixing or synthesizing unlogged Study 2/2b accuracy percentages — unless you explicitly approve citing our isolated read-only run (`51.63%` Dev 368, `53.57%` NYU 196, `53.72%` 5-site 564), which is NOT part of the committed result JSONs.*
3. **README Line 96 Shape Convention Wording (`T x 200` vs `200 x T`):**  
   - `README.md:L96` writes "`T` timepoint rows and 200 columns", whereas actual C-PAC `roi_CC200.csv` files and `extract_cc200_connectivity.py:L29-48` are **`200` ROI rows × `T` timepoint columns** (plus `node/volume` header) transposed internally to `(T, 200)`. *Plan: state the verified `(200, T)` CSV → transposed `(T, 200)` matrix.*
4. **Slide 1 Metadata Placeholders:**  
   - Author / Presenter name(s), Team/Institution, and exact Presentation Date (December 2, 2026 unless specified otherwise) are not pulled unless you specify what should appear on Slide 1 (Title slide).
5. **Tech Stack Tooling (`Slide 7` + Deck Build Dependencies):**  
   - Repo stack verified: `Python 3.11.15`, `scikit-learn 1.9.1`, `xgboost 3.2.0`, `imbalanced-learn 0.14.2`, `nilearn 0.14.1`, `scipy 1.17.1`, `numpy 2.4.6`, `pandas 3.0.6`, `shap 0.51.0`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `joblib 1.6.0`, `FastAPI 0.142.2`, `Uvicorn 0.54.0`, `React 19.2.8` + `Vite 8.3.0`.
   - **Environment note for Step 2 & Step 3:** Neither `python-pptx` / `pptxgenjs` nor `libreoffice` (`soffice`) is currently installed on this machine (`pdftoppm` and `Pillow` ARE installed). Please confirm whether I may install `python-pptx` (e.g. inside `.venv`) and `libreoffice` (via `brew`) once you confirm `verified_numbers.md`, or how you prefer PDF conversion/rendering to run.
