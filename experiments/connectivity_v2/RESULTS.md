# Exploratory Connectivity v2 (`experiments/connectivity_v2/`): Fisher-$z$ vs. Tangent Space vs. ComBat vs. Regularized Linear Models

> [!WARNING]
> **EXPLORATORY ONLY — MULTIPLE-TESTING & PRIOR-EXPOSURE CAVEATS**  
> 1. All **564** Study 2 subjects (including all **196 NYU** subjects) were previously used in Study 2 confirmatory and Study 2b exploratory runs.  
> 2. Testing **13** configurations per dataset (**26** total) raises the chance of a lucky result; all paired bootstrap 95% CIs vs. Stage A (`A_fisher_z_rf`) must be interpreted accordingly.

**Branch:** `exp/connectivity-v2` (branched from `exp/vit`, isolated in `experiments/connectivity_v2/`; zero existing files modified)  
**Seeds:** `42, 100, 2026` where randomness exists (`RF`, `elastic_net_lr` SAGA); deterministic models (`l2_lr`, `linear_svm` with fixed inner CV) are reported with `std = 0.0000`.

---

## 1. Pre-Flight Checks: ROI Time Series & Study 2b Overlap

1. **ROI Time Series Availability (all verified present and finite):**
   - **Study 1 (`N=133`, excluding `Peking_2`):** All `133 / 133` subjects have `roi_CC200.csv` under `NeuroADHD/data/adhd200/raw/cc200/<id>_session_1/` with **`200` ROIs** (`T = 77..261` timepoints, `0` missing, `0` constant-ROI subjects).
   - **Study 2 (`N=564` primary-QC: `368` dev + `196` NYU):** All `564 / 564` subjects have valid `rest_1` ROI time series in `NeuroADHD/data/athena/features/exploratory_label_free_cache.npz` (`timeseries_obj`, **`190` populated CC200 ROIs**, `0` missing).
2. **Methods Already Tried in Study 2b (`scripts/run_exploratory.py`, `scripts/run_hybrid_exploration.py`):**
   - **Tried in Study 2b (on Study 2 `N=564` only):**
     - `tangent_space` (Ledoit-Wolf + Fréchet geometric mean) with `RF` and `L2 LR` (`CFG_05`–`CFG_08` in `run_exploratory.py`, Conn-Only AUCs `0.4780–0.5372`).
     - `tangent_k100` with `l2_lr`, `enet_lr`, `linear_svm`, and `et` (`HYB_17`–`HYB_20` in `run_hybrid_exploration.py`) using **fixed** hyperparameters (`C=1.0`, `l1_ratio=0.5`), **without** inner site-grouped CV tuning.
   - **NOT previously run:**
     - **ComBat** was **not** run in Study 2b (`HYBRID_PLAN.md` replaced ComBat with transductive within-institution $z$-scoring).
     - **Inner site-grouped CV tuning** of `(k, C, l1_ratio)` for `elastic_net_lr`, `l2_lr`, and `linear_svm` on tangent features (with and without ComBat) was **not** run in Study 2b.
     - **Study 1 (`N=133`, excl. `Peking_2`)** had **none** of tangent space, ComBat, or Stage D linear models tested in Study 2b.

---

## 2. Protocol & Fixed Settings (All Preprocessing Fit Within Folds)

- **Evaluation:** Leave-One-Site-Out (LOIO) CV on identical folds:
  - **Study 1 (`N=133`):** `7` sites (`KKI` 24, `NYU` 6, `NeuroIMAGE` 19, `OHSU` 14 [Ctrl-only], `Peking_1` 38, `Peking_3` 11, `Pittsburgh` 21 [Ctrl-only]); `93` TDC / `40` ADHD.
  - **Study 2 (`N=564`):** `5` sites (`KKI` 79, `NYU` 196, `NeuroIMAGE` 42, `OHSU` 58, `Peking` 189 [1–3 combined]); `321` TDC / `243` ADHD.
- **Stage A (`A_fisher_z_rf`):** Fisher-$z$ edges (`19,900` Study 1; `17,955` Study 2) → `SimpleImputer(median) → VarianceThreshold(1e-6) → StandardScaler → SelectKBest(f_classif, k=1000) → Balanced RF(500)`.
- **Stage B (`B_tangent_rf`):** Per-subject ROI time series standardized (`mean=0, std=1`) → `LedoitWolf(assume_centered=True)` covariance → **Fréchet geometric mean** $\bar{\Sigma}$ fitted **strictly on training covariances** → tangent projection (`20,100` features Study 1; `18,145` Study 2) → `Balanced RF(500)`.
- **Stage C (`C_tangent_combat_rf` & `C_trans_tangent_combat_rf`):**
  - **Main non-transductive ComBat (`C_tangent_combat_rf`, `D_combat_*`):** Label-free empirical-Bayes ComBat (`alpha`, `sigma`, `gamma_star[s]`, `delta_star[s]`) fitted **strictly on training sites without diagnosis**. For the **unseen held-out site**, no site parameters are estimated (`gamma*=0, delta*=1`, so held-out tangent features are left unadjusted while training sites are harmonized to the common grand mean and pooled variance).
  - **Transductive sensitivity (`C_trans_*`, `D_combat_trans_*`, reported separately):** Uses **unlabeled** held-out site tangent features to estimate the held-out site's $(\hat{\gamma}^*_{\text{test}}, \hat{\delta}^*_{\text{test}})$ without diagnosis labels.
- **Stage D (`l2_lr`, `linear_svm`, `elastic_net_lr`):** Fixed search grid **`k ∈ {100, 500, 1000}`**, **`C ∈ {0.01, 0.1, 1.0, 10.0}`**, and **`l1_ratio ∈ {0.2, 0.5, 0.8}`** (for `elastic_net_lr`), tuned strictly by **inner site-grouped LOIO CV** within each training fold (maximizing pooled inner OOF ROC-AUC), with decision threshold `τ ∈ [0.25, 0.75]` chosen on inner OOF Balanced Accuracy.

---

## 3. Study 1 Results (`N=133`, Excluding `Peking_2`, 7-Site LOIO)

### 3.1 Pooled Metrics & 95% Paired Bootstrap CIs (`2,000` Resamples; `frac(·)` = bootstrap proportion, not two-sided $p$)

| Config | ROC-AUC (Mean ± Std) | AUC 95% CI (`frac(>0.5)`) | Bal Acc | Sens | Spec | `ΔAUC` vs. Stage A [95% CI] (`frac(>0)`) | `ΔBalAcc` vs. Stage A [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_fisher_z_rf` | **0.5527 ± 0.0033** | [0.4466, 0.6527] (`0.849`) | **0.5172 ± 0.0264** | 0.3750 | 0.6595 | — | — |
| `B_tangent_rf` | 0.4135 ± 0.0385 | [0.3251, 0.5061] (`0.039`) | 0.4122 ± 0.0164 | 0.0000 | 0.8244 | -0.1396 [-0.2298, -0.0536] (`0.001`) | -0.1053 [-0.1832, -0.0276] |
| `C_tangent_combat_rf` | 0.4565 ± 0.0301 | [0.3677, 0.5541] (`0.189`) | 0.3853 ± 0.0135 | 0.0000 | 0.7706 | -0.0958 [-0.1772, -0.0156] (`0.008`) | -0.1319 [-0.2094, -0.0545] |
| `C_trans_tangent_combat_rf` *(transductive)* | 0.4372 ± 0.0187 | [0.3487, 0.5309] (`0.100`) | 0.3781 ± 0.0112 | 0.0000 | 0.7563 | -0.1156 [-0.1945, -0.0407] (`0.001`) | -0.1393 [-0.2177, -0.0616] |
| `D_tangent_l2_lr` | 0.4573 ± 0.0000 | [0.3538, 0.5645] (`0.205`) | 0.4425 ± 0.0000 | 0.1000 | 0.7849 | -0.0971 [-0.2163, +0.0303] (`0.073`) | -0.0761 [-0.1647, +0.0151] |
| `D_tangent_linear_svm` | 0.4522 ± 0.0000 | [0.3519, 0.5608] (`0.189`) | 0.4355 ± 0.0000 | 0.0000 | 0.8710 | -0.1012 [-0.2102, +0.0075] (`0.033`) | -0.0822 [-0.1621, -0.0013] |
| `D_tangent_elastic_net_lr` | 0.5105 ± 0.0313 | [0.4170, 0.6053] (`0.583`) | 0.4728 ± 0.0196 | 0.4833 | 0.4624 | -0.0436 [-0.1695, +0.0841] (`0.248`) | -0.0448 [-0.1510, +0.0659] |
| `D_combat_l2_lr` | 0.4855 ± 0.0000 | [0.3839, 0.5960] (`0.398`) | 0.4353 ± 0.0000 | 0.0750 | 0.7957 | -0.0683 [-0.1796, +0.0493] (`0.122`) | -0.0824 [-0.1600, -0.0052] |
| `D_combat_linear_svm` | 0.5263 ± 0.0000 | [0.4145, 0.6352] (`0.688`) | 0.4621 ± 0.0000 | 0.1500 | 0.7742 | -0.0273 [-0.1413, +0.0853] (`0.327`) | -0.0549 [-0.1356, +0.0271] |
| `D_combat_elastic_net_lr` | 0.5335 ± 0.0302 | [0.4600, 0.6058] (`0.804`) | 0.4678 ± 0.0260 | 0.3083 | 0.6272 | -0.0206 [-0.1287, +0.0878] (`0.370`) | -0.0501 [-0.1407, +0.0430] |
| `D_combat_trans_l2_lr` *(transductive)* | 0.4519 ± 0.0000 | [0.3469, 0.5582] (`0.186`) | 0.4461 ± 0.0000 | 0.0750 | 0.8172 | -0.1021 [-0.2153, +0.0143] (`0.045`) | -0.0725 [-0.1583, +0.0146] |
| `D_combat_trans_linear_svm` *(transductive)* | 0.4871 ± 0.0000 | [0.3827, 0.5944] (`0.405`) | 0.4460 ± 0.0000 | 0.1500 | 0.7419 | -0.0669 [-0.1824, +0.0447] (`0.128`) | -0.0725 [-0.1563, +0.0142] |
| `D_combat_trans_elastic_net_lr` *(transductive)* | **0.5546 ± 0.0410** | [0.4501, 0.6540] (`0.855`) | 0.4606 ± 0.0244 | 0.3333 | 0.5878 | -0.0006 [-0.1070, +0.1102] (`0.491`) | -0.0570 [-0.1560, +0.0420] |

### 3.2 Study 1 Per-Site Breakdown (`AUC / BalAcc / Sens / Spec`, Mean across Seeds; `OHSU` & `Pittsburgh` are Control-only)

| Config | `KKI` (24) | `NYU` (6) | `NeuroIMAGE` (19) | `OHSU` (14, Ctrl) | `Peking_1` (38) | `Peking_3` (11) | `Pittsburgh` (21, Ctrl) |
|---|---|---|---|---|---|---|---|
| `A_fisher_z_rf` | 0.564/0.552/0.417/0.688 | 0.792/0.750/0.500/1.000 | 0.630/0.556/0.333/0.778 | N/A/0.476/0.000/0.476 | 0.671/0.537/0.310/0.764 | 0.679/0.679/0.500/0.857 | N/A/0.492/0.000/0.492 |
| `B_tangent_rf` | 0.548/0.500/0.000/1.000 | 0.708/0.500/0.000/1.000 | 0.691/0.500/0.000/1.000 | N/A/0.810/0.000/0.810 | 0.536/0.500/0.000/1.000 | 0.470/0.500/0.000/1.000 | N/A/0.349/0.000/0.349 |
| `C_tangent_combat_rf` | 0.538/0.500/0.000/1.000 | 0.750/0.500/0.000/1.000 | 0.606/0.500/0.000/1.000 | N/A/0.381/0.000/0.381 | 0.627/0.500/0.000/1.000 | 0.607/0.500/0.000/1.000 | N/A/0.397/0.000/0.397 |
| `C_trans_tangent_combat_rf` | 0.507/0.500/0.000/1.000 | 0.625/0.500/0.000/1.000 | 0.687/0.500/0.000/1.000 | N/A/0.071/0.000/0.071 | 0.615/0.500/0.000/1.000 | 0.643/0.500/0.000/1.000 | N/A/0.540/0.000/0.540 |
| `D_tangent_l2_lr` | 0.469/0.500/0.000/1.000 | 0.625/0.625/0.250/1.000 | 0.656/0.494/0.100/0.889 | N/A/1.000/0.000/1.000 | 0.577/0.530/0.143/0.917 | 0.500/0.357/0.000/0.714 | N/A/0.286/0.000/0.286 |
| `D_tangent_linear_svm` | 0.453/0.500/0.000/1.000 | 0.625/0.500/0.000/1.000 | 0.656/0.500/0.000/1.000 | N/A/1.000/0.000/1.000 | 0.580/0.500/0.000/1.000 | 0.464/0.500/0.000/1.000 | N/A/0.429/0.000/0.429 |
| `D_tangent_elastic_net_lr` | 0.411/0.396/0.208/0.583 | 0.583/0.708/0.417/1.000 | 0.556/0.509/0.167/0.852 | N/A/0.833/0.000/0.833 | 0.500/0.500/1.000/0.000 | 0.476/0.494/0.083/0.905 | N/A/0.286/0.000/0.286 |
| `D_combat_l2_lr` | 0.539/0.531/0.125/0.938 | 0.500/0.500/0.000/1.000 | 0.656/0.500/0.000/1.000 | N/A/1.000/0.000/1.000 | 0.551/0.500/0.000/1.000 | 0.536/0.536/0.500/0.571 | N/A/0.286/0.000/0.286 |
| `D_combat_linear_svm` | 0.523/0.531/0.250/0.812 | 0.375/0.500/0.000/1.000 | 0.644/0.500/0.000/1.000 | N/A/0.714/0.000/0.714 | 0.679/0.536/0.071/1.000 | 0.536/0.661/0.750/0.571 | N/A/0.476/0.000/0.476 |
| `D_combat_elastic_net_lr` | 0.409/0.479/0.000/0.958 | 0.542/0.583/0.167/1.000 | 0.600/0.500/0.333/0.667 | N/A/0.738/0.000/0.738 | 0.541/0.513/0.595/0.431 | 0.500/0.536/0.500/0.571 | N/A/0.317/0.000/0.317 |

*(Full transductive per-site metrics are stored in `connectivity_v2_results.json`.)*

---

## 4. Study 2 Results (`N=564`, Primary-QC, 5-Site LOIO)

### 4.1 Pooled Metrics & 95% Paired Bootstrap CIs (`2,000` Resamples)

| Config | ROC-AUC (Mean ± Std) | AUC 95% CI (`frac(>0.5)`) | Bal Acc | Sens | Spec | `ΔAUC` vs. Stage A [95% CI] (`frac(>0)`) | `ΔBalAcc` vs. Stage A [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|
| `A_fisher_z_rf` | 0.5328 ± 0.0073 | [0.4874, 0.5803] (`0.926`) | 0.5303 ± 0.0094 | 0.7407 | 0.3198 | — | — |
| `B_tangent_rf` | 0.4678 ± 0.0039 | [0.4238, 0.5148] (`0.086`) | 0.5415 ± 0.0080 | 0.8162 | 0.2669 | -0.0659 [-0.1077, -0.0247] (`0.002`) | +0.0103 [-0.0267, +0.0481] |
| `C_tangent_combat_rf` | 0.4710 ± 0.0034 | [0.4267, 0.5173] (`0.118`) | 0.5194 ± 0.0166 | 0.7106 | 0.3281 | -0.0624 [-0.1022, -0.0204] (`0.002`) | -0.0117 [-0.0424, +0.0206] |
| `C_trans_tangent_combat_rf` *(transductive)* | 0.4961 ± 0.0079 | [0.4522, 0.5411] (`0.438`) | 0.5229 ± 0.0058 | 0.6845 | 0.3614 | -0.0375 [-0.0779, +0.0038] (`0.038`) | -0.0081 [-0.0401, +0.0258] |
| `D_tangent_l2_lr` | 0.5487 ± 0.0000 | [0.5008, 0.5969] (`0.977`) | 0.5265 ± 0.0000 | 0.4486 | 0.6044 | +0.0147 [-0.0401, +0.0675] (`0.729`) | -0.0043 [-0.0500, +0.0429] |
| `D_tangent_linear_svm` | 0.5049 ± 0.0000 | [0.4576, 0.5528] (`0.582`) | 0.5169 ± 0.0000 | 0.4856 | 0.5483 | -0.0292 [-0.0788, +0.0189] (`0.108`) | -0.0134 [-0.0585, +0.0328] |
| `D_tangent_elastic_net_lr` | 0.5214 ± 0.0160 | [0.4804, 0.5640] (`0.836`) | 0.5040 ± 0.0174 | 0.5926 | 0.4154 | -0.0123 [-0.0642, +0.0402] (`0.321`) | -0.0263 [-0.0680, +0.0142] |
| **`D_combat_l2_lr`** | **0.5612 ± 0.0000** | **[0.5148, 0.6104] (`0.996`)** | **0.5444 ± 0.0000** | 0.6091 | 0.4798 | **+0.0282 [-0.0274, +0.0824] (`0.846`)** | +0.0143 [-0.0328, +0.0633] |
| `D_combat_linear_svm` | 0.5021 ± 0.0000 | [0.4526, 0.5524] (`0.534`) | 0.5046 ± 0.0000 | 0.5761 | 0.4330 | -0.0314 [-0.0833, +0.0221] (`0.116`) | -0.0259 [-0.0694, +0.0187] |
| `D_combat_elastic_net_lr` | 0.4994 ± 0.0319 | [0.4574, 0.5407] (`0.490`) | 0.5224 ± 0.0176 | 0.5734 | 0.4714 | -0.0343 [-0.0839, +0.0165] (`0.090`) | -0.0082 [-0.0486, +0.0324] |
| `D_combat_trans_l2_lr` *(transductive)* | 0.5634 ± 0.0000 | [0.5164, 0.6124] (`0.996`) | 0.5648 ± 0.0000 | 0.5844 | 0.5452 | +0.0302 [-0.0263, +0.0847] (`0.858`) | +0.0342 [-0.0126, +0.0821] |
| `D_combat_trans_linear_svm` *(transductive)* | 0.5051 ± 0.0000 | [0.4578, 0.5552] (`0.579`) | 0.5100 ± 0.0000 | 0.5185 | 0.5016 | -0.0285 [-0.0811, +0.0241] (`0.142`) | -0.0203 [-0.0649, +0.0288] |
| `D_combat_trans_elastic_net_lr` *(transductive)* | 0.5035 ± 0.0275 | [0.4624, 0.5454] (`0.564`) | 0.5229 ± 0.0135 | 0.5391 | 0.5067 | -0.0304 [-0.0789, +0.0228] (`0.119`) | -0.0080 [-0.0485, +0.0327] |

### 4.2 Study 2 Per-Site Breakdown (`AUC / BalAcc / Sens / Spec`, Mean across Seeds)

| Config | `KKI` (79) | `NYU` (196) | `NeuroIMAGE` (42) | `OHSU` (58) | `Peking` (189) |
|---|---|---|---|---|---|
| `A_fisher_z_rf` | 0.513/0.467/0.298/0.636 | 0.560/0.549/0.781/0.316 | 0.567/0.511/0.193/0.829 | 0.593/0.541/0.547/0.535 | 0.607/0.500/1.000/0.000 |
| `B_tangent_rf` | 0.542/0.488/0.070/0.906 | 0.587/0.521/0.870/0.172 | 0.589/0.493/0.333/0.652 | 0.592/0.497/0.973/0.020 | 0.576/0.500/1.000/0.000 |
| `C_tangent_combat_rf` | 0.534/0.529/0.474/0.583 | 0.558/0.546/0.644/0.447 | 0.571/0.483/0.140/0.826 | 0.673/0.528/0.733/0.323 | 0.604/0.500/1.000/0.000 |
| `C_trans_tangent_combat_rf` | 0.486/0.476/0.140/0.811 | 0.565/0.529/0.644/0.414 | 0.579/0.502/0.193/0.812 | 0.660/0.513/0.693/0.333 | 0.609/0.500/1.000/0.000 |
| `D_tangent_l2_lr` | 0.440/0.430/0.526/0.333 | 0.541/0.528/0.419/0.637 | 0.602/0.585/0.474/0.696 | 0.616/0.614/0.440/0.788 | 0.576/0.558/0.467/0.649 |
| `D_tangent_linear_svm` | 0.418/0.477/0.737/0.217 | 0.546/0.538/0.438/0.637 | 0.625/0.558/0.421/0.696 | 0.613/0.590/0.240/0.939 | 0.567/0.548/0.587/0.509 |
| `D_tangent_elastic_net_lr` | 0.436/0.464/0.544/0.383 | 0.493/0.459/0.622/0.297 | 0.569/0.542/0.316/0.768 | 0.552/0.568/0.520/0.616 | 0.546/0.528/0.658/0.398 |
| `D_combat_l2_lr` | 0.468/0.459/0.684/0.233 | 0.540/0.543/0.581/0.505 | 0.659/0.603/0.684/0.522 | 0.625/0.562/0.760/0.364 | 0.599/0.587/0.560/0.614 |
| `D_combat_linear_svm` | 0.442/0.482/0.632/0.333 | 0.510/0.497/0.400/0.593 | 0.764/0.673/0.737/0.609 | 0.602/0.623/0.640/0.606 | 0.560/0.509/0.747/0.272 |
| `D_combat_elastic_net_lr` | 0.455/0.455/0.526/0.383 | 0.505/0.525/0.632/0.418 | 0.500/0.500/0.333/0.667 | 0.577/0.562/0.760/0.364 | 0.532/0.527/0.502/0.553 |
| `D_combat_trans_l2_lr` | 0.453/0.523/0.579/0.467 | 0.546/0.567/0.562/0.571 | 0.641/0.603/0.684/0.522 | 0.630/0.618/0.720/0.515 | 0.604/0.563/0.547/0.579 |
| `D_combat_trans_linear_svm` | 0.429/0.455/0.526/0.383 | 0.509/0.502/0.333/0.670 | 0.762/0.752/0.895/0.609 | 0.593/0.633/0.600/0.667 | 0.560/0.506/0.653/0.360 |
| `D_combat_trans_elastic_net_lr` | 0.447/0.460/0.386/0.533 | 0.508/0.511/0.575/0.447 | 0.500/0.500/0.333/0.667 | 0.575/0.567/0.760/0.374 | 0.532/0.527/0.507/0.547 |

---

## 5. Conclusions

1. **Study 1 (`N=133`, excl. `Peking_2`):** None of Tangent Space, ComBat, or Stage D regularized linear models outperformed Stage A (`A_fisher_z_rf`, `AUC = 0.5527 ± 0.0033`). Tangent + RF dropped sharply (`0.4135`, `ΔAUC = -0.1396 [-0.2298, -0.0536]`).
2. **Study 2 (`N=564`):** `L2 Logistic Regression` on Tangent + ComBat (`D_combat_l2_lr`, `AUC = 0.5612`, 95% CI `[0.5148, 0.6104]`) was the highest non-transductive configuration, and `D_combat_trans_l2_lr` (`0.5634`) was similar, **but both paired bootstrap 95% CIs vs. Stage A (`0.5328`) still span zero** (`ΔAUC = +0.0282 [-0.0274, +0.0824]` and `+0.0302 [-0.0263, +0.0847]`).
3. **Multiple-testing caveat:** Across 26 total evaluated configurations, no method demonstrated a statistically reliable improvement over Stage A (`Balanced RF` on Fisher-$z$ features), and `KKI` remained below chance (`AUC = 0.418–0.468`) even with ComBat + L2-LR.

---

## 6. Reproduction Command

```bash
/Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/connectivity_v2/run_connectivity_v2.py
```
