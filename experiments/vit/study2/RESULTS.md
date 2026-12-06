# Exploratory Study 2 (Athena, $N=564$) LOIO Comparison: `Balanced RF` vs. `ViT-S/16`

> [!WARNING]
> **EXPLORATORY ONLY — NOT EXTERNAL OR CONFIRMATORY VALIDATION**  
> All **564** subjects in this analysis—including all **196 NYU** subjects—were previously used in Study 2 confirmatory (`study2-dev-results`, `study2-sealed-results`) and Study 2b exploratory (`exploratory-frozen`, `rehearsal_hybrid_results.json`) runs. In addition, `132` of these subjects overlapped Study 1 (`C-PAC`). This experiment is strictly exploratory.

**Branch:** `exp/vit` (isolated in `experiments/vit/study2/`; zero existing files modified; not merged with Study 1)  
**Hardware:** Apple M2 (`arm64`, 8 CPU cores, 8 GB RAM, PyTorch `MPS`)  
**Seeds:** `42, 100, 2026`

---

## 1. Data Verification & Input Specification

- **Cohort:** `564` primary-QC Athena subjects (`368` dev + `196` NYU) from `NeuroADHD/data/athena/features/exploratory_label_free_cache.npz` (`exclude_primary_050 == 0`), joined to `adhd200_preprocessed_phenotypics.tsv`.
- **Verification checks (all passed):**
  - `564` unique normalized subject IDs (`1` `rest_1` scan per subject).
  - Class balance: **`321` TDC / `243` ADHD** → **Majority-class accuracy = `0.5691` (`56.91%`)**.
  - Sites (`5`-fold LOIO): `KKI (79: 60 TDC, 19 ADHD)`, `NeuroIMAGE (42: 23 TDC, 19 ADHD)`, `OHSU (58: 33 TDC, 25 ADHD)`, `Peking (189: 114 TDC, 75 ADHD; Peking 1–3 combined)`, `NYU (196: 91 TDC, 105 ADHD)`.
  - Atlas & ROI order: exact `190` populated CC200 ROIs (`Mean_1`..`Mean_200`, matching `dev_valid_roi_set.json`, `0` zero-variance ROIs) → `17,955` finite Fisher-$z$ edges.
- **Inputs & Fixed Settings (chosen strictly inside each training fold; no tuning on test folds):**
  - **`ViT-S/16` (`vit_small_patch16_224`):** `190×190` symmetric Fisher-$z$ matrix standardized edge-wise on training data only, zero-padded by `17` px per side to `224×224`, 3 signed channels `(raw z, max(0, z), max(0, -z))`. Phase A: `10` epochs head-only (`lr=1e-3`); Phase B: up to `22` epochs fine-tuning (`lr=2e-5`, 3-epoch warmup + cosine decay, patience `8` on inner 15% train-only val AUC, threshold `τ` maximizing inner val BalAcc).
  - **`Balanced RF`:** Same `17,955` edges → `SimpleImputer(median) → VarianceThreshold(1e-6) → StandardScaler → SelectKBest(f_classif, k=1000) → RandomForestClassifier(500 trees, balanced_subsample)`, with 3-fold inner CV inside each training fold to choose `τ`.

---

## 2. Pooled 5-Site LOIO Results (`N=564`, Per-Seed Mean ± Std across 3 Seeds)

| Model | ROC-AUC | Bal Acc | Accuracy | Majority-Class Acc | Sensitivity (ADHD) | Specificity (TDC) | Precision | F1 | Params | Size | Total 5-Fold Train | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`balanced_rf`** | **0.5328 ± 0.0073** | **0.5564 ± 0.0226** | **0.5609 ± 0.0225** | 0.5691 | 0.5240 ± 0.0234 | **0.5888 ± 0.0218** | **0.4911 ± 0.0243** | **0.5070 ± 0.0239** | — | 1.13 MB | **31.8 ± 1.1 s** | **0.29 ms** |
| **`vit_s16`** | 0.4800 ± 0.0530 | 0.4735 ± 0.0116 | 0.4551 ± 0.0416 | 0.5691 | **0.6063 ± 0.2155** | 0.3406 ± 0.2355 | 0.4105 ± 0.0038 | 0.4778 ± 0.0826 | 21,666,049 | 82.65 MB | 991.9 ± 178.1 s | 8.13 ms |

### Pooled Confusion Matrices (`N=564`: `321` TDC, `243` ADHD)
- **`balanced_rf`:** `seed=42` (`TN=181, FP=140, FN=122, TP=121`), `seed=100` (`TN=192, FP=129, FN=114, TP=129`), `seed=2026` (`TN=194, FP=127, FN=111, TP=132`).
- **`vit_s16`:** `seed=42` (`TN=75, FP=246, FN=69, TP=174`), `seed=100` (`TN=57, FP=264, FN=62, TP=181`), `seed=2026` (`TN=196, FP=125, FN=156, TP=87`).

---

## 3. Per-Site LOIO Breakdown (Mean ± Std across 3 Seeds)

| Site (`n`, TDC/ADHD) | Model | ROC-AUC | Bal Acc | Accuracy | Sensitivity | Specificity | F1 | Seed CMs (`TN/FP/FN/TP`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `KKI` (`79`: 60/19) | `balanced_rf` | 0.5361 ± 0.0361 | 0.5066 ± 0.0390 | 0.4599 ± 0.1142 | 0.5965 | 0.4167 | 0.3302 | `11/49/3/16`, `40/20/14/5`, `24/36/6/13` |
| `KKI` (`79`: 60/19) | `vit_s16` | 0.4675 ± 0.0211 | 0.4753 ± 0.0324 | 0.3122 ± 0.0720 | 0.7895 | 0.1611 | 0.3503 | `6/54/2/17`, `2/58/1/18`, `21/39/9/10` |
| `NYU` (`196`: 91/105) | `balanced_rf` | 0.5603 ± 0.0057 | 0.5578 ± 0.0195 | 0.5544 ± 0.0193 | 0.5111 | 0.6044 | 0.5490 | `62/29/61/44`, `46/45/44/61`, `57/34/49/56` |
| `NYU` (`196`: 91/105) | `vit_s16` | 0.5033 ± 0.0222 | 0.4924 ± 0.0216 | 0.5017 ± 0.0164 | 0.6222 | 0.3626 | 0.5669 | `16/75/25/80`, `35/56/38/67`, `48/43/56/49` |
| `NeuroIMAGE` (`42`: 23/19) | `balanced_rf` | 0.5667 ± 0.0126 | 0.5984 ± 0.0189 | 0.5952 ± 0.0238 | 0.6316 | 0.5652 | 0.5831 | `15/8/9/10`, `10/13/5/14`, `14/9/7/12` |
| `NeuroIMAGE` (`42`: 23/19) | `vit_s16` | 0.3509 ± 0.0156 | 0.4211 ± 0.0504 | 0.4444 ± 0.0687 | 0.1754 | 0.6667 | 0.1842 | `22/1/19/0`, `10/13/12/7`, `14/9/16/3` |
| `OHSU` (`58`: 33/25) | `balanced_rf` | 0.5929 ± 0.0096 | 0.5925 ± 0.0049 | 0.5805 ± 0.0100 | 0.6800 | 0.5051 | 0.5816 | `14/19/6/19`, `17/16/8/17`, `19/14/10/15` |
| `OHSU` (`58`: 33/25) | `vit_s16` | 0.5616 ± 0.0302 | 0.5230 ± 0.0399 | 0.4885 ± 0.0995 | 0.7733 | 0.2727 | 0.5384 | `0/33/0/25`, `0/33/0/25`, `27/6/17/8` |
| `Peking` (`189`: 114/75) | `balanced_rf` | 0.6073 ± 0.0101 | 0.5702 ± 0.0179 | 0.5961 ± 0.0153 | 0.4444 | 0.6959 | 0.4660 | `79/35/43/32`, `79/35/43/32`, `80/34/39/36` |
| `Peking` (`189`: 114/75) | `vit_s16` | 0.4834 ± 0.0362 | 0.4812 ± 0.0101 | 0.4586 ± 0.0785 | 0.5911 | 0.3713 | 0.4351 | `31/83/23/52`, `10/104/11/64`, `86/28/58/17` |

---

## 4. 95% Stratified Bootstrap CIs & Paired Comparison (`ViT-S/16 − Balanced RF`, 2,000 Resamples)

*(Note: `frac(·)` denotes the fraction of 2,000 bootstrap resamples satisfying the inequality, not a two-sided p-value.)*

| Aggregation | `balanced_rf` AUC [95% CI] vs 0.50 | `vit_s16` AUC [95% CI] vs 0.50 | Paired `ΔROC-AUC` (`ViT − RF`) [95% CI] | Paired `ΔBalAcc` (`ViT − RF`) [95% CI] |
|---|---|---|---|---|
| **Per-seed mean** (fold `τ`) | `[0.4874, 0.5803]` (`frac(>0.5)=0.926`) | `[0.4402, 0.5174]` (`frac(>0.5)=0.142`) | **-0.0546 `[-0.1141, +0.0039]`** (`frac(>0)=0.035`) | **-0.0837 `[-0.1264, -0.0432]`** (`frac(>0)=0.0005`) |
| **3-seed prob ensemble** (`τ_rf=0.425`, `τ_vit=0.500`) | `0.5346 [0.4887, 0.5833]` (`frac(>0.5)=0.932`) | `0.4925 [0.4447, 0.5385]` (`frac(>0.5)=0.362`) | **-0.0438 `[-0.1117, +0.0239]`** (`frac(>0)=0.095`) | **-0.0150 `[-0.0721, +0.0404]`** (`frac(>0)=0.300`) |

---

## 5. Interpretation

1. **Neither model beats chance reliably on `N=564`:** Both `Balanced RF` (`0.5328 ± 0.0073`, 95% CI `[0.4874, 0.5803]`) and `ViT-S/16` (`0.4800 ± 0.0530`, 95% CI `[0.4402, 0.5174]`) have ROC-AUC CIs spanning `0.50`, and neither beats the `56.91%` majority-class accuracy baseline (`56.09%` and `45.51%`).
2. **`ViT-S/16` underperforms `Balanced RF` on Study 2:** On a per-seed basis, `ViT-S/16` is significantly worse in Balanced Accuracy (`ΔBalAcc = -0.0837 [-0.1264, -0.0432]`) and borderline worse in ROC-AUC (`ΔAUC = -0.0546 [-0.1141, +0.0039]`), while taking **~31× longer** to train (`991.9s` vs `31.8s`). This confirms that the apparent slight LOIO AUC advantage of `ViT-S/16` on the smaller Study 1 C-PAC sample (`N=133`) does not replicate on the larger `N=564` Athena cohort.

---

## 6. Reproduction Command

```bash
HF_HUB_DISABLE_XET=1 /Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/study2/run_study2_vit.py
```
