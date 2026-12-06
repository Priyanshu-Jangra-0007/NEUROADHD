# Vision Transformer (ViT) Experiment Results — Study 1 ADHD vs. Typical Control

**Branch:** `exp/vit` (isolated in `experiments/vit/`; no existing code, configs, weights, or data modified)  
**Hardware:** Apple M2 (`arm64`, 8 CPU cores, 8 GB RAM, PyTorch `MPS`)  
**Environment:** `experiments/vit/.venv` (`Python 3.11.15`, `torch 2.15.0`, `timm 1.0.31`, `scikit-learn 1.9.1`, `numpy 2.4.6`, `scipy 1.17.1`)  
**Seeds:** `42, 100, 2026` (3 seeds for all LOIO CV and final test runs)

---

## 1. Executive Summary & Recommendation

**Recommendation: Investigate further (do NOT adopt over `Balanced RF`).**

1. **No statistically significant improvement over `Balanced RF`:** On the `Peking_2` test set (`N=20`), the frozen `ViT-S/16` achieved higher mean ranking (`ROC-AUC = 0.6767 ± 0.0643` per-seed mean vs. `0.6167 ± 0.0493` for refitted `Balanced RF`, and `0.5600` for the original locked `Balanced RF`), **but the 3-seed probability ensemble paired bootstrap difference is completely within uncertainty**: `ΔROC-AUC = +0.0671` (**95% CI `[-0.1403, +0.2900]`**, `frac(Δ > 0) = 0.730`) and `ΔBalanced Accuracy = -0.0022` (**95% CI `[-0.2000, +0.2000]`**, `frac(Δ > 0) = 0.419`). On 7-fold LOIO CV (`N=133`), the **per-seed mean** paired comparison vs. `Balanced RF` also spans zero for both metrics (`ΔROC-AUC = +0.0598`, 95% CI `[-0.0114, +0.1323]`; `ΔBalanced Accuracy = +0.0191`, 95% CI `[-0.0423, +0.0805]`), and even the 3-seed ensemble `ΔROC-AUC` 95% CI touches zero (`+0.0733`, 95% CI `[-0.00001, +0.1465]`).
2. **Severe cross-site threshold instability:** While `ViT-S/16` ranks subjects reasonably well (`AUC = 0.680` ensemble on `Peking_2`), the frozen LOIO threshold (`τ = 0.4250`) failed to calibrate across sites on `Peking_2`: `seed=42` (`Sens=0.80, Spec=0.10`), `seed=100` (`Sens=0.80, Spec=0.00`), and `seed=2026` (`Sens=0.30, Spec=1.00`), yielding `Balanced Accuracy = 0.5000 ± 0.1323` vs. `0.5833 ± 0.0577` for refitted `Balanced RF` and `0.6000` for the locked `Balanced RF`.
3. **Compute & footprint cost:** `ViT-S/16` (`21,666,049` params, `82.65 MB`) is **~73× larger** on disk, **~100× slower** to train (`335.2s` vs. `3.15s` across 7 LOIO folds), and **~10–30× slower** at inference (`8.71–10.47 ms/subj` vs. `0.33–0.86 ms/subj`) than `Balanced RF` (`1.13 MB`).
4. **Test-set reuse caveat:** **`Peking_2` (`N=20`) was already used as the final test set for the baseline models (`final_locked`), so it is not completely untouched for this project.**

---

## 2. Dataset, Input Encoding & Protocol

- **Development pool (`N=133`, 7 sites):** `93` Typical Control / `40` ADHD across `KKI (24)`, `NYU (6)`, `NeuroIMAGE (19)`, `OHSU (14, Control-only)`, `Peking_1 (38)`, `Peking_3 (11)`, `Pittsburgh (21, Control-only)`.
- **Final test site (`N=20`):** `Peking_2` (`10` Control / `10` ADHD).
- **2D ViT input (`224×224×3`):** Upper-triangular `19,900` Fisher-z connectivity features reconstructed to symmetric `200×200` matrices, edge-wise standardized (`mean/std` fitted **strictly on training data**), zero-padded by `12` px on each side to `224×224` (**no bilinear resizing**), and encoded as 3 channels: `(raw z, max(0, z), max(0, -z))`.
- **ROI-Token Transformer (from scratch):** `200` tokens (one per ROI, `200` features/token), `2` Transformer encoder layers (`d_model=64`, `nhead=4`, `dim_feedforward=128`, `dropout=0.45`), mean-pooled linear head (`92,929` params, `0.35 MB`).
- **Pretrained ViTs (`timm`):** Two-phase training with `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`: (A) `10` epochs head-only (`AdamW`, `lr=1e-3`), then (B) full fine-tuning (`AdamW`, `lr=2e-5`, `weight_decay=5e-2`, 3-epoch linear warmup + 22-epoch cosine decay, early stopping patience `8` on inner train-only validation split).
- **`Swin-T` note:** `swin_tiny_patch4_window7_224` hung indefinitely on Apple M2 `MPS` due to shifted-window `roll` / relative-position-bias ops. On `CPU`, 1 fold took `181.41s` (`27.5M` params, `105.0 MB`, `21.38 ms/subj`), projecting `~63.5 min` for `swin_t` alone and `~90–95 min` total (> 1 hour budget). With user approval, `swin_t` was excluded from the full 3-seed LOIO sweep.

---

## 3. Baseline Re-Evaluation (Existing Saved Models, Read-Only)

Re-evaluated directly from `NeuroADHD_ModelBenchmark/runs/full_benchmark_01` (`NeuroIMAGE` val, `N=19`: `9` Ctrl / `10` ADHD) and `results/final_locked` (`Peking_2` test, `N=20`: `10` Ctrl / `10` ADHD):

| Existing Model | Eval Split | ROC-AUC | Bal Acc | Accuracy | Sensitivity (ADHD) | Specificity (Ctrl) | Precision | F1 | Size | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_benchmark_01/extra_trees` | Val (`N=19`) | 0.6889 | 0.4944 | 0.4737 | 0.1000 | 0.8889 | 0.5000 | 0.1667 | 1.07 MB | 0.223 ms |
| `full_benchmark_01/linear_svm` | Val (`N=19`) | 0.6889 | 0.4444 | 0.4211 | 0.0000 | 0.8889 | 0.0000 | 0.0000 | 55.3 KB | 0.007 ms |
| `full_benchmark_01/logistic_regression` | Val (`N=19`) | 0.6889 | 0.4444 | 0.4211 | 0.0000 | 0.8889 | 0.0000 | 0.0000 | 1.6 KB | 0.006 ms |
| `full_benchmark_01/random_forest` | Val (`N=19`) | 0.7333 | 0.4389 | 0.4211 | 0.1000 | 0.7778 | 0.3333 | 0.1538 | 206.3 KB | 0.108 ms |
| `full_benchmark_01/rbf_svm` | Val (`N=19`) | 0.6889 | 0.5000 | 0.4737 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 57.7 KB | 0.008 ms |
| `full_benchmark_01/xgboost` | Val (`N=19`) | 0.7111 | 0.5000 | 0.4737 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 62.3 KB | 0.012 ms |
| **`final_locked/balanced_rf`** | **Test (`N=20`)** | **0.5600** | **0.6000** | **0.6000** | **0.6000** | **0.6000** | **0.6000** | **0.6000** | **1.13 MB** | **0.054 ms** |

*(Note: All `full_benchmark_01` models predicted almost every validation subject as Typical Control, with `Sensitivity = 0.00–0.10`.)*

---

## 4. 7-Fold Leave-One-Site-Out (LOIO) CV Results (`N=133`, 3 Seeds)

### 4.1 Pooled OOF Performance (Mean ± Std across seeds `42, 100, 2026`)

| Model | ROC-AUC (Primary) | Bal Acc (Secondary) | Accuracy | Sensitivity | Specificity | Precision | F1 | Params | Size | Total 7-Fold Train | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `balanced_rf` | 0.5715 ± 0.0208 | 0.5600 ± 0.0224 | 0.5840 ± 0.0189 | 0.5000 ± 0.0661 | 0.6201 ± 0.0407 | 0.3612 ± 0.0196 | 0.4186 ± 0.0322 | — | 1.13 MB | 3.15 ± 0.06 s | 0.33 ± 0.00 ms |
| `roi_token_transformer` | 0.5349 ± 0.0050 | 0.5374 ± 0.0490 | 0.5689 ± 0.0386 | 0.4583 ± 0.1258 | 0.6165 ± 0.0700 | 0.3369 ± 0.0458 | 0.3860 ± 0.0743 | 92,929 | 0.35 MB | 29.00 ± 2.75 s | 3.84 ± 4.97 ms |
| **`vit_s16` (`vit_small_patch16_224`)** | **0.6314 ± 0.0392** | **0.5797 ± 0.0241** | **0.6115 ± 0.0682** | **0.5000 ± 0.1392** | **0.6595 ± 0.1526** | **0.3972 ± 0.0433** | **0.4322 ± 0.0433** | 21,666,049 | 82.65 MB | 335.22 ± 23.19 s | 10.47 ± 0.50 ms |
| `deit_s` (`deit_small_patch16_224`) | 0.5814 ± 0.0650 | 0.5803 ± 0.0505 | 0.6090 ± 0.0199 | 0.5083 ± 0.1377 | 0.6523 ± 0.0435 | 0.3820 ± 0.0426 | 0.4341 ± 0.0765 | 21,666,049 | 82.65 MB | 372.13 ± 35.56 s | 11.55 ± 0.95 ms |

**Selection & Freezing before Test:** `vit_s16` achieved the highest pooled LOIO `ROC-AUC` (`0.6314 ± 0.0392`) and matched `deit_s` on `Balanced Accuracy` (`0.5797 ± 0.0241` vs. `0.5803 ± 0.0505`) with half the seed variance. Its median LOIO hyperparameters were frozen prior to test evaluation: **`head_epochs = 10`**, **`ft_epochs = 7`** (on the 22-epoch cosine schedule), and **`τ = 0.4250`** (for `balanced_rf` refit, **`τ = 0.4750`**).

### 4.2 Per-Site LOIO Breakdown (Mean across 3 seeds)

> **Site caveats:** `OHSU` (`n=14`) and `Pittsburgh` (`n=21`) contain **Typical Control subjects only** (single-class sites; `ROC-AUC` is undefined and `Sensitivity = 0.000` by definition). `NYU` (`n=6`) and `Peking_3` (`n=11`) are very small sites with high variance.

| Site (`n`) | `balanced_rf` AUC / BalAcc | `roi_token` AUC / BalAcc | `vit_s16` AUC / BalAcc | `deit_s` AUC / BalAcc |
|---|---:|---:|---:|---:|
| `KKI` (`24`) | 0.542 / 0.531 | 0.599 / 0.625 | 0.557 / 0.469 | 0.495 / 0.490 |
| `NYU` (`6`, small) | 0.750 / 0.750 | 0.708 / 0.708 | 0.792 / 0.708 | 0.708 / 0.667 |
| `NeuroIMAGE` (`19`) | 0.656 / 0.669 | 0.585 / 0.541 | 0.500 / 0.526 | 0.600 / 0.498 |
| `OHSU` (`14`, Ctrl-only) | N/A / 0.310 | N/A / 0.619 | N/A / 0.857 | N/A / 0.786 |
| `Peking_1` (`38`) | 0.684 / 0.590 | 0.589 / 0.530 | 0.698 / 0.639 | 0.687 / 0.566 |
| `Peking_3` (`11`, small) | 0.774 / 0.655 | 0.571 / 0.583 | 0.702 / 0.643 | 0.667 / 0.667 |
| `Pittsburgh` (`21`, Ctrl-only) | N/A / 0.540 | N/A / 0.397 | N/A / 0.508 | N/A / 0.587 |

### 4.3 LOIO Pooled Confusion Matrices (`N=133`: `93` Ctrl, `40` ADHD)

- `balanced_rf`: `seed=42` (`TN=55, FP=38, FN=17, TP=23`), `seed=100` (`TN=56, FP=37, FN=21, TP=19`), `seed=2026` (`TN=62, FP=31, FN=22, TP=18`)
- `roi_token_transformer`: `seed=42` (`TN=57, FP=36, FN=17, TP=23`), `seed=100` (`TN=51, FP=42, FN=21, TP=19`), `seed=2026` (`TN=64, FP=29, FN=27, TP=13`)
- `vit_s16`: `seed=42` (`TN=46, FP=47, FN=15, TP=25`), `seed=100` (`TN=64, FP=29, FN=19, TP=21`), `seed=2026` (`TN=74, FP=19, FN=26, TP=14`)
- `deit_s`: `seed=42` (`TN=56, FP=37, FN=14, TP=26`), `seed=100` (`TN=63, FP=30, FN=25, TP=15`), `seed=2026` (`TN=63, FP=30, FN=20, TP=20`)

---

## 5. Final One-Shot Test Evaluation on `Peking_2` (`N=20`: `10` Ctrl / `10` ADHD)

> **Important Caveat:** `Peking_2` (`N=20`) was previously used as the final test set for the baseline models (`final_locked`), so it is **not completely untouched** for this project.

### 5.1 Test Set Metrics (133-Subject Refit, 3 Seeds)

| Model | ROC-AUC | Bal Acc | Accuracy | Sensitivity (ADHD) | Specificity (Ctrl) | Precision | F1 | Train Time | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `final_locked/balanced_rf` (114-subj fit, `τ=0.50`) | 0.5600 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | 0.6000 | — | 0.054 ms |
| `balanced_rf` (133-subj refit, `τ=0.475`, 3 seeds) | 0.6167 ± 0.0493 | 0.5833 ± 0.0577 | 0.5833 ± 0.0577 | 0.2333 ± 0.0577 | 0.9333 ± 0.0577 | 0.7778 ± 0.1925 | 0.3590 ± 0.0888 | 0.70 ± 0.05 s | 0.86 ± 0.09 ms |
| `balanced_rf` (3-seed prob ensemble) | 0.6100 | 0.5500 | 0.5500 | 0.2000 | 0.9000 | 0.6667 | 0.3077 | — | — |
| `vit_s16` (133-subj refit, `τ=0.425`, 3 seeds) | 0.6767 ± 0.0643 | 0.5000 ± 0.1323 | 0.5000 ± 0.1323 | 0.6333 ± 0.2887 | 0.3667 ± 0.5508 | 0.6383 ± 0.3135 | 0.5419 ± 0.0704 | 31.49 ± 0.90 s | 8.71 ± 0.73 ms |
| `vit_s16` (3-seed prob ensemble) | 0.6800 | 0.5500 | 0.5500 | 0.8000 | 0.3000 | 0.5333 | 0.6400 | — | — |

### 5.2 Per-Seed Test Confusion Matrices (`Peking_2`, `N=20`)

- **`vit_s16` (`τ=0.425`):**
  - `seed=42`: `TN=1, FP=9, FN=2, TP=8` (`AUC=0.6300, BalAcc=0.4500`)
  - `seed=100`: `TN=0, FP=10, FN=2, TP=8` (`AUC=0.6500, BalAcc=0.4000`)
  - `seed=2026`: `TN=10, FP=0, FN=7, TP=3` (`AUC=0.7500, BalAcc=0.6500`)
  - 3-seed ensemble: `TN=3, FP=7, FN=2, TP=8`
- **`balanced_rf` (`τ=0.475`):**
  - `seed=42`: `TN=9, FP=1, FN=8, TP=2` (`AUC=0.6400, BalAcc=0.5500`)
  - `seed=100`: `TN=10, FP=0, FN=7, TP=3` (`AUC=0.6500, BalAcc=0.6500`)
  - `seed=2026`: `TN=9, FP=1, FN=8, TP=2` (`AUC=0.5600, BalAcc=0.5500`)
  - 3-seed ensemble: `TN=9, FP=1, FN=8, TP=2`

---

## 6. 95% Stratified Bootstrap Confidence Intervals & Paired Comparison (2,000 Resamples)

> **Definitions:**
> - **Per-seed mean vs. 3-seed probability ensemble:** Section 4.1 reports **per-seed means** (each seed evaluated with its own fold-tuned thresholds `fold_taus`). The ensemble rows below average the 3 seeds' predicted probabilities (`mean(p_42, p_100, p_2026)`) first and apply a single global `median_tau`. On LOIO (`N=133`), this explains why the per-seed mean BalAcc difference is `+0.0197` (`0.5797 - 0.5600`, paired bootstrap `+0.0191`), whereas the 3-seed ensemble difference is `+0.1016` (`0.6582` at `τ=0.425` minus `0.5566` at `τ=0.475`, bootstrap mean `+0.1028`): replacing noisy per-fold thresholds with `τ=0.425` lifts single-seed `vit_s16` BalAcc from `0.5797` to `0.6045`, and 3-seed probability averaging lifts it further to `0.6582` while `balanced_rf` stays at `0.5566`.
> - **`frac(Δ > 0)`:** Fraction of 2,000 bootstrap resamples where the paired difference exceeds 0 (a one-sided bootstrap proportion, **not** a two-sided p-value).

| Evaluation (Aggregation) | Model | ROC-AUC [95% CI] | Bal Acc [95% CI] | Paired `ΔROC-AUC` vs. `balanced_rf` [95% CI] | Paired `ΔBalAcc` vs. `balanced_rf` [95% CI] |
|---|---|---:|---:|---:|---:|
| LOIO (`N=133`, **per-seed mean**, fold `τ`) | `vit_s16` vs `balanced_rf` | — | — | +0.0598 [-0.0114, +0.1323] (`frac(Δ>0)=0.954`) | +0.0191 [-0.0423, +0.0805] (`frac(Δ>0)=0.725`) |
| LOIO (`N=133`, **3-seed ensemble**, `τ=0.475`) | `balanced_rf` | [0.4645, 0.6731] | [0.4655, 0.6406] | — | — |
| LOIO (`N=133`, **3-seed ensemble**, `τ=0.450`) | `roi_token_transformer` | [0.4344, 0.6492] | [0.4418, 0.6278] | -0.0289 [-0.1040, +0.0403] (`frac(Δ>0)=0.213`) | -0.0187 [-0.0985, +0.0606] (`frac(Δ>0)=0.318`) |
| LOIO (`N=133`, **3-seed ensemble**, `τ=0.375`) | `deit_s` | [0.4879, 0.7032] | [0.4703, 0.6472] | +0.0251 [-0.0702, +0.1151] (`frac(Δ>0)=0.697`) | +0.0090 [-0.0952, +0.1103] (`frac(Δ>0)=0.567`) |
| LOIO (`N=133`, **3-seed ensemble**, `τ=0.425`) | `vit_s16` | [0.5401, 0.7433] | [0.5706, 0.7387] | +0.0733 [-0.00001, +0.1465] (`frac(Δ>0)=0.975`) | +0.1028 [+0.0049, +0.1964] (`frac(Δ>0)=0.980`) |
| **Test (`N=20`, 3-seed ensemble, `τ=0.425` vs `0.475`)** | **`vit_s16` vs `balanced_rf`** | **[0.4200, 0.9200]** | **[0.3500, 0.7500]** | **+0.0671 [-0.1403, +0.2900] (`frac(Δ>0)=0.730`)** | **-0.0022 [-0.2000, +0.2000] (`frac(Δ>0)=0.419`)** |

Because the `Peking_2` paired 95% CIs span zero widely for both `ROC-AUC` (`[-0.1403, +0.2900]`) and `Balanced Accuracy` (`[-0.2000, +0.2000]`), and the LOIO **per-seed mean** paired 95% CIs also span zero for both `ROC-AUC` (`[-0.0114, +0.1323]`) and `Balanced Accuracy` (`[-0.0423, +0.0805]`), **no reliable improvement over `Balanced RF` is demonstrated.**

---

## 7. Reproduction Commands

```bash
# 1. Re-evaluate existing baseline models (read-only)
/Users/apple/Documents/Codex/2026-09-29/down/NeuroADHD/.venv/bin/python \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/re_eval_baseline.py

# 2. Run 7-fold LOIO CV across 3 seeds (42, 100, 2026)
HF_HUB_DISABLE_XET=1 /Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/run_loio.py \
  --archs balanced_rf roi_token_transformer vit_s16 deit_s

# 3. Refit frozen ViT-S/16 and Balanced RF on 133 dev subjects, evaluate once on Peking_2, and compute bootstrap CIs
HF_HUB_DISABLE_XET=1 /Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/run_final_test.py
```
