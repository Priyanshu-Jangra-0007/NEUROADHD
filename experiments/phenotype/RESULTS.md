# Exploratory Phenotype vs. fMRI vs. 50/50 Probability Average (`experiments/phenotype/`)

> [!WARNING]
> **EXPLORATORY ONLY**  
> All **564** Study 2 subjects (including **196 NYU**) and all **133** Study 1 subjects were previously used in earlier analyses. No existing files were modified.

**Directory:** `experiments/phenotype/`  
**Seeds:** `42, 100, 2026` (`fMRI` Balanced RF & `50/50 Combined`; `Phenotype L2 LR C=1.0` is deterministic)  
**Features:** Strictly **`age`**, **`sex`**, and **`handedness`** only (zero diagnosis-related scores used).

---

## 1. Phenotype Coding & Missingness Audit (Per Site)

Inspected from `NeuroADHD/data/athena/phenotypes/adhd200_preprocessed_phenotypics.tsv` (`-999` = missing sentinel):

- **Age & Gender (`0` / `1`):** **0 missing** across all sites in both Study 1 (`N=133`) and Study 2 (`N=564`).
- **Handedness coding heterogeneity & missingness:**
  - **Study 1 (`N=133`, excl. `Peking_2`):** `KKI (24)` `{0, 1}` (0 miss); `NYU (6)` continuous Edinburgh Handedness Inventory (EHI) `[0.43..1.00]` (**1 missing** `-999`); `NeuroIMAGE (19)` `{0, 1}` (0 miss); `OHSU (14)` `{1}` (0 miss); `Peking_1 (38)` `{1}` (0 miss); `Peking_3 (11)` `{1}` (0 miss); `Pittsburgh (21)` `{0, 1}` (0 miss).
  - **Study 2 (`N=564`):** `KKI (79)` `{0, 1, 2}` (0 miss); `NYU (196)` continuous EHI `[-0.11..1.00]` (**5 missing** `-999`); `NeuroIMAGE (42)` `{0, 1, 3}` (0 miss); `OHSU (58)` `{1}` (0 miss); `Peking (189)` `{0, 1}` (0 miss).
- **Harmonization & In-Fold Preprocessing:** `-999` converted to `NaN`; categorical ambidextrous codes `{2, 3}` mapped to `0.5`, negative EHI clipped to `0.0`, and `[0, 1]` preserved (`0`=left, `1`=right, `0.5`/continuous intermediate). `SimpleImputer(strategy="median")` + `StandardScaler()` fitted **strictly within each training fold**.
- **Thresholds:** Chosen strictly via **site-grouped inner CV (`LeaveOneGroupOut`)** within each outer training fold for all three models.

---

## 2. Study 1 Results (`N=133`, Excluding `Peking_2`, 7-Site LOIO)

### 2.1 Pooled Metrics (`mean ± std` across 3 seeds)

| Model | ROC-AUC [95% CI] (`frac(>0.5)`) | Bal Acc | Accuracy | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **(1) Phenotype (`L2 LR, C=1`)** | 0.5075 ± 0.0000 [0.3926, 0.6229] (`0.547`) | 0.5136 ± 0.0000 | 0.5489 | 0.4250 | 0.6022 | 0.3617 |
| **(2) fMRI (`Balanced RF`)** | **0.5601 ± 0.0031** [0.4565, 0.6570] (`0.883`) | **0.5147 ± 0.0179** | 0.5338 | 0.4667 | 0.5627 | 0.3748 |
| **(3) 50/50 Combined** | 0.5478 ± 0.0069 [0.4420, 0.6508] (`0.808`) | 0.4426 ± 0.0429 | 0.4662 | 0.3833 | 0.5018 | 0.2985 |

- **Paired Bootstrap (`50/50 Combined − Single Model`, 2,000 resamples):**
  - `Combined − Phenotype`: `ΔROC-AUC = +0.0401` **`[-0.0621, +0.1438]`** (`frac(>0)=0.780`), `ΔBalAcc = -0.0711` `[-0.1556, +0.0053]` (`frac(>0)=0.036`).
  - `Combined − fMRI`: `ΔROC-AUC = -0.0128` **`[-0.0766, +0.0545]`** (`frac(>0)=0.350`), `ΔBalAcc = -0.0721` `[-0.1437, +0.0065]` (`frac(>0)=0.037`).
- **Pooled CMs (`TN/FP/FN/TP`):** Phenotype `56/37/23/17`; fMRI `55/38/24/16`, `52/41/21/19`, `50/43/19/21`; Combined `44/49/20/20`, `47/46/25/15`, `49/44/29/11`.

### 2.2 Study 1 Per-Site (`AUC / BalAcc / Sens / Spec`, `OHSU` & `Pittsburgh` Control-only)

| Model | `KKI` (24) | `NYU` (6) | `NeuroIMAGE` (19) | `OHSU` (14, Ctrl) | `Peking_1` (38) | `Peking_3` (11) | `Pittsburgh` (21, Ctrl) |
|---|---|---|---|---|---|---|---|
| Phenotype | 0.648/0.562/0.625/0.500 | 0.750/0.625/0.750/0.500 | 0.767/0.500/0.000/1.000 | N/A/0.786/0.000/0.786 | 0.683/0.616/0.357/0.875 | 0.554/0.500/1.000/0.000 | N/A/0.286/0.000/0.286 |
| fMRI RF | 0.534/0.542/0.417/0.667 | 0.750/0.750/0.500/1.000 | 0.630/0.661/0.767/0.556 | N/A/0.143/0.000/0.143 | 0.676/0.522/0.238/0.806 | 0.750/0.673/0.583/0.762 | N/A/0.381/0.000/0.381 |
| Combined | 0.589/0.510/0.708/0.312 | 0.750/0.625/0.750/0.500 | 0.744/0.524/0.233/0.815 | N/A/0.143/0.000/0.143 | 0.691/0.513/0.095/0.931 | 0.738/0.542/0.750/0.333 | N/A/0.317/0.000/0.317 |

---

## 3. Study 2 Results (`N=564`, 5-Site LOIO)

### 3.1 Pooled Metrics (`mean ± std` across 3 seeds)

| Model | ROC-AUC [95% CI] (`frac(>0.5)`) | Bal Acc | Accuracy | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **(1) Phenotype (`L2 LR, C=1`)** | 0.6011 ± 0.0000 [0.5546, 0.6480] (`1.000`) | **0.6173 ± 0.0000** | **0.5940** | **0.7860** | **0.4486** | **0.6252** |
| **(2) fMRI (`Balanced RF`)** | 0.5328 ± 0.0073 [0.4874, 0.5803] (`0.926`) | 0.5303 ± 0.0094 | 0.5012 | 0.7407 | 0.3198 | 0.5612 |
| **(3) 50/50 Combined** | **0.6138 ± 0.0036** [0.5690, 0.6587] (`1.000`) | 0.6023 ± 0.0031 | 0.5798 | 0.7654 | 0.4393 | 0.6108 |

- **Paired Bootstrap (`50/50 Combined − Single Model`, 2,000 resamples):**
  - `Combined − Phenotype`: `ΔROC-AUC = +0.0133` **`[-0.0185, +0.0470]`** (`frac(>0)=0.783`), `ΔBalAcc = -0.0150` `[-0.0315, +0.0010]` (`frac(>0)=0.039`). **Adding fMRI to `age + sex + handedness` does NOT yield a reliable gain over phenotype alone.**
  - `Combined − fMRI`: `ΔROC-AUC = +0.0807` **`[+0.0413, +0.1193]`** (`frac(>0)=1.000`), `ΔBalAcc = +0.0716` **`[+0.0301, +0.1144]`** (`frac(>0)=0.999`).
- **Pooled CMs (`TN/FP/FN/TP`):** Phenotype `144/177/52/191`; fMRI `112/209/68/175`, `95/226/54/189`, `101/220/67/176`; Combined `141/180/56/187`, `138/183/54/189`, `144/177/61/182`.

### 3.2 Study 2 Per-Site (`AUC / BalAcc / Sens / Spec`)

| Model | `KKI` (79) | `NYU` (196) | `NeuroIMAGE` (42) | `OHSU` (58) | `Peking` (189) |
|---|---|---|---|---|---|
| Phenotype | 0.486/0.463/0.526/0.400 | 0.579/0.629/0.752/0.505 | 0.677/0.660/0.842/0.478 | 0.638/0.633/0.720/0.545 | 0.628/0.651/0.907/0.395 |
| fMRI RF | 0.536/0.515/0.702/0.328 | 0.560/0.545/0.743/0.348 | 0.567/0.594/0.579/0.609 | 0.593/0.546/0.253/0.838 | 0.607/0.518/0.951/0.085 |
| Combined | 0.495/0.474/0.526/0.422 | 0.629/0.580/0.740/0.421 | 0.684/0.630/0.667/0.594 | 0.673/0.643/0.760/0.525 | 0.678/0.648/0.889/0.406 |

---

## 4. Reproduction Command

```bash
/Users/apple/Documents/Codex/2026-09-29/down/experiments/vit/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/phenotype/run_phenotype_experiment.py
```
