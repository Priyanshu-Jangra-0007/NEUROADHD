# Exploratory IQ Comparison (`experiments/iq/`) — Study 2 (`N=564` Primary & `N=522` Sensitivity)

> [!WARNING]
> **EXPLORATORY ONLY**  
> All **564** Study 2 subjects (including all **196 NYU** subjects) were previously used in Study 2 confirmatory and Study 2b exploratory runs. Zero ADHD symptom scores or diagnosis-derived fields were used. No existing files were modified.

---

## 1. IQ Availability, Tests, Missing Codes & Diagnosis Counts

- **IQ Tests Differ Across Sites (`adhd200_preprocessed_phenotypics.tsv`, `phenotype_dictionary.csv`):**
  - `KKI (79)`: `1 = WISC-IV` (`79/79` `Full4 IQ`, `0` missing).
  - `NYU (196)`: `2 = WASI` (`195`, `1` `-999`; `186/196` `Full4 IQ`, **`10` missing `-999`**).
  - `NeuroIMAGE (42)`: **No IQ data at all** (`0/42` across all IQ columns, `NaN`/blank).
  - `OHSU (58)`: `2 = WASI` (`58/58` `Full4 IQ`, `0` missing).
  - `Peking (189)`: `3 = WISCC-R` (`189/189`; `188/189` `Full4 IQ`, **`1` missing `-999`**).
- **Diagnosis Counts by `Full4 IQ` Availability (`N=564`):**
  - **With `Full4 IQ` (`N = 511`):** `290` TDC (`56.8%`) / `221` ADHD (`43.2%`).
  - **Without `Full4 IQ` (`N = 53`: `42` NeuroIMAGE + `10` NYU + `1` Peking):** `31` TDC (`58.5%`) / `22` ADHD (`41.5%`).

---

## 2. Models & Protocol (Fixed in Advance)

- **(a) `age + sex + handedness`:** `L2 LogisticRegression(C=1.0, class_weight="balanced")`.
- **(b) `age + sex + handedness + Full4 IQ + missing_iq`:** Same `L2 LogisticRegression(C=1.0, class_weight="balanced")`.
- **(c) 50/50 Probability Average of `(b)` and Study 2 Connectivity `Balanced RF`:** `k=1000`, `500` trees, `balanced_subsample`, seeds `42, 100, 2026`.
- In-fold `SimpleImputer(strategy="median")` + `StandardScaler()` fitted strictly on training folds; thresholds `τ` chosen by **site-grouped inner CV (`LeaveOneGroupOut`)**.

---

## 3. Primary Analysis: All 5 Sites (`N=564`, `321` TDC / `243` ADHD)

### 3.1 Pooled Metrics & Paired 95% Bootstrap CIs (`2,000` Resamples)

| Model | ROC-AUC [95% CI] (`frac(>0.5)`) | Accuracy | Bal Acc | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| **(a) `age + sex + handedness`** | 0.6011 ± 0.0000 [0.5546, 0.6480] (`1.000`) | 0.5940 | 0.6173 | **0.7860** | 0.4486 |
| **(b) `+ Full4 IQ + missing_iq`** | **0.6863 ± 0.0000** **[0.6433, 0.7295] (`1.000`)** | **0.6684** | **0.6612** | 0.6091 | **0.7134** |
| **(c) 50/50 Avg (`b + Conn RF`)** | 0.6780 ± 0.0028 [0.6356, 0.7225] (`1.000`) | 0.6389 | 0.6503 | 0.7325 | 0.5680 |

- **`(b) − (a)`:** **`ΔROC-AUC = +0.0862 [+0.0503, +0.1239]`** (`frac(>0)=1.000`), **`ΔBalAcc = +0.0447 [+0.0034, +0.0857]`** (`frac(>0)=0.985`).
- **`(c) − (b)`:** **`ΔROC-AUC = -0.0080 [-0.0274, +0.0120]`** (`frac(>0)=0.200`), **`ΔBalAcc = -0.0110 [-0.0417, +0.0195]`** (`frac(>0)=0.241`).
- **Pooled CMs (`TN/FP/FN/TP`):** `(a)` `144/177/52/191`; `(b)` `229/92/95/148`; `(c)` `177/144/58/185`, `191/130/73/170`, `179/142/64/179`.

### 3.2 Per-Site Results (`AUC / Acc / BalAcc / Sens / Spec`)

| Model | `KKI` (79) | `NYU` (196) | `NeuroIMAGE` (42) | `OHSU` (58) | `Peking` (189) |
|---|---|---|---|---|---|
| **(a)** | 0.486/0.430/0.463/0.526/0.400 | 0.579/0.638/0.629/0.752/0.505 | 0.677/0.643/0.660/0.842/0.478 | 0.638/0.621/0.633/0.720/0.545 | 0.628/0.598/0.651/0.907/0.395 |
| **(b)** | 0.563/0.595/0.554/0.474/0.633 | 0.654/0.622/0.617/0.695/0.538 | 0.680/0.595/0.557/0.158/0.957 | 0.756/0.724/0.714/0.640/0.788 | 0.809/0.746/0.726/0.627/0.825 |
| **(c)** | 0.565/0.532/0.542/0.561/0.522 | 0.662/0.604/0.588/0.806/0.370 | 0.684/0.627/0.595/0.263/0.928 | 0.743/0.695/0.687/0.627/0.747 | 0.797/0.705/0.726/0.827/0.626 |

---

## 4. Sensitivity Analysis: 4 Sites Excluding `NeuroIMAGE` (`N=522`, `298` TDC / `224` ADHD)

### 4.1 Pooled Metrics & Paired 95% Bootstrap CIs (`2,000` Resamples)

| Model | ROC-AUC [95% CI] (`frac(>0.5)`) | Accuracy | Bal Acc | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|
| **(a) `age + sex + handedness`** | 0.6066 ± 0.0000 [0.5589, 0.6586] (`1.000`) | 0.5862 | 0.6104 | 0.7812 | 0.4396 |
| **(b) `+ Full4 IQ + missing_iq`** | **0.6942 ± 0.0000** **[0.6505, 0.7398] (`1.000`)** | 0.6284 | 0.6446 | 0.7589 | **0.5302** |
| **(c) 50/50 Avg (`b + Conn RF`)** | 0.6807 ± 0.0049 [0.6359, 0.7262] (`1.000`) | **0.6386** | **0.6567** | **0.7842** | 0.5291 |

- **`(b) − (a)`:** **`ΔROC-AUC = +0.0874 [+0.0445, +0.1319]`** (`frac(>0)=1.000`), `ΔBalAcc = +0.0342 [-0.0050, +0.0727]` (`frac(>0)=0.956`).
- **`(c) − (b)`:** **`ΔROC-AUC = -0.0136 [-0.0326, +0.0066]`** (`frac(>0)=0.093`), `ΔBalAcc = +0.0121 [-0.0134, +0.0391]` (`frac(>0)=0.812`).
- **Pooled CMs (`TN/FP/FN/TP`):** `(a)` `131/167/49/175`; `(b)` `158/140/54/170`; `(c)` `153/145/46/178`, `159/139/51/173`, `161/137/48/176`.

### 4.2 Per-Site Results (`AUC / Acc / BalAcc / Sens / Spec`)

| Model | `KKI` (79) | `NYU` (196) | `OHSU` (58) | `Peking` (189) |
|---|---|---|---|---|
| **(a)** | 0.486/0.443/0.471/0.526/0.417 | 0.582/0.622/0.612/0.752/0.473 | 0.638/0.621/0.633/0.720/0.545 | 0.628/0.598/0.651/0.907/0.395 |
| **(b)** | 0.566/0.532/0.530/0.526/0.533 | 0.670/0.571/0.555/0.781/0.330 | 0.759/0.724/0.714/0.640/0.788 | 0.811/0.698/0.720/0.827/0.614 |
| **(c)** | 0.573/0.527/0.545/0.579/0.511 | 0.674/0.624/0.609/0.825/0.392 | 0.748/0.678/0.670/0.613/0.727 | 0.783/0.688/0.713/0.836/0.591 |

---

## 5. Reproduction Command

```bash
/Users/apple/Documents/Codex/2026-09-29/down/NeuroADHD/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/iq/run_iq_experiment.py
```
