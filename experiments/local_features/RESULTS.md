# Exploratory Local Features (`fALFF` + `ReHo`) Comparison — Study 2 (`N=564`)

> [!WARNING]
> **EXPLORATORY ONLY — NOT CONFIRMATORY**  
> All **564** Study 2 subjects (including all **196 NYU** subjects) were previously used in Study 2 confirmatory and Study 2b exploratory runs. Official `fALFF` and `ReHo` derivatives only are evaluated here (`ALFF` is omitted). No existing files or archives were modified.

---

## Part 1: Verification of the 16 NITRC Archives

- **Project confirmed:** `/Users/apple/Documents/Codex/2026-09-29/down/NeuroADHD/data/athena/staging/` (same NeuroADHD project).
- **Archive integrity & byte count:** All **16** archives passed `tarfile` stream readability checks, totaling **`246,961,673` bytes** (exact match to expected). Full SHA-256 checksums are recorded in `verification_report.json`:
  - `KKI_falff_filtfix.tar.gz` (`8,975,976` B, `cbae06d2...`), `KKI_reho_filtfix.tar.gz` (`9,034,894` B, `6e46b41d...`)
  - `NYU_falff_filtfix.tar.gz` (`41,026,694` B, `48b5459f...`), `NYU_reho_filtfix.tar.gz` (`40,651,351` B, `d4148800...`)
  - `NeuroIMAGE_falff_filtfix.tar.gz` (`5,403,748` B, `25a3415c...`), `NeuroIMAGE_reho_filtfix.tar.gz` (`5,333,509` B, `af2e3acf...`)
  - `OHSU_falff_filtfix.tar.gz` (`26,115,619` B, `24ab1fd8...`), `OHSU_reho_filtfix.tar.gz` (`25,629,097` B, `416b5972...`)
  - `Peking_1_falff_filtfix.tar.gz` (`9,298,367` B, `3d912ea8...`), `Peking_1_reho_filtfix.tar.gz` (`9,214,665` B, `18cb127f...`)
  - `Peking_2_falff_filtfix.tar.gz` (`7,329,598` B, `6174f390...`), `Peking_2_reho_filtfix.tar.gz` (`7,245,749` B, `c6604725...`)
  - `Peking_3_falff_filtfix.tar.gz` (`4,361,005` B, `c5495fb2...`), `Peking_3_reho_filtfix.tar.gz` (`4,312,921` B, `07ea9a0c...`)
  - `falff_testRelease.tar` (`21,596,160` B, `dd6b63f7...`), `reho_testRelease.tar` (`21,432,320` B, `cf12c597...`)
- **Coverage (`564 / 564` = 100%):** `KKI (79/79)`, `NYU (196/196)`, `NeuroIMAGE (42/42)`, `OHSU (58/58)`, `Peking (189/189)` for both `fALFF` and `ReHo` (`rest_1`). Extracted solely into `experiments/local_features/extracted/`.
- **Space, alignment & ROI voxel coverage:** All `1,128` NIfTI volumes matched `templates/ADHD200_parcellate_200.nii.gz` (`shape = (49, 58, 47)`, **`0` shape mismatches**, **`0` affine mismatches**). Across the `190` populated CC200 ROIs, voxel counts ranged **`45` to `279`** (median **`175`**).
- **Scaling consistency:** All `564 / 564` subjects matched inside the `*_filtfix.tar.gz` training-release archives (`0` came from `testRelease.tar`), with uniform scale across all `564` subjects: `fALFF` ROI mean `0.5142` (`SD = 0.1430`, `5th–95th pct = 0.2355–0.6881`) and `ReHo` ROI mean `0.4395` (`SD = 0.1244`, `5th–95th pct = 0.1995–0.6088`).

---

## Part 2: 5-Site LOIO Comparison (`N=564`, `321` TDC / `243` ADHD, Seeds `42, 100, 2026`)

- **(a) Connectivity only:** `17,955` Fisher-$z$ edges → Study 2 `Balanced RF` (`k=1000`, `500` trees, `balanced_subsample`).
- **(b) `fALFF + ReHo` only:** `190 + 190 = 380` ROI means → same `Balanced RF` using **all `380` features** (since `380 < 1000`).
- **(c) 50/50 Avg (`a + b`):** `0.5 * p_a + 0.5 * p_b`.
- **(d) Phenotype only:** `age, sex, handedness` → `L2 LogisticRegression(C=1.0, class_weight="balanced")`.
- **(e) 50/50 Avg (`c + d`):** `0.5 * p_c + 0.5 * p_d`.
- Thresholds `τ` for all models were chosen by **site-grouped inner CV (`LeaveOneGroupOut`)** within each outer training fold.

### 2.1 Pooled Metrics (`mean ± std` across 3 seeds) & `ROC-AUC` 95% CI vs. `0.50`

| Model | ROC-AUC (Mean ± Std) | AUC 95% CI (`frac(>0.5)`) | Accuracy | Bal Acc | Sensitivity | Specificity |
|---|---:|---:|---:|---:|---:|---:|
| **(a) Connectivity only (`RF`)** | 0.5328 ± 0.0073 | [0.4874, 0.5803] (`0.926`) | 0.5012 | 0.5303 | 0.7407 | 0.3198 |
| **(b) `fALFF + ReHo` only (`RF, 380`)** | 0.4539 ± 0.0042 | [0.4103, 0.5022] (`0.031`) | 0.4527 | 0.4654 | 0.5569 | 0.3738 |
| **(c) 50/50 Avg (`a + b`)** | 0.5015 ± 0.0022 | [0.4574, 0.5500] (`0.534`) | 0.5402 | 0.5217 | 0.3882 | 0.6552 |
| **(d) Phenotype only (`L2 LR, C=1`)** | **0.6011 ± 0.0000** | **[0.5546, 0.6480] (`1.000`)** | **0.5940** | **0.6173** | **0.7860** | 0.4486 |
| **(e) 50/50 Avg (`c + d`)** | 0.5991 ± 0.0005 | [0.5545, 0.6455] (`1.000`) | **0.5940** | **0.6173** | **0.7860** | 0.4486 |

### 2.2 Paired 95% Bootstrap CIs (`2,000` Resamples)

| Comparison | `ΔROC-AUC` [95% CI] (`frac(>0)`) | `ΔBalAcc` [95% CI] (`frac(>0)`) |
|---|---|---|
| **`(c) − (a)`** *(adding `fALFF+ReHo` to connectivity)* | **-0.0312 `[-0.0536, -0.0096]`** (`0.0005`) | -0.0079 `[-0.0482, +0.0329]` (`0.356`) |
| **`(e) − (d)`** *(adding `conn + fALFF + ReHo` to phenotype)* | **-0.0015 `[-0.0320, +0.0285]`** (`0.444`) | +0.0001 `[-0.0078, +0.0083]` (`0.490`) |

### 2.3 Per-Site Results (`AUC / Acc / BalAcc / Sens / Spec`, Mean across 3 Seeds)

| Site (`n`) | `(a)` Connectivity | `(b)` `fALFF + ReHo` | `(c)` 50/50 (`a+b`) | `(d)` Phenotype | `(e)` 50/50 (`c+d`) |
|---|---|---|---|---|---|
| `KKI` (`79`) | 0.536/0.418/0.515/0.702/0.328 | 0.358/0.241/0.494/0.982/0.006 | 0.476/0.346/0.492/0.772/0.211 | 0.486/0.430/0.463/0.526/0.400 | 0.462/0.451/0.477/0.526/0.428 |
| `NYU` (`196`) | 0.560/0.560/0.545/0.743/0.348 | 0.514/0.485/0.479/0.556/0.403 | 0.555/0.553/0.538/0.743/0.333 | 0.579/0.638/0.629/0.752/0.505 | 0.626/0.624/0.614/0.752/0.476 |
| `NeuroIMAGE` (`42`) | 0.567/0.595/0.594/0.579/0.609 | 0.389/0.548/0.500/0.000/1.000 | 0.536/0.524/0.480/0.018/0.942 | 0.677/0.643/0.660/0.842/0.478 | 0.667/0.667/0.682/0.842/0.522 |
| `OHSU` (`58`) | 0.593/0.586/0.546/0.253/0.838 | 0.606/0.523/0.500/0.333/0.667 | 0.621/0.569/0.500/0.000/1.000 | 0.638/0.621/0.633/0.720/0.545 | 0.680/0.621/0.633/0.720/0.545 |
| `Peking` (`189`) | 0.607/0.429/0.518/0.951/0.085 | 0.561/0.466/0.500/0.667/0.333 | 0.614/0.603/0.503/0.018/0.988 | 0.628/0.598/0.651/0.907/0.395 | 0.672/0.598/0.651/0.907/0.395 |

### 2.4 Conclusion
1. **ROI-averaged `fALFF + ReHo` alone (`AUC = 0.4539 ± 0.0042`) is below chance** and significantly degrades connectivity when combined 50/50 (`(c) − (a) ΔAUC = -0.0312 [-0.0536, -0.0096]`).
2. **Combining all fMRI (`connectivity + fALFF + ReHo`) with phenotype (`e`) adds zero gain over `age + sex + handedness` alone (`d`)**: `ΔAUC = -0.0015 [-0.0320, +0.0285]`, `ΔBalAcc = +0.0001 [-0.0078, +0.0083]`.

---

## Reproduction Commands

```bash
/Users/apple/Documents/Codex/2026-09-29/down/NeuroADHD/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/local_features/verify_and_extract.py

/Users/apple/Documents/Codex/2026-09-29/down/NeuroADHD/.venv/bin/python -u \
  /Users/apple/Documents/Codex/2026-09-29/down/experiments/local_features/run_local_features_exp.py
```
