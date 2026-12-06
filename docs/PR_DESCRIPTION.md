# Pull Request: Study 2 Pre-Registered Multi-Site Follow-Up, Audit Trail & Dashboard Presentation

> [!CAUTION]
> **DO NOT SQUASH OR REBASE THIS PR.**  
> Commit `2d7ed3b3be3780c0b8a5b3de7d3c786bb77df19e` (`2d7ed3b`, OSF-referenced `docs/study2/PREREGISTRATION.md`) and the four pushed milestone tags (`study2-dev-analysis-frozen` → `3474758`, `study2-dev-results` → `c9a5ca7`, `study2-sealed-frozen` → `a75d6b4`, `study2-sealed-results` → `65baffc`) **must keep their exact commit hashes** on `main`.  
> Update `main` strictly by **fast-forward** (`git checkout main && git merge --ff-only feat/study2-presentation && git push origin main`) — or a standard merge commit if required — never Squash & Merge and never Rebase & Merge.

---

## 1. Summary of What Changed (`origin/main..feat/study2-presentation`)

- **Commits ahead of `origin/main`:** `103` (`0` behind `origin/main`; fast-forwardable).
- **Total files changed:** **`140`** (`84` added, `25` modified, `31` renamed; `+24,010 / -871` lines).
- **Counts by top-level area:**
  - `NeuroADHD_ModelDashboard`: **`39`** files (Study 2 summary-to-JSON compiler `compile_study2_data.py`, generated `study2Data.json`, Overview / Limitations / Single-Subject Predict views updated from `study2Data.json` with zero typed Study 2 numbers, plus prior Study 1 dashboard tidy updates from `chore/tidy-structure`)
  - `NeuroADHD_ModelBenchmark`: **`31`** files (from `chore/tidy-structure` ancestor)
  - `docs`: **`26`** files (`docs/study2/*` — locked `PREREGISTRATION.md`, `OSF_RECORD.md`, `DEVIATIONS.md`, `COHORT_COUNTS_2026-11-18.md`, `DEV_RESULTS_2026-11-18.md`, `SEALED_RESULTS_2026-11-18.md`, `STUDY2_SUMMARY.md`, `STUDY2_REPORT.md`, and updated `docs/PRESENTATION_OUTLINE.md`)
  - `archive`: **`24`** files (from `chore/tidy-structure` ancestor; superseded Study 1 audit pointers updated to `docs/study2/STUDY2_REPORT.md`)
  - `scripts`: **`10`** files (Study 2 acquisition audit, label-free FD computation/validation, cohort count generator, development feature extractor, frozen dev LOIO runner, guarded one-shot sealed NYU runner)
  - `tests`: **`7`** files (Study 2 synthetic unit tests + `test_compile_study2_data.py`)
  - `<root>`: **`2`** files (`.gitignore`, `README.md`)
  - `NeuroADHD`: **`1`** file (from `chore/tidy-structure` ancestor)

---

## 2. Scientific Headline (Study 2 Pre-Registered Follow-Up on Athena CC200)

- **OSF Preregistrations:** [https://osf.io/grbt2](https://osf.io/grbt2) and [https://osf.io/db7nv](https://osf.io/db7nv) (commit `2d7ed3b`, `PREREGISTRATION.md` SHA-256 `e227005c1386dddef3d8b265579f293483769c249cccf31d1cf7f8ec8e09e7ec`, unmodified).
- **Scope:** Pre-registered follow-up of the locked Study 1 classifier on a different preprocessing pipeline (Athena vs. C-PAC), atlas (`190` populated CC200 ROIs vs. `200`), cohort, and sites, with `126` development subjects and `6` NYU subjects overlapping Study 1.
- **Outcomes:**
  - Development Primary LOIO ($N = 368$): Section 8.1 **NOT MET** (`0.5241` `[0.4691, 0.5797]`, $p_{\text{perm}} = 0.2298$; Motion `0.6038`, Age/Sex `0.6163`).
  - Development Registered Section 5.4 Sensitivity LOIO ($N = 404$): Section 8.1 **NOT MET** (`0.5740` `[0.5243, 0.6243]`, $p_{\text{perm}} = 0.0050$; Motion `0.6158`, Age/Sex `0.5857`).
  - Sealed NYU One-Shot Evaluation: Primary ($N = 196$, governing): `0.5765` `[0.496177, 0.656518]`; Sensitivity ($N = 216$): `0.5770` `[0.499996, 0.652819]` — both in the registered **Inconclusive Zone** (descriptive Motion `0.6069` / `0.6076`, Age/Sex `0.5806` / `0.6150`).
- **Interpretation:** Study 1's exploratory `0.62` LOIO AUC did not hold up in this follow-up; motion-only and age/sex baselines scored as high or higher than fMRI in all four regimes. This conclusion applies to this locked pipeline, not to functional connectivity in general. **The sealed NYU set is used up; any further modeling is exploratory.**
- **Timeline verifiability:** Only the OSF registrations are externally timestamped; the four Git milestone tags were pushed to `origin` after the sealed run.

---

## 3. Checks Run Before PR

- **Python unit & leakage tests:** **`52 / 52` passed**
  - `tests/` (Study 2 + `test_compile_study2_data.py`): `29` passed
  - `NeuroADHD/tests/`: `5` passed
  - `NeuroADHD_ModelBenchmark/tests/test_test_set_locking.py`: `5` passed
  - `NeuroADHD_ModelDashboard/backend/tests/`: `8` passed
  - Benchmark experiment leakage suites (`balancing_study`, `final_candidate`, `followup_study`): `5` passed
- **Frontend production build (`NeuroADHD_ModelDashboard/frontend`, `npm run build`):** **PASS** (`vite build`, `0` errors).
- **Local `study2Data.json` vs. frozen Git-ignored results JSONs:** `62 / 62` numeric result fields matched within recorded 4dp/6dp rounding precision (`0` mismatches).
- **Independent Age/Sex-only LOIO recomputation (`no_exclusion_404`):** Exact match (`0.585667278849`, `abs_diff = 0.0` vs. frozen JSON; Study 1's `0.585735294118` differs by `6.80e-5`, confirming 4-decimal rounding coincidence).
- **Broken link audit (`README.md`, `docs/**/*.md`, `archive/**/*.md`, `NeuroADHD_ModelDashboard/frontend/src`):** **`0` broken links, `0` file-URI scheme links**, all relative links resolve to tracked files.
- **Public-repo safety gates (`G1`–`G8`):**
  - `G1`: Working tree clean (`docs/PR_DESCRIPTION.md` remains untracked).
  - `G2`: `52 / 52` Python tests pass; `npm run build` passes (`0` errors).
  - `G3`: Real-phenotype-ID scan (`973` real ADHD-200 IDs / `1,398` forms) across all `58` new-content files relative to `origin/main` and `origin/chore/tidy-structure`: **`0` hits** (`archive/audit_reports/*` redacted to `<ID>`, `tests/test_compute_athena_fd.py` uses synthetic IDs `SYN_A`–`SYN_D`).
  - `G4`: `README.md`, `docs/` (excluding locked `PREREGISTRATION.md`), dashboard `src/`, and new-on-branch `0a` files: **`0`** local user home directory paths and **`0`** file-URI links.
  - `G5`: **`0`** tracked files `> 5 MB` not already on `origin/main` (`archive/manifests/cleanup_manifest_before.json` has the exact same blob SHA as `cleanup_manifest_before.json` on `origin/main`).
  - `G6`: **`0`** `.env` files or secret/token matches in tracked files.
  - `G7`: `docs/study2/PREREGISTRATION.md` SHA-256 unchanged (`e227005c1386dddef3d8b265579f293483769c249cccf31d1cf7f8ec8e09e7ec`), `2d7ed3b` is an ancestor of `HEAD`, and all four `study2-*` tags on `origin` are unchanged.
  - `G8`: `12` visual screenshots (`Overview`, `Limitations`, `Single-Subject Prediction` × `1440px`/`390px` × `light`/`dark`) verified: `0` horizontal overflow, `0` real subject IDs, `0` local paths, `0` console/page errors, Bottom line box and Study 2 banner visible.

---

## 4. Review Checklist for the 140-File Diff

- [x] **No Squash / No Rebase Confirmed:** Verify `2d7ed3b` and the four pushed tags (`study2-dev-analysis-frozen`, `study2-dev-results`, `study2-sealed-frozen`, `study2-sealed-results`) remain exact ancestors of `main` with unchanged commit SHAs; verify `docs/study2/PREREGISTRATION.md` SHA-256 equals `e227005c1386dddef3d8b265579f293483769c249cccf31d1cf7f8ec8e09e7ec`.
- [x] **Subject IDs:** Confirmed `0` real ADHD-200 subject IDs in any new-content file relative to `origin/main` and `origin/chore/tidy-structure` (`archive/audit_reports/*` redacted to `<ID>`; `tests/test_compute_athena_fd.py` uses non-numeric synthetic IDs).
- [x] **Absolute Local Paths:** Confirmed `0` absolute user home directory paths and `0` file-URI links in `README.md`, `docs/` (excluding locked `PREREGISTRATION.md`), dashboard `src/`, and new-on-branch `0a` files (`40` pre-existing `origin/main` tracked files retain historical paths untouched).
- [x] **Files Over 5 MB (`0` new files):** `archive/manifests/cleanup_manifest_before.json` (`40,010,826` bytes) is an unchanged blob rename of `cleanup_manifest_before.json` already on `origin/main`; `0` new files exceed `5 MB` and `0` files under `NeuroADHD/data/athena/` are tracked.
- [x] **No Typed Study 2 Metrics in Dashboard Views:** Verified `OverviewView.jsx`, `LimitationsView.jsx`, and `SingleSubjectPredictView.jsx` read all Study 2 AUCs, CIs, $p$-values, counts, differential motion exclusion rates, and overlap numbers exclusively from `NeuroADHD_ModelDashboard/frontend/src/data/study2Data.json` (generated by `compile_study2_data.py` and verified by `tests/test_compile_study2_data.py`).
- [x] **Clinical & Scope Disclaimers Present:** Confirmed Bottom line box, research-use disclaimer, sealed-site-used-up notice, pre-registered follow-up (not direct replication) framing, `"Data in this repository"` README disclosure, and the persistent no-individual-information banner in `SingleSubjectPredictView.jsx` are intact.
