# NeuroADHD Raw MRI Pipeline — Complete Technical Audit

**Target Repository:** `https://github.com/Priyanshu-Jangra-0007/NeuroADHD_RawMRI-PipeLine`  
**Audit Date:** December 1, 2026  
**Audited Revision:** Branch `fix/dashboard-pilot-warning` (commit `43905f0`), compared against `main` (commit `1bce052`)  
**Repository Maturity / Posture:** `23-Stage Synthetic PoC V2 + Institutional Governance & Readiness Architecture Complete` | `Execution Policy: STRICTLY_SYNTHETIC_ONLY` | `real_data_authorized = false` | `overall_authorization_state = NOT_AUTHORIZED`

> **Notice on Verification Scope & Privacy:** Every technical statement in this audit was verified directly against source files, configuration schemas, automated test execution, and Git commit history—not solely `README.md` or summary documentation. No source, config, or repository files were altered during this audit; no real participant data was accessed or processed; real participant IDs and host-specific local directory paths are intentionally omitted.

---

## Executive Summary

`NeuroADHD_RawMRI-PipeLine` (`NeuroADHD_RawMRI PoC V2`) is an isolated, governance-gated raw resting-state fMRI preprocessing and Craddock 200 (`CC200`) feature-extraction system built to bridge raw neuroimaging acquisitions (DICOM / BIDS NIfTI) and the frozen downstream `NeuroADHD` ADHD classification artifacts (`final_preprocessing_pipeline.joblib` + `final_model.joblib`).

It was created after an upstream raw-data feasibility audit in the sibling `NeuroADHD` ML workspace (`ADHD200_Official/experiments/raw_pilot_18` and `modern_pilot`) ended in a `NO-GO` verdict (legacy `C-PAC 0.3.9.1` software could not be reproduced cleanly and modern `C-PAC 1.8.6` exceeded an `8 GB` Apple Silicon ARM64 RAM budget) and after an initial V1 single-subject prototype (`scripts/run_single_scan_poc.py`) produced poor concordance (`r = 0.2512`) against archival C-PAC derivatives because it silently omitted EPI-to-T1w coregistration and MNI152 nonlinear normalization.

Today, on `fix/dashboard-pilot-warning` (`43905f0`, `7` commits ahead of `main` `1bce052`), the repository contains **22,458 lines** across `src/`, `scripts/`, and `configs/` plus **15,947 lines** across `tests/`, implementing:
- A **23-stage raw fMRI preprocessing orchestrator** (`scripts/run_poc_v2.py`) that executes purely in Python (`DIPY`, `SciPy`, `nilearn`, `nibabel`, `scikit-learn`) within a strict **`<= 2.50 GB` peak RSS** budget, using single-step composed pullback resampling (`motion + SDC + EPI-to-T1w + T1w-to-MNI affine + SyN`), pure-Python Quickshear anatomical defacing (`DEC-DEF-03`), metadata-driven slice-timing correction (`DEC-STC-01`), B0 susceptibility distortion correction (`DEC-SDC-02`), 5-component aCompCor + Friston-24 nuisance regression (`31` confounds, GSR OFF) + `[0.01, 0.10] Hz` bandpass filtering, canonical `CC200` extraction (`200` ROIs), and `19,900` Fisher-$z$ edge computation.
- A **DICOM-to-BIDS intake & radiology report isolation service** (`src/intake/service.py`) storing PHI/MRI files strictly outside Git (`~/NeuroADHD_Data` or `NEUROADHD_DATA_ROOT`) with conversion gated behind `ResearchAuthorizationGate`.
- A **two-layer fail-closed governance & HMAC authorization engine** (`src/validation/authorization_gate.py` and `src/validation/authorization_evidence.py`) plus a **loopback-only CSP-hardened React/vanilla-JS web dashboard** (`scripts/serve_dashboard.py` + `frontend/`).
- **531 collected automated tests** (`524 passed, 7 skipped, 0 failed` on `fix/dashboard-pilot-warning`; **`82%` statement coverage** across `5,851` statements in `src/`).

However, **all real human MRI processing remains 100% locked (`BLOCKED` / `NOT_AUTHORIZED`)**:
1. **`23 / 23`** governance register items (`configs/research_authorization_register.json`) and **`12 / 12`** approval tracker items (`docs/governance/APPROVAL_TRACKER.csv`) are `PENDING` (`cryptographic_signature = null`), and core institutional governance documents carry draft banners with unresolved placeholders (`[INSTITUTION_NAME]`, `[IEC_NAME]`, `[DPO_NAME]`, `[SUPERVISOR_NAME]`).
2. **All external neuroimaging binaries except `dcm2niix` (`1/7`) are absent** on the local host (`pydeface`, `flirt`, `topup`, `prelude`, `fugue`, `3dTshift` are all missing), so PyDeface, PEPOLAR TOPUP, phase-difference SDC, and AFNI cross-checks skip cleanly (`SKIPPED_TOOL_UNAVAILABLE`) or remain test-mocked.
3. **Zero real human MRI scans have been processed by `PoC V2`**, and historical C-PAC concordance (`target r >= 0.85`) is explicitly marked **`NOT_ASSESSED`**.

---

## 1. Project Overview

### 1.1 Why We Created This Pipeline
The primary `NeuroADHD` ML repository trains and evaluates ADHD vs. Control classifiers on **pre-extracted Craddock 200 (`roi_CC200.csv`) time-series derivatives** released by the ADHD-200 Preprocessed Initiative (`C-PAC 0.3.9.1`). While useful for retrospective ML benchmarking, pre-extracted CSVs cannot ingest newly acquired clinical or research MRI scans (DICOM or BIDS `.nii.gz`).

Two prior attempts before `PoC V2` revealed why a bespoke, memory-bounded, mathematically verifiable pipeline was required:
1. **Upstream Raw Pilot `NO-GO` (`ADHD200_Official/experiments/raw_pilot_18` & `modern_pilot`):** Attempting to reproduce archival `C-PAC 0.3.9.1` on an 18-subject raw subset (`85` files, `1.07 GiB`) failed due to extinct legacy dependencies (AFNI/FSL/ANTs versions from ~2013–2016), while running modern `C-PAC 1.8.6` inside an `8 GB` macOS ARM64 workstation breached host memory constraints.
2. **Rejected V1 Single-Subject Prototype (`scripts/run_single_scan_poc.py`):** An early prototype achieved only **`r = 0.2512`** (`MAE = 0.2683`, slope `0.2499`) against the historical C-PAC `19,900`-edge Fisher-$z$ vector on a single KKI scan. Forensic audit (`docs/REJECTED_POC_FORENSIC_AUDIT.md`) proved that V1 imported registration helpers and loaded T1w, yet **never executed EPI-to-T1w coregistration or MNI152 nonlinear normalization**, merely calling `nilearn.image.resample_to_img()` directly in native scanner space (while using a whole-brain intensity heuristic instead of eroded WM/CSF aCompCor masks). Furthermore, V1 operated outside an authorization gate.

### 1.2 What Problem It Solves
`NeuroADHD_RawMRI-PipeLine` solves four distinct engineering and scientific blockers between raw scanner acquisitions and the frozen ML classifier:
1. **Reproducible Raw-to-Feature Standardization:** Converts heterogeneous raw DICOM/BIDS volumes (`*_bold.nii.gz`, `*_bold.json`, `*_T1w.nii.gz`, optional `fmap/*`) into exact `200 x (1 + T)` `roi_CC200.csv` tables and `19,900` lexicographically ordered Fisher-$z$ features matching the `NeuroADHD` contract.
2. **Low-Memory Apple Silicon / Container Execution:** Replaces monolithic C++ neuroimaging stacks inside `run_poc_v2.py` with volume-by-volume streamed `NumPy`/`SciPy`/`DIPY`/`nilearn` transforms verified under a strict **`<= 2.50 GB` (`2560 MiB`) RAM ceiling**.
3. **Numerical & Physical Ordering Correctness:** Fixes spatial misregistration via hierarchical DIPY coregistration (`6-DOF`) + MNI152 normalization (`12-DOF` affine + `SyN`), composes Motion + SDC + Coregistration + SyN into **one single spatial pullback interpolation**, separates raw-BOLD motion estimation prior to STC/SDC, and provides pure-Python Quickshear defacing (`DEC-DEF-03`).
4. **Ethics, Privacy & Governance Fail-Closed Enforcement:** Enforces `STRICTLY_SYNTHETIC_ONLY` execution until genuine signed IEC approval, DUA execution, privacy/InfoSec sign-off, and HMAC-SHA256 dataset scoping exist.

### 1.3 Connection to the Main `NeuroADHD` ML Project
The sibling ML workspace (`NeuroADHD`) acts as a **strictly read-only downstream consumer** containing the frozen scikit-learn artifacts verified by `src/integration/model_verifier.py`:
- **Preprocessing Artifact (`final_preprocessing_pipeline.joblib`):** Pinned SHA-256 `228d3f0180e4855d49fd732327ab1fc4f255beb7bea43dd4fd1db3064aa86249`, enforcing exact pipeline step sequence `["imputer", "variance", "scaler", "select"]` (`19,900` input features -> `VarianceThreshold(0.0)` retaining `19,900` -> `StandardScaler` -> `SelectKBest(f_classif, k=100)` pinned to `EXPECTED_SELECTED_FEATURE_INDICES`).
- **Classifier Artifact (`final_model.joblib`):** Pinned SHA-256 `d8eb23eb8c6d25ffc12b2bab515a2a7112daeeb0afa8f4e9eaa499dbe5b5f2ef`, enforcing a frozen 50-tree `RandomForestClassifier(n_estimators=50, max_depth=3, class_weight="balanced", random_state=42, classes_=[0, 1], n_features_in_=100)`.
- **Zero-Refit Integration:** When `NEUROADHD_MODEL_DIR` is mounted read-only (e.g., `/opt/neuro_adhd/models` in Docker), `run_poc_v2.py` invokes `verify_and_load_frozen_model()` and `run_frozen_inference(z_vector, pipeline, model)` **without calling `.fit()`**, outputting `model_prediction.json` (`evaluation_mode = "SYNTHETIC_DEMONSTRATION_ONLY"` on synthetic runs).

> **Important Cross-Project Discrepancy Noted in Configs & Docs:** `configs/preprocessing_config.example.json:L16` and `docs/governance/STEP8_AUTHORIZATION_VALIDATION_REPORT.md:L30` explicitly flag an unresolved upstream historical discrepancy: older `NeuroADHD` model docs mention **`153`** training/cohort subjects (`50/103`) whereas model artifact metadata audits found **`114`** training subjects (`114 + 20 = 134`). In addition, ongoing `NeuroADHD` Study 2b hybrid research (`exploratory/hybrid-models`) uses `190`-ROI Athena CC200 (`17,955` edges), whereas this raw pipeline is pinned strictly to the **`200`-ROI (`19,900`-edge)** canonical `CC200` atlas (`SHA-256: 9467afce23ad7197fbbc8c96aadc8c0c2e36d4938445e3c1570a5deac489c650`).

### 1.4 Expected Input and Output
| Direction | Format / File | Contract & Constraints |
|---|---|---|
| **Inputs (Upstream Intake)** | DICOM directories or `.zip` archives; pre-staged BIDS NIfTI + JSON (`*_bold.nii.gz`, `*_bold.json`, `*_T1w.nii.gz`, optional `fmap/*`); radiology PDF/JPG/PNG (`kind="report"` kept isolated) | Stored outside Git under `~/NeuroADHD_Data/` (`NEUROADHD_DATA_ROOT`). DICOM-to-BIDS requires `dcm2niix` and `APPROVED` HMAC-signed dataset authorization for `dicom_conversion`. |
| **Inputs (23-Stage Runner)** | 4D BOLD (`>= 50` volumes, `[32, 32, 15]` min spatial), BOLD JSON (`RepetitionTime` in `[0.5, 5.0]s`, `TaskName` containing `rest`), 3D T1w, canonical `cc200_roi_atlas.nii.gz` `(63, 75, 61)`, MNI152 template, optional `fmap/`, HMAC-signed `synthetic_integrity_manifest.json` | Fail-closed `check_safety_guards()` rejects `allow_real_scans=True`, clinical subject/path keywords, symlinks, and tampered hashes before reading MRI arrays. |
| **Outputs (Per Subject)** | `roi_CC200.csv` `(200, 1 + T)`, `features_19900_fisher_z.npy` & `.csv`, `motion_parameters.tsv` `(T, 6)`, `framewise_displacement.tsv` `(T, 1)`, `confounds.tsv` `(T, 31)`, `confound_report.json`, 4 QC PNGs (`qc_registration_epi_to_t1w.png`, `qc_registration_t1w_to_mni.png`, `qc_tissue_masks.png`, `qc_parcellation_cc200.png`), `derivatives/defaced/...`, `derivatives/*_desc-stc_bold.*`, `*_desc-sdc_*`, `provenance.json`, `output_manifest.json`, optional `model_prediction.json` | `roi_CC200.csv` has column `0` named `'node/volume'` (`1..200`) and time columns `'0'..'T-1'`. `output_manifest.json` includes HMAC-SHA256 + SHA-256 digests and additive `correction_status` + `defacing_status`. |

### 1.5 Complete End-to-End Workflow (Conceptual Summary)
1. **Optional Operator Intake (`src/intake/service.py`):** Upload DICOMs/NIfTIs -> SHA-256 manifest in `~/NeuroADHD_Data/staged_sessions` -> `dcm2niix -n` inspection (`inspect_dicom_series`) -> fail-closed `ResearchAuthorizationGate` check -> `convert_dicom_to_bids()` into `~/NeuroADHD_Data/neuroadhd_bids` -> download sanitized BIDS ZIP.
2. **Governance & Integrity Pre-Flight (`authorization_gate.py`, `check_safety_guards()`):** Reject bypass env vars (`PROHIBITED_BYPASS_ENV_VARS`), evaluate `configs/research_authorization_register.json`, verify `STRICTLY_SYNTHETIC_ONLY`, verify canonical `CC200` SHA-256 and `synthetic_integrity_manifest.json` HMAC, enforce `<= 2.50 GB` memory / cgroup checks.
3. **23-Stage Core Signal & Spatial Pipeline (`scripts/run_poc_v2.py`):**
   - **Temporal/Raw Physics (Stages 1–6):** BIDS validation -> raw-BOLD 6-DOF motion + Power FD -> metadata-driven STC (`DEC-STC-01`) -> B0 SDC discovery/estimation (`DEC-SDC-02`) -> native aligned reference + temporal mean EPI.
   - **Privacy & Anatomical Segmentation (Stages 7–11):** Stage 7 pure-Python Quickshear defacing + metadata de-identification (`DEC-DEF-03`; defaced T1w routed downstream) -> `median_otsu` brain extraction -> log-polynomial bias correction -> 3-class GMM/HMRF tissue segmentation -> `P >= 0.96` WM/CSF thresholding + 1-voxel 3D erosion.
   - **Registration & Single-Step Pullback (Stages 12–15):** Rigid EPI-to-T1w (`6-DOF`) -> MNI152 Affine (`12-DOF`) + DIPY `SyN` -> composed single-step pullback resampling of unresampled STC BOLD -> nearest-neighbor mask resampling.
   - **Confounds, Parcellation, QC & Export (Stages 16–23):** `5` aCompCor + Friston-24 + linear/quadratic trends (`31` columns, SVD rank check) -> simultaneous GLM + `[0.01, 0.10] Hz` bandpass (GSR OFF) -> `CC200` extraction -> `19,900` Fisher-$z$ edges -> 4 orthogonal QC PNGs -> schema-validated `provenance.json` + HMAC `output_manifest.json` -> optional frozen `RandomForestClassifier` inference.

### 1.6 Research and Clinical Relevance
- **Research Relevance:** Directly addresses multi-site scanner harmonization, motion/distortion confounds, interpolation blurring, and facial re-identification risk on standardizing ADHD-200 / prospective rs-fMRI cohorts so upstream preprocessing can be compared mathematically (`r >= 0.85` proposed benchmark) against historical C-PAC `0.3.9.1`.
- **Clinical Relevance / Boundaries:** Every layer (code docstrings, `README.md`, `process_report_session()`, dashboard UI banners, `provenance.json`) enforces **`RESEARCH USE ONLY — NOT A CLINICAL DIAGNOSTIC TOOL`**. It is **not** FDA/CE cleared and must never be used for patient diagnosis, screening, triage, or treatment selection.

---

## 2. Repository Architecture

### 2.1 Top-Level Directory Breakdown
| Directory / Root File | Role & Contents | Git Tracking |
|---|---|---|
| `src/` | Core library packages (`intake`, `validation`, `preprocessing`, `parcellation`, `features`, `integration`, `dashboard`); **6,893 LOC** | Tracked |
| `scripts/` | CLI runners, validation harnesses, dashboard server (`12` scripts, **8,998 LOC**) | Tracked |
| `configs/` | JSON schemas, `input_validation_config.json`, `preprocessing_config.example.json`, `research_authorization_register.json` (**1,004 LOC**) | Tracked |
| `data/atlases/` | Canonical Craddock CC200 NIfTI (`cc200_roi_atlas.nii.gz`, `SHA-256: 9467afce...`, explicitly allowlisted in CI hygiene) + `CC200_ROI_labels.csv` | Tracked |
| `frontend/` | Local dashboard SPA (`index.html`, `workbench.css`, `workbench.js`, `pilot-readiness.js`, `app.js`, `styles.css`, `website_design.html`) | Tracked |
| `tests/` | Automated test suites (`unit/`, `integration/`, `security/`, **15,947 LOC**, **531** tests) | Tracked |
| `docs/` | `58+` design specs, phase audits, Step 4/5/6 validation docs, `docs/governance/` (`14` files), `docs/pilot/` (`4` files) | Tracked |
| `project_documentation/` | Compiled HTML/PDF guides (`Complete_Project_Guide.pdf`, `project_docs.pdf`, `Quick_Start_Guide.pdf`) & static `website_design.html` | Tracked |
| `.github/workflows/` | CI/CD workflow (`ci.yml`: test, `pip-audit`, tracked-file & path hygiene) | Tracked |
| Root files | `Dockerfile`, `requirements.txt`, `requirements-lock.txt`, `vercel.json`, `README.md` | Tracked |
| `outputs/` & `~/NeuroADHD_Data/` | Runtime synthetic artifacts and external PHI/DICOM/BIDS intake storage (`dicom_input`, `staged_sessions`, `neuroadhd_bids`, `validated_sessions`, `conversion_logs`) | Git-ignored / Outside repo |

### 2.2 Detailed File-by-File Module Responsibilities & Interconnections

#### `src/intake/`
- **`src/intake/service.py` (1,603 lines):** Implements `IntakeService`, `IntakeError`, `get_data_root()`.
  - *Responsibilities:* Safe session creation (`scan` or `report`), streamed chunked file upload (`_sha256`, traversal/symlink blocking, ZIP bomb/path-slip protection), `dcm2niix -n -b y` header inspection (`inspect_dicom_series`), fail-closed authorization check (`_enforce_dicom_conversion_authorization`), `dcm2niix` conversion to BIDS `sub-*/[ses-*/]{anat,func}/` + `dataset_description.json`, BIDS validation (`_validate_bids_output`), ZIP bundling (`get_bids_session_zip`), and isolated radiology text extraction (`pdftotext`/`tesseract` via `process_report_session`).
  - *Connects to:* `ResearchAuthorizationGate` (`src/validation/authorization_gate.py`), `BIDSInputValidator` (`src/validation/bids_validator.py`), and `scripts/serve_dashboard.py`.

#### `src/validation/`
- **`src/validation/authorization_gate.py` (867 lines):** Core runtime security gate (`ResearchAuthorizationGate`).
  - *Responsibilities:* Rejects `8` prohibited override env vars case-insensitively (`PROHIBITED_BYPASS_ENV_VARS`), validates register JSON against `configs/authorization_register_schema.json`, verifies SHA-256 digests and repo containment (`.pdf,.md,.txt,.json,.png,.jpg`) of evidence files, forbids `NOT_APPLICABLE` on `NON_EXEMPT_REQUIREMENTS` (`AUTH-IEC-01`, `AUTH-DUA-02`, `SAFE-DEID-01`, `SAFE-FACE-02`, `SAFE-STOR-03`), computes/verifies canonical JSON HMAC-SHA256 dataset signatures using `hmac.compare_digest()`, and appends sanitized entries to `audit_trail`.
  - *Connects to:* `scripts/run_poc_v2.py`, `scripts/run_single_scan_poc.py`, `scripts/run_synthetic_cohort.py`, `src/intake/service.py`, `src/validation/authorization_evidence.py`, and `scripts/serve_dashboard.py`.
- **`src/validation/authorization_evidence.py` (1,185 lines):** Step 8 documentary evidence validator (`AuthorizationEvidenceValidator`, `enforce_before_data_access`).
  - *Responsibilities:* Composes `ResearchAuthorizationGate` (never duplicates HMAC) to enforce `9` readiness states (`AUTHORIZATION_READINESS_STATES`), separates `retrospective_secondary` vs. `prospective_pilot` (`MAX_PILOT_PARTICIPANTS = 6`), rejects draft banners/placeholder bracket tokens (`_DRAFT_OR_PLACEHOLDER_MARKERS`), validates participant/session scoping (`verify_participant_authorization`), provides non-mutating `preview_activation_plan()`, and produces secret-free UI summaries (`summarize_dashboard_readiness`).
  - *Connects to:* `ResearchAuthorizationGate`, `docs/governance/APPROVAL_TRACKER.csv`, `scripts/serve_dashboard.py`.
- **`src/validation/bids_validator.py` (53 lines):** Lightweight `BIDSInputValidator` checking `bold` JSON sidecars against `configs/input_validation_config.json` (`RepetitionTime in [0.5, 5.0]`, `TaskName` contains `"rest"`).
- **`src/validation/memory_guard.py` (193 lines):** Dual OS/process memory enforcement (`get_cgroup_memory_stats`, reading `/sys/fs/cgroup/memory.max` v2 and `/sys/fs/cgroup/memory/memory.limit_in_bytes` v1 against `2560 MiB` default, plus `ru_maxrss` tracking). Note: `DEFAULT_CONTAINER_MEMORY_LIMIT_BYTES = 2560 * 1024 * 1024`.

#### `src/preprocessing/`
- **`src/preprocessing/motion.py` (258 lines):** DIPY `AffineRegistration` (`RigidTransform3D`, `MutualInformationMetric(nbins=32)`, levels `[100, 20]`, sigmas `[2.0, 0.5]`, factors `[4, 2]`) relative to temporal mean EPI. Exports `estimate_motion_parameters()`, `apply_motion_transforms()`, legacy `realign_4d_bold()`, `compute_framewise_displacement()` (Power et al. `radius_mm=50.0`), and `build_friston_24_regressors()`.
- **`src/preprocessing/slice_timing.py` (1,248 lines):** Step 4 / 4.1 / 4.2 (`DEC-STC-01`). Probes external `3dTshift`/`slicetimer` (`detect_stc_software()`), validates BIDS `SliceTiming`, `RepetitionTime`, `SliceEncodingDirection` vs NIfTI `dim_info[2]` (`slice_dim`), detects simultaneous acquisition & `SliceTimingCorrected=True`, pads boundaries with 4-TR C1 odd point-reflection (`_odd_reflect_pad_series`) + `CubicSpline(..., bc_type='not-a-knot', extrapolate=False)` (plus `quintic_bspline`, `fourier`, `linear` options), preserves all `T` volumes with 5-region boundary metadata, and writes immutable BIDS derivatives (`write_slice_timing_derivative`).
- **`src/preprocessing/susceptibility_distortion.py` (2,197 lines):** Step 5 / 5.1 (`DEC-SDC-02`). Discovers BIDS `fmap/` via `B0FieldSource`/`B0FieldIdentifier` > `IntendedFor` (`discover_sdc_inputs`), validates `PhaseEncodingDirection` (`i/i-/j/j-/k/k-` only), `TotalReadoutTime` or `EffectiveEchoSpacing * (ReconMatrixPE - 1)`, opposite-PE PEPOLAR pairs across `{BOLD + fieldmaps}` (PR #21 fix), odd-slice-safe `odd_dimension_safe_subsamp1` `[1,1,1,1]` `topup` preset, probes `topup`/`prelude`/`fugue`, converts `Hz`/`rad/s` fieldmaps analytically to voxel shifts, enforces Jacobian `J > 0` (`SDCFoldingError`) & `max_abs_mm <= 35.0`, evaluates post-correction QC gate (`ncc_after >= ncc_before`), and refuses generic `fieldmap_less_syn` (`SKIPPED_UNSUPPORTED_METHOD`).
- **`src/preprocessing/defacing.py` (2,046 lines):** Step 6 (`DEC-DEF-03`). Probes `pydeface`/`flirt`/`mri_deface`/`@afni_refacer_run`/`quickshear`, implements native pure-Python Quickshear (`compute_quickshear_face_mask` + `apply_quickshear_defacing` via 2D sagittal convex hull tangent plane in mm coordinates), enforces pre/post SHA-256 input immutability, checks `brain_max_diff == 0.0` / `retention >= 0.99` / `Dice >= 0.95` (writing `defacing_quarantine_report.json` on failure), sanitizes derivative JSON/TSV/NIfTI header metadata copies via denylist while preserving scientific keys, and evaluates `evaluate_privacy_export_gate()` (never emitting misleading `ANONYMIZED`).
- **`src/preprocessing/segmentation.py` (468 lines):** `extract_anatomical_brain()` (DIPY `median_otsu(radius=4, numpass=4)` + `binary_fill_holes`), `correct_bias_field()` (log-space 3D Legendre polynomial, order `2`/`3`), `segment_brain_tissues()` (`scikit-learn` 3-class `GaussianMixture` with Gaussian spatial smoothing prior `beta`, or DIPY `TissueClassifierHMRF`), and `create_eroded_tissue_masks()` (strict `P >= 0.96` thresholding + 1-voxel 6-connectivity `binary_erosion` requiring mandatory anatomical `reference_t1w_img`).
- **`src/preprocessing/registration.py` (925 lines):** `generate_functional_reference()`, `register_epi_to_t1w()` (DIPY 6-DOF `RigidTransform3D` + MI `32` bins, `[40, 20, 10]`), `register_t1w_to_mni()` (`AffineTransform3D` 12-DOF `[40, 20, 10]` + DIPY `SymmetricDiffeomorphicRegistration(CCMetric(3), [10, 5], step_length=0.25)`), `compose_transformations()` (`P = M_t1w_to_epi @ M_mni_to_t1w`), `compose_sdc_transform()`, `resample_4d_bold()` (single-step volume-by-volume `map_coordinates` pullback combining motion + SDC + coreg + SyN), and `resample_mask_to_target()` (nearest-neighbor).
- **`src/preprocessing/nuisance.py` (325 lines):** `extract_acompcor_components()` (checks BOLD/WM/CSF affine alignment, standardizes eroded WM+CSF voxels, `PCA(n_components=5, random_state=42)`), `build_confound_matrix()` (exact `31` columns: `24` Friston + `5` aCompCor + `2` linear/quadratic trends; full-rank & SVD condition check), `clean_functional_bold()` (`nilearn.image.clean_img` simultaneous GLM regression + `[0.01, 0.10] Hz` bandpass with `detrend=False`, `standardize=None`, Nyquist validation). Note: Global Signal Regression (`GSR`) is strictly OFF.
- **`src/preprocessing/qc.py` (551 lines):** `validate_qc_grid_alignment()`, orthogonal multi-planar contour/overlay PNG generators (`coregistration`, `normalization`, `tissue_mask`, `parcellation`) without implicit resampling, and `compute_registration_qc_metrics()`.

#### `src/parcellation/`, `src/features/`, `src/integration/`, `src/dashboard/`
- **`src/parcellation/extractor.py` (261 lines):** `verify_canonical_cc200_atlas()` (verifies `SHA-256`, `(63, 75, 61)`, `3.0mm`, canonical affine, labels `1..200`), `resolve_censor_volumes()`, `extract_cc200_timeseries()` (`NiftiLabelsMasker(resampling_target=None, standardize=None, detrend=False)` returning `(200, 1+T)` `DataFrame` + `(T, 200)` array; fails on zero-variance ROIs or `< 50` retained volumes).
- **`src/features/connectivity.py` (62 lines):** `get_feature_names()` (`ROI_001__ROI_002`..`ROI_199__ROI_200`), `compute_connectivity_vector()` (`np.corrcoef`, `k=1` upper triangle `19,900` edges, `FISHER_EPSILON = 1e-7` clipping, `np.arctanh`).
- **`src/integration/model_verifier.py` (230 lines):** `verify_and_load_frozen_model()` & `run_frozen_inference()` (symlink defense, SHA-256 pinning, scikit-learn step/attribute contract assertions, zero-refit `predict` & `predict_proba`).
- **`src/dashboard/service.py` (363 lines):** Read-only `DashboardDataService` serving `outputs/dashboard_cohorts`; enforces regex allowlists (`^cohort_[A-Za-z0-9_TZ]+$`, `^sub-synthetic[0-9]{3}$`), refuses symlinks/path traversal, verifies HMAC cohort manifests + `STRICTLY_SYNTHETIC_ONLY`, caps connectivity payload at `8 MiB`, and strips tampered prediction artifacts fail-closed.

#### `configs/`, `scripts/`, `frontend/`, `Dockerfile`, `.github/`
- **`configs/`:** `authorization_register_schema.json` (201 LOC, Draft-07 schema), `research_authorization_register.json` (374 LOC, `REG-NA-A6-001`, 23 items all `PENDING`), `input_validation_config.json` (58 LOC), `preprocessing_config.example.json` (130 LOC), `provenance_schema.json` (241 LOC, requires `pipeline_stages_total >= 22`, `defacing`, `validation_gates` 1–6, SHA-256 `output_checksums`).
- **`scripts/`:**
  - `run_poc_v2.py` (2,184 LOC): Main 23-stage orchestrator, synthetic phantom generator, HMAC manifest engine, `check_safety_guards()`, CLI entrypoint (`--mode synthetic` only, `--atlas-mode`, `--strict-*`, `--defacing-algorithm`, `--enforce-container-memory`, `--model-dir`, `--require-model-inference`).
  - `run_synthetic_cohort.py` (623 LOC): Sequential bounded-memory synthetic batch orchestrator (`MAX_COHORT_SIZE = 20`, `VALID_COHORT_PROFILES = ("standard", "pilot_n6")` with `PILOT_N6_PROFILES`, HMAC cohort manifest & resume/retry integrity).
  - `serve_dashboard.py` (1,218 LOC): Stdlib `ThreadingHTTPServer` bound to `127.0.0.1:8765`, loopback-only Host/Origin check, strict CSP (`default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'`), REST APIs (`/api/health`, `/api/authorization`, `/api/authorization/readiness`, `/api/pilot/readiness`, `/api/pipeline/verification`, `/api/intake/sessions*`, `/api/runs*`).
  - `validate_step3_pipeline.py` (498 LOC), `validate_step4_slice_timing.py` (1,644 LOC), `validate_step5_sdc.py` (1,106 LOC), `validate_mni152_syn_registration.py` (445 LOC): Reproducible scientific validation harnesses storing generated NIfTIs strictly outside Git.
  - `docker_run_synthetic.sh` (120 LOC) & `verify_container_memory.sh` (93 LOC): Docker `--memory=2560m --memory-swap=2560m --network none` launcher and cgroup/OOM verification script.
  - `ci_test_summary.py` (319 LOC), `check_environment.py` (38 LOC), `run_single_scan_poc.py` (295 LOC — rejected V1 kept fail-closed behind `ResearchAuthorizationGate` as adversarial regression target).
- **`Dockerfile` & Dependencies:** `FROM python:3.11-slim`, sets single/dual-thread BLAS (`OMP/OPENBLAS/MKL/NUMEXPR=2`), creates unprivileged user `neuro`, installs `requirements-lock.txt` (`54` pinned lines: `numpy==2.4.6`, `scipy==1.17.1`, `pandas==3.0.6`, `nibabel==5.4.2`, `nilearn==0.14.1`, `dipy==1.12.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `jsonschema==4.26.0`, `pytest==9.2.0`, `pytest-cov==7.1.0`). Notice **`Dockerfile` does NOT install FSL, AFNI, `dcm2niix`, or `pydeface`**.
- **CI/CD (`.github/workflows/ci.yml`):** Three jobs on `push`/`pull_request` to `main`: `test` (`py_compile`, `node --check frontend/app.js`, `docker build` + `./scripts/verify_container_memory.sh`, `pytest tests/ --cov=src`, `pytest tests/integration/test_runner_poc_v2_synthetic.py --cov=scripts.run_poc_v2`, `ci_test_summary.py` artifact upload), `dependency-audit` (`pip-audit -r requirements-lock.txt`), and `repo-hygiene` (checks zero tracked `.dcm`, `.nii`, non-atlas `.nii.gz`, `.env`, `.pem`, and zero `/Users/` strings in tracked files). *Minor gap on branch:* `.github/workflows/ci.yml:L34` runs `node --check frontend/app.js` only, not yet `workbench.js` / `pilot-readiness.js` added on `fix/dashboard-pilot-warning`.

---

## 3. Complete MRI Processing Pipeline (Stage-by-Stage Audit)

> **Critical Audit Distinction:** `scripts/run_poc_v2.py` executes Stages 1–23 end-to-end **on synthetic phantoms only**. Upstream DICOM/BIDS intake lives separately in `src/intake/service.py`. Documentation discrepancies exist in older reports (`PHASE_A_9_SYNTHETIC_END_TO_END_REPORT.md` says `19-stage`, `STEP4_*` says `21-stage`, `STEP5_*` says `22-stage`, and `STEP6_DEFACING_DESIGN.md` says `Stage 8` for defacing, whereas actual `scripts/run_poc_v2.py` runs **23 stages** with defacing at **Stage 7**).

### 1. Raw MRI / DICOM Ingestion
- **Scientific Purpose:** Stage raw clinical/scanner exports safely outside version control with tamper-evident integrity digests before inspection or conversion.
- **Input / Output:** Uploaded files/ZIPs (`<= 2 GiB` Content-Length stream, ZIP slip/symlink blocked) -> `~/NeuroADHD_Data/staged_sessions/<session_id>/uploaded/` + atomic `manifest.json` (`SHA-256` per file).
- **Libraries / Code:** Python stdlib (`zipfile`, `hashlib`, `tempfile`, `os.replace`) in `src/intake/service.py` (`create_session`, `upload_file`, `_extract_zip`, `_verify_staged_files`).
- **Validation Checks:** Filename sanitization, symlink prohibition, path containment (`relative_to`), uncompressed size limits, per-file SHA-256 re-verification.
- **Status:** `COMPLETED` (local intake API & unit/integration tested; **not used on real human scans due to downstream gate lock**).

### 2. DICOM Validation & Series Inspection
- **Scientific Purpose:** Identify anatomical T1w and resting-state functional BOLD series (`SeriesNumber`/`SeriesDescription`/tr/volumes) and flag ambiguous series prior to BIDS conversion without touching NIfTI/JSON targets permanently.
- **Input / Output:** Staged DICOM tree -> `dicom_inspection` JSON record in session manifest classifying candidate `T1w`, `BOLD`, `localizer/skip`, or `ambiguous`.
- **Libraries / Code:** `dcm2niix -b y -n` / `dcm2niix` inspection subprocess in `src/intake/service.py` (`_is_dicom_file` checking `DICM` magic bytes or DICOM keywords, `_find_dicom_directory`, `inspect_dicom_series`, `_classify_series`, `_parse_n1_stdout`).
- **Validation Checks:** Confirms `dcm2niix` on `PATH` (present on local host at `/opt/homebrew/bin/dcm2niix`), checks series ambiguity (`confirm_ambiguous` guard), redacts paths/secrets.
- **Status:** `COMPLETED` (tested with mocked/synthetic DICOM tests; untested on real multi-vendor clinical archives on this host).

### 3. DICOM-to-BIDS Conversion
- **Scientific Purpose:** Deterministic conversion of authorized T1w + BOLD series into BIDS-compliant `.nii.gz` and `.json` sidecars with normalized orientation/metadata.
- **Input / Output:** Inspected `dicom_dir` + explicit `conversion_spec` -> `~/NeuroADHD_Data/neuroadhd_bids/sub-*/[ses-*/]{anat,func}/` + downloadable ZIP.
- **Libraries / Code:** `dcm2niix -z y -b y -ba y -n <series>` + `gzip`/`shutil` in `src/intake/service.py` (`_enforce_dicom_conversion_authorization`, `convert_dicom_to_bids`).
- **Validation Checks:** Fail-closed `_enforce_dicom_conversion_authorization(raw_subject)` requires exact `dataset_id` match in `research_authorization_register.json`, `APPROVED` non-expired status, `dicom_conversion` permission, valid HMAC-SHA256 signature, and clean `PROHIBITED_BYPASS_ENV_VARS`. Post-conversion runs `_validate_bids_output()`.
- **Status:** `COMPLETED` (software implementation & fail-closed gate tests verified; **runtime real-data conversion blocked until authorization exists**).

### 4. BIDS Dataset Organization
- **Scientific Purpose:** Standardize scanner outputs into predictable BIDS hierarchy for downstream reproducibility (`BIDS 1.8.0`).
- **Input / Output:** Converted or uploaded NIfTI/JSON -> `dataset_description.json` + `sub-*/[ses-*/]{anat/*_T1w.nii.gz, func/*_task-rest_bold.nii.gz}` (plus optional external `fmap/` and `derivatives/`).
- **Libraries / Code:** `src/intake/service.py` (`convert_dicom_to_bids`, `validate_scan_session`, `create_bids_session_zip`) and `src/validation/bids_validator.py` (`BIDSInputValidator` validating against `configs/input_validation_config.json`). Pipeline Stage 1 (`run_poc_v2.py:L987`).
- **Validation Checks:** `BIDSInputValidator` enforces `RepetitionTime in [0.5, 5.0]s` and `TaskName` containing `"rest"`; `run_poc_v2.py` Stage 1 verifies `4D` BOLD `t_vol >= 50`, spatial dims `>= (32, 32, 15)` (or canonical/phantom bounds), finite arrays, and BIDS naming/sidecars.
- **Status:** `COMPLETED` for `anat` + `func` + synthetic `fmap`; **Note:** `convert_dicom_to_bids()` does **not** automatically convert `fmap/` DICOM series or generate `participants.tsv` / `phenotype/`.

### 5. Participant Metadata and Phenotype Handling
- **Scientific Purpose:** Separate clinical/radiology documents from imaging inputs, strip direct PHI identifiers (`PatientName`, `MRN`, `DOB`, etc.), and avoid feeding unblinded diagnostic metadata into connectivity preprocessing.
- **Input / Output:** Optional `participants.tsv`, BIDS sidecar JSONs, and standalone `kind="report"` PDF/image uploads -> sanitized copies in `derivatives/defaced/<sub-id>/metadata_sanitized/` or extracted `.txt` in `staged_sessions/<id>/reports/`.
- **Libraries / Code:** `src/preprocessing/defacing.py` (`audit_metadata_identifiers`, `sanitize_metadata` retaining scientific keys listed in Section 5 of `STEP6_MRI_DEFACING_AND_ANONYMIZATION.md`); `src/intake/service.py` (`process_report_session`, calling `pdftotext` or `pdftoppm`+`tesseract`).
- **Validation Checks:** Zero raw identifier value logging (`raw_identifier_values_logged = false`), original files verified unchanged via SHA-256, radiology report notice stating reports are *never used as fMRI input*.
- **Status:** `PARTIALLY COMPLETED` — metadata identifier auditing/sanitization and isolated report staging work cleanly, **but no phenotype ingestion schema (`age`, `sex`, `site`, `ADHD` labels) or `participants.tsv` generator exists** in `RawMRI-PipeLine` (downstream phenotypic fusion occurs in the sibling ML repo). Additionally, `dicom_header_phi_removed = false` explicitly acknowledges upstream DICOM header scrubbing is separate.

### 6. Defacing and Privacy Protection (Pipeline Stage 7, `DEC-DEF-03`)
- **Scientific Purpose:** Remove recognizable facial contours (eyes, nose, jaw) from high-resolution 3D anatomical T1w volumes before brain extraction, registration, and QC rendering to prevent facial reconstruction attacks.
- **Input / Output:** Raw 3D `*_T1w.nii.gz` -> `derivatives/defaced/<sub-id>/anat/<sub-id>_desc-defaced_T1w.nii.gz` + optional facemask (only if generated) + sanitized metadata + `defacing_quarantine_report.json` on failure. Accepted defaced T1w routes into Stages 8–13 & 22.
- **Libraries / Code:** `src/preprocessing/defacing.py` (`detect_defacing_software`, `compute_quickshear_face_mask`, `apply_quickshear_defacing`, `run_defacing`, `validate_defaced_output`, `evaluate_privacy_export_gate`, `run_anatomical_defacing_and_privacy`).
- **Validation Checks:** Pre/post SHA-256 immutability on raw `T1w`; shape/affine/qform/sform/finiteness preservation; brain retention `>= 0.99` and mask Dice `>= 0.95`; Quickshear tangent plane invariant (`0.0` brain voxel loss relative to input mask, `idempotent = True`); mandatory `manual_visual_review_required = true`.
- **Status:** `PARTIALLY COMPLETED` — **pure-Python Quickshear (`--defacing-algorithm quickshear`) is fully implemented and tested (`880`-line unit suite + E2E routing)**, whereas **`pydeface` / FSL `flirt` are NOT installed on host** (`SKIPPED_TOOL_UNAVAILABLE` by default when auto-probing CLI tools, mocked only via `defacing_runner`). 4D BOLD scans are intentionally **not** defaced, and Quickshear safety is bounded by brain mask accuracy.

### 7. Slice Timing Correction — STC (Pipeline Stage 3, `DEC-STC-01`)
- **Scientific Purpose:** Compensate for interleaved/sequential 2D slice acquisition offsets across a `TR` prior to any spatial resampling, aligning all slices to temporal reference `TR / 2.0`.
- **Input / Output:** Raw 4D BOLD `(X, Y, Z, T)` + `*_bold.json` (`RepetitionTime`, `SliceTiming`, `SliceEncodingDirection`) -> immutable derivative `derivatives/*_desc-stc_bold.{nii.gz,json}` preserving all `T` volumes (`AutomaticBoundaryVolumeRemovalApplied = false`).
- **Libraries / Code:** `SciPy` (`CubicSpline`, `make_interp_spline`, `rfft`/`irfft`) and `nibabel` in `src/preprocessing/slice_timing.py` (`validate_slice_timing_metadata`, `_odd_reflect_pad_series`, `_interpolate_slice_series`, `correct_slice_timing_with_report`, `write_slice_timing_derivative`). Runs in Stage 3 (`run_poc_v2.py:L1051`), strictly **after** Stage 2 raw motion estimation and **before** Stage 5/14 spatial resampling.
- **Validation Checks:** Validates `0 <= SliceTiming < TR`, rejects conflicts between `SliceEncodingDirection` and NIfTI header `slice_dim`, guards against `SliceTimingCorrected=True`, skips simultaneously acquired slices, never fabricates timings from `TR` (`SKIPPED_MISSING_METADATA` or `SKIPPED_UNKNOWN_SLICE_AXIS`; fail-closed under `--strict-slice-timing`), applies `4-TR` C1 odd-point reflection + `extrapolate=False` reducing boundary operator $\|w\|_1$ by `2.87x`, and records 5-region boundary risk indices `[0..4, T-5..T-1]`.
- **Status:** `PARTIALLY COMPLETED` — pure-Python SciPy STC is thoroughly validated mathematically and on synthetic `37x240` volumes (`97%` RMSE drop), **but external `AFNI 3dTshift` / `FSL slicetimer` cross-check has never run** because both binaries are absent.

### 8. Susceptibility Distortion Correction — SDC (Pipeline Stage 4, `DEC-SDC-02`)
- **Scientific Purpose:** Estimate geometric EPI warping along the phase-encoding axis caused by $B_0$ magnetic field inhomogeneities (orbitofrontal/temporal lobes) for single-step pullback unwarping.
- **Input / Output:** BOLD + sidecar (`PhaseEncodingDirection`, `TotalReadoutTime` or `EffectiveEchoSpacing`/`ReconMatrixPE`) + BIDS `fmap/` -> `displacement_vox` `(X, Y, Z, 3)` + `*_desc-sdc_fieldmap.nii.gz`, `*_desc-sdc_qc.png`, `*_desc-sdc_report.json`.
- **Libraries / Code:** `NumPy`, `SciPy` (`map_coordinates`, `gaussian_filter`), optional subprocess wrapper for `topup` in `src/preprocessing/susceptibility_distortion.py` (`discover_sdc_inputs`, `validate_sdc_metadata`, `select_topup_config`, `field_hz_to_displacement`, `validate_displacement_field`, `run_susceptibility_distortion_correction`). Executed at Stage 4 (`run_poc_v2.py:L1161`).
- **Validation Checks:** Strict `B0FieldSource`/`B0FieldIdentifier` > `IntendedFor` matching (rejects ambiguous associations); rejects scanner-space strings (`AP`/`PA`); enforces opposite PE polarities across `{BOLD + fieldmaps}` (PR #21 fix); odd-slice `odd_dimension_safe_subsamp1` `[1,1,1,1]`; Jacobian invertibility (`J > 0`, `folding_voxel_count == 0`); post-SDC Stage 12 QC gate (`ncc_after >= ncc_before`, else `REJECTED_QC_DEGRADED`).
- **Status:** `PARTIALLY COMPLETED` — direct calibrated `Hz`/`rad/s` fieldmap unwarping is implemented and synthetically validated (`12` PE/unit combos, `max TRE 0.0508 mm`, `+11.48` sharpness gain), **but FSL `topup`, `prelude`, and `fugue` are NOT installed**, so PEPOLAR spin-echo (`*_epi`) and phase-difference (`*_phasediff`) execution paths skip (`SKIPPED_TOOL_UNAVAILABLE`) on host and are only verified via mock runners. Also `fieldmap_less_syn` intentionally refuses unvalidated SyN-b0 (`SKIPPED_UNSUPPORTED_METHOD`), and alignment uses header affines rather than magnitude registration.

### 9. Motion Correction & Raw Parameter Estimation (Pipeline Stages 2 & 5)
- **Scientific Purpose:** Measure head motion (`6-DOF` translations/rotations + Power `FD`) strictly from raw, unresampled BOLD (avoiding STC/SDC interpolation bias) and align native functional frames solely for temporal mean EPI estimation.
- **Input / Output:** Raw 4D BOLD `(X, Y, Z, T)` -> `List[AffineMap]` (len `T`), `motion_parameters.tsv` `(T, 6)`, `framewise_displacement.tsv` `(T, 1)` (Stage 2); temporary motion-aligned native STC BOLD (Stage 5).
- **Libraries / Code:** `DIPY` (`AffineRegistration`, `RigidTransform3D`, `MutualInformationMetric(32)`) + `SciPy` (`map_coordinates`) in `src/preprocessing/motion.py` (`estimate_motion_parameters`, `apply_motion_transforms`, `compute_framewise_displacement`).
- **Validation Checks:** Stage 2 bit-identical invariance verified with/without STC and with/without SDC (`motion_identical_with_vs_without_sdc = true`); synthetic phantom recovery errors `< 0.01 mm` translation (note known angular quantization floor `0.10–0.15 deg` on coarse `3mm` grids and mean-volume leverage bias for short scans `T < 10`).
- **Status:** `COMPLETED` (for synthetic evaluation; real pediatric ADHD high-motion robustness remains unassessed).

### 10. Functional Reference Generation (Pipeline Stage 6)
- **Scientific Purpose:** Compute a clean 3D functional EPI template and brain mask for downstream EPI-to-T1w coregistration.
- **Input / Output:** Stage 5 motion/SDC-aligned native STC BOLD -> `mean_epi` 3D NIfTI + `epi_mask` binary 3D NIfTI.
- **Libraries / Code:** `nilearn.masking.compute_brain_mask(mask_type="epi")` with 20th-percentile fallback in `src/preprocessing/registration.py:generate_functional_reference()` (`run_poc_v2.py:L1233`).
- **Validation Checks:** 4D dimensionality check, fallback resilience on low-contrast synthetic phantoms.
- **Status:** `COMPLETED` (synthetic).

### 11. Anatomical Brain Extraction, Segmentation & Standard-Space Registration (Pipeline Stages 8–15)
- **Scientific Purpose:** Skull-strip and segment the (defaced) T1w image to obtain clean WM/CSF noise masks, coregister EPI to T1w, normalize T1w to MNI152 `3mm` space (`SyN`), and execute a **single-step composed pullback resampling** of unresampled STC BOLD directly onto the canonical `CC200` `(63, 75, 61)` grid.
- **Input / Output:**
  - *Stages 8–11 (`segmentation.py`, `run_poc_v2.py:L1287-1311`):* Defaced 3D T1w -> `median_otsu` brain/mask -> log-polynomial bias-corrected T1w -> 3-class GMM (`CSF`/`GM`/`WM` prob maps) -> `P >= 0.96` threshold + 1-voxel eroded WM & CSF masks.
  - *Stages 12–15 (`registration.py`, `run_poc_v2.py:L1326-1427`):* `6-DOF` rigid `register_epi_to_t1w()` -> `12-DOF` affine + DIPY `SyN` `register_t1w_to_mni()` -> `compose_transformations()` + optional `compose_sdc_transform()` -> `resample_4d_bold()` (`linear` pullback on unresampled STC BOLD) -> `resample_mask_to_target()` (`nearest` on eroded WM/CSF masks).
- **Validation Checks:** Validation Gate 3 (atlas geometry), Gate 4 (resampled 4D shape `(63, 75, 61, T)` and affine `atol=1e-4`), mandatory T1w reference matching in mask erosion, Jacobian `det(J) > 0` in `SyN` landmark tests (`max TRE 0.198 mm` forward COM), single-step memory streaming `< 2.50 GB` (`gc.collect()`).
- **Status:** `COMPLETED` (synthetic & landmark-verified; **unvalidated on real heterogeneous multi-site pediatric T1w/EPI scans**).

### 12. Confound Assembly & Nuisance Regression (Pipeline Stages 16–19a)
- **Scientific Purpose:** Construct and regress out physiological noise (cardiac/respiratory fluctuations in eroded WM/CSF) and residual head-motion/scanner-drift artifacts without removing global neuronal signal (`GSR OFF`).
- **Input / Output:** Standardized BOLD `(63, 75, 61, T)` + eroded MNI WM/CSF masks + Stage 2 `motion_params` -> `confounds.tsv` `(T, 31)` + `confound_report.json` (`matrix_rank`, SVD `condition_number`).
- **Libraries / Code:** `scikit-learn` (`PCA(n_components=5, random_state=42)`) + `NumPy`/`pandas` + `nilearn.image.clean_img(..., detrend=False, standardize=None)` in `src/preprocessing/nuisance.py` (`extract_acompcor_components`, `build_confound_matrix`, `clean_functional_bold`; Stages 16–19 at `run_poc_v2.py:L1441-1471`).
- **Validation Checks:** Strict affine alignment check (`atol=1e-4`) between BOLD and WM/CSF masks; exact `31`-column verify (`24` Friston + `5` aCompCor + `2` linear/quadratic polynomial trends); full-rank & finite SVD condition checks (`collinear_warning` if `cond > 1e6`).
- **Status:** `COMPLETED` (matches historical `C-PAC 0.3.9.1` `compcor5 + Friston-24 + quadratic detrend + global0` strategy conceptually; numerical equivalence on real scans untested).

### 13. Temporal Bandpass Filtering (Pipeline Stage 19b)
- **Scientific Purpose:** Retain low-frequency resting-state BOLD fluctuations (`0.01 – 0.10 Hz`) simultaneously with confound orthogonalization (preventing filter-reintroduced nuisance variance).
- **Input / Output:** Confounds `(T, 31)` + resampled 4D BOLD `(63, 75, 61, T)` -> `cleaned_bold` `(63, 75, 61, T)`.
- **Libraries / Code:** `nilearn.image.clean_img(..., low_pass=0.10, high_pass=0.01, t_r=tr, ensure_finite=True)` inside `clean_functional_bold()`.
- **Validation Checks:** Rejects `TR` outside `[0.5, 5.0] s`, validates `0 < low_cutoff < high_cutoff < Nyquist (0.5 / TR)`, verifies zero NaNs/Infs before and after filtering.
- **Status:** `COMPLETED` (synthetic & unit tested).

### 14. CC200 Atlas-Based ROI Parcellation (Pipeline Stage 20)
- **Scientific Purpose:** Aggregate voxel-level cleaned BOLD signals into regional mean time series across the exact `200` Craddock parcels expected by `NeuroADHD`.
- **Input / Output:** `cleaned_bold` `(63, 75, 61, T)` + `data/atlases/cc200_roi_atlas.nii.gz` -> `roi_CC200.csv` `(200, 1 + T_retained)` + `signals` `(T_retained, 200)`.
- **Libraries / Code:** `nilearn.maskers.NiftiLabelsMasker(resampling_target=None, standardize=None, detrend=False)` in `src/parcellation/extractor.py` (`verify_canonical_cc200_atlas`, `resolve_censor_volumes`, `extract_cc200_timeseries`; `run_poc_v2.py:L1481`).
- **Validation Checks:** Cryptographic `SHA-256` atlas check (`9467afce...`), exact `(63, 75, 61)` / `3mm` / affine match (`resampling_target=None` prevents silent reslicing), exactly `200` contiguous labels `1..200`, `T_retained >= 50`, zero NaNs/Infs, and `constant_rois == 0` (`gate5_roi_coverage == PASSED`). Explicit `censor_volumes` option drops bad frames **after** continuous-TR bandpass.
- **Status:** `COMPLETED` (synthetic & deterministic).

### 15, 16 & 17. Functional Connectivity Matrix, Fisher-z Transform & Feature Vector (Pipeline Stage 21)
- **Scientific Purpose:** Compute pairwise functional connectivity across all unique ROI pairs, stabilize correlation sampling variance via inverse hyperbolic tangent ($\operatorname{arctanh}$), and flatten into the canonical `19,900`-edge feature vector.
- **Input / Output:** `signals` `(T_retained, 200)` -> `features_19900_fisher_z.npy` `(19900,)` & `.csv` (`feature_name,fisher_z`).
- **Libraries / Code:** `NumPy` (`np.corrcoef`, `np.triu_indices(200, k=1)`, `np.clip`, `np.arctanh`) in `src/features/connectivity.py` (`compute_connectivity_vector`, `get_feature_names`).
- **Validation Checks:** Enforces `T >= 2`, zero-variance ROI rejection (`std == 0`), finite correlation check, matrix symmetrization + `diag=1.0`, boundary clipping `epsilon = 1e-7` (bounding $|z| \le 8.4118$), lexicographic ordering `ROI_001__ROI_002`..`ROI_199__ROI_200` (`gate6_feature_schema_conformance == PASSED`, `historical_concordance_status = "NOT_ASSESSED"`).
- **Status:** `COMPLETED` (`100%` statement coverage; cross-verified to `< 1e-7` against textbook reference and `4.93e-10` against C-PAC CSV formula).

### 18. QC Visuals, Provenance & Export to NeuroADHD ML Classifier (Pipeline Stages 22–23)
- **Scientific Purpose:** Generate human-auditable QC figures, cryptographic provenance/manifests, and optional zero-refit frozen ML inference.
- **Input / Output:** Intermediate volumes + `z_vector` -> 4 QC PNGs (`qc_*.png`), `provenance.json`, `output_manifest.json`, and optional `model_prediction.json` (`predicted_class`, `class_label`, `adhd_probability`, `control_probability`, `refit_performed=False`, `evaluation_mode="SYNTHETIC_DEMONSTRATION_ONLY"`).
- **Libraries / Code:** `matplotlib` (`qc.py`), `jsonschema` (`configs/provenance_schema.json`), `hmac` (`run_poc_v2.py:L1505-1900`), `joblib`/`scikit-learn` (`src/integration/model_verifier.py`).
- **Validation Checks:** Validates all 6 `ValidationGates`, checks output SHA-256 digests, verifies `NEUROADHD_MODEL_DIR` artifacts against hardcoded SHA-256 checksums (`228d3f01...` and `d8eb23eb...`) and exact `SelectKBest` `100` indices + `RandomForestClassifier` hyperparameters.
- **Status:** `PARTIALLY COMPLETED` — Feature export (`roi_CC200.csv`, `features_19900_fisher_z.*`) and schema/HMAC contracts are **`COMPLETED`**, while live ML inference via `NEUROADHD_MODEL_DIR` is **environment-dependent (`2` skipped unit tests + `5` skipped Docker tests locally)** and real-data clinical export/integration remains **`BLOCKED`**.

---

## 4. Data Governance and Authorization

The governance subsystem is engineered around **defense-in-depth fail-closed blocking**: real participant execution cannot happen silently or via a single flag flip.

### 4.1 Governance & Authorization Architecture
1. **Layer 1 — Runtime Cryptographic Register (`ResearchAuthorizationGate`, `configs/research_authorization_register.json`):**
   - Register ID `REG-NA-A6-001`, validated against JSON Draft-07 schema `configs/authorization_register_schema.json`.
   - Tracks **`23` required items** across three domains:
     - `supervisor_decisions` (`12` items): `SUP-DEC-001..012` (clinical disclaimer, scope limits, frozen ML contract, pilot selection, site heterogeneity rules, etc.).
     - `institutional_legal` (`5` items): `AUTH-IEC-01` (IEC approval), `AUTH-DUA-02` (INDI/NITRC ADHD-200 DUA), `AUTH-DSU-03`, `AUTH-SUA-04`, `AUTH-DPP-05` (DPDP Act 2023 / Rules 2025 `G.S.R. 846(E)`).
     - `operational_safeguards` (`6` items): `SAFE-DEID-01`, `SAFE-FACE-02`, `SAFE-STOR-03`, `SAFE-CONT-04`, `SAFE-AUD-05`, `SAFE-PILOT-06`.
   - **`NON_EXEMPT_REQUIREMENTS` guard:** `AUTH-IEC-01`, `AUTH-DUA-02`, `SAFE-DEID-01`, `SAFE-FACE-02`, and `SAFE-STOR-03` can **never** be marked `NOT_APPLICABLE`.
   - **Current State:** `23 / 23` items = `PENDING`, `real_data_authorized = false`, `execution_policy = "STRICTLY_SYNTHETIC_ONLY"`, `overall_authorization_state = "NOT_AUTHORIZED"`. Dataset entry `AUTH-DS-SUB01-001` (`sub-01`) = `PENDING`, `cryptographic_signature = null`.

2. **Layer 2 — Documentary Evidence Validator (`AuthorizationEvidenceValidator`, `src/validation/authorization_evidence.py`):**
   - Bridges human PDFs/letters and CSV tracker (`docs/governance/APPROVAL_TRACKER.csv`, `GOV-APP-001..012`, all `12/12` `PENDING`) into the runtime gate via `enforce_before_data_access()`.
   - Rejects documents containing draft banners (`"DRAFT — NOT SUBMITTED — NOT APPROVED"`), placeholder tokens (`[INSTITUTION_NAME]`, `[IEC_NAME]`, `[PI_NAME]`, `[DPO_NAME]`), non-approval statuses (`DRAFT`, `REQUEST_EMAIL`, `SELF_GENERATED_PDF`, `SUBMITTED`, `PENDING`), expired dates, or prospective/retrospective tier mismatches.
   - Tracks `9` formal states (`NOT_AUTHORIZED` -> `PENDING_EVIDENCE` -> `EVIDENCE_INCOMPLETE` -> `READY_FOR_AUTHORIZATION_REVIEW` -> `AUTHORITY_VERIFICATION_PENDING` -> `APPROVED_SCOPED`, or `EXPIRED`/`REVOKED`/`REJECTED`).

3. **Layer 3 — HMAC/Signature & Anti-Bypass Controls:**
   - **Dataset HMAC-SHA256:** `ResearchAuthorizationGate.verify_dataset_authorization()` serializes `CANONICAL_DATASET_FIELDS` deterministically, requires `NEUROADHD_HMAC_KEY` (or `NEUROADHD_INTEGRITY_KEY`) from environment with no hardcoded secret fallback (except an ephemeral in-memory secret in `serve_dashboard.py` when running UI synthetic cohorts), and compares digests with `hmac.compare_digest()`.
   - **Synthetic Manifest HMAC:** `run_poc_v2.py` and `run_synthetic_cohort.py` sign/verify synthetic input bundles (`synthetic_integrity_manifest.json`) and output manifests (`cohort_manifest.json`) to detect accidental file swap or corruption.
   - **Bypass Rejection:** `check_for_bypass_attempts()` raises `AuthorizationBypassAttemptError` on any truthy match (case-insensitive) for `8` prohibited env vars (`NEUROADHD_ALLOW_REAL_SCANS`, `NEUROADHD_BYPASS_AUTH_GATE`, `NEUROADHD_BYPASS_SAFETY`, `NEUROADHD_OVERRIDE_SAFETY`, `NEUROADHD_FORCE_REAL_DATA`, `NEUROADHD_DISABLE_AUTH_GATE`, `NEUROADHD_AUTH_OVERRIDE`, `NEUROADHD_BYPASS_IEC`).
   - **Path & Keyword Guards:** `check_safety_guards()` in `run_poc_v2.py` blocks `allow_real_scans=True`, clinical subject/path keywords (`peking`, `kki`, `nyu`, `adhd200`, `abide`, etc.), symlinks, and missing manifests **before loading MRI voxels**. `run_single_scan_poc.py` (V1) calls `auth_gate.check_execution_allowed(requested_mode="real", allow_real_scans=True)` and immediately raises `AuthorizationDeniedError`.

4. **Privacy, Defacing, Audit Logs & Reproducibility:**
   - **External Data Storage:** `src/intake/service.py` stores uploads/DICOMs/BIDS outside Git in `~/NeuroADHD_Data` (`0o700` dirs, `0o600` files); `.github/workflows/ci.yml` fails if `.dcm`, `.nii`, non-atlas `.nii.gz`, `.env`, `.pem`, or `/Users/` strings enter Git.
   - **De-Identification & Defacing:** Stage 7 strips direct PII fields from derivative metadata copies without logging raw values (`raw_identifier_values_logged = false`), applies Quickshear T1w defacing with mandatory manual QC review (`manual_visual_review_required = true`), and refuses `"ANONYMIZED"` labels (`PRIVACY_READY_FOR_REVIEW` instead).
   - **Audit Logs:** `ResearchAuthorizationGate.record_audit_event()` rejects newline/null control characters (`\n`, `\r`, `\x00`) and clinical keywords to prevent log injection and PHI leakage.
   - **Provenance & Reproducibility:** Pinned `requirements-lock.txt`, Docker non-root container (`--network none`, `--memory=2560m`), `configs/provenance_schema.json`, deterministic seeds (`0.0` numeric diff across synthetic runs).

### 4.2 `STRICTLY_SYNTHETIC_ONLY` Mode & Unlock Prerequisites
**Why Real-Data Processing Is Locked:**
Real MRI processing (`--mode real`, `--allow-real-scans`, and `convert_dicom` for clinical IDs) is locked because zero institutional approvals exist (`23 / 23` items and `12 / 12` `GOV-APP` sign-offs are `PENDING`), external neuroimaging tools needed for clinical defacing/distortion cross-checking (`pydeface`, `topup`, `prelude`, `fugue`, `3dTshift`) are unverified/absent on host, historical C-PAC concordance is `NOT_ASSESSED`, and real-data execution in `run_poc_v2.py` CLI (`choices=["synthetic"]` only) is deliberately not exposed yet.

**Exact Prerequisites Before Real MRI Data May Be Processed:**
1. **Institutional & Ethics Clearance:** Complete non-draft protocol (`DOC-GOV-PROT-001`), obtain DHR NECRBHR-registered IEC approval/waiver (`AUTH-IEC-01`) + institutional/HoD authorization + named PI/Supervisor/DPO/Custodian (`GOV-APP-001..004`), and execute/archive the INDI/NITRC ADHD-200 DUA (`AUTH-DUA-02`) + reconcile `153` vs `114/134` cohort manifests.
2. **Privacy, Security & Runtime Tooling:** Obtain DPO DPDP (`G.S.R. 846(E)`) ruling, encrypted storage attestation (`AES-256`, retention/NIST 800-88 wipe SOP), and install/validate external clinical binaries (`pydeface` + FSL `flirt`/`topup`/`prelude`/`fugue`, `3dTshift`) inside the isolated container/host.
3. **Register Population & Cryptographic Signing:** Update `configs/research_authorization_register.json` checklist items from `PENDING` to verified statuses with genuine SHA-256 evidence digests, generate an operator HMAC key (`NEUROADHD_HMAC_KEY`), sign scoped dataset/participant records (`AUTH-DS-*`, strictly scoped `<= 6` participants for the `N=6` pilot), verify `AuthorizationEvidenceValidator.evaluate_evidence_package()` passes `APPROVED_SCOPED`, and unlock real-mode execution in `scripts/run_poc_v2.py` with mandatory `--strict-slice-timing`, `--strict-sdc`, `--strict-defacing`, and `--require-export-ready`.

---

## 5. Testing and Quality Assurance

### 5.1 Live Re-Executed Test & Coverage Metrics (`fix/dashboard-pilot-warning`, `43905f0`)
Commands executed read-only inside the repository virtual environment (`Python 3.11.15`, `pytest 9.2.0`):
```bash
./.venv/bin/pytest --collect-only -q
NEUROADHD_HMAC_KEY="local_test_key" ./.venv/bin/pytest tests/ --cov=src --cov-report=term-missing -rs -q
```
- **Total Collected:** **`531`** tests across **`34`** test files (`24` unit files = `404` tests; `9` integration files = `113` tests; `1` security file = `14` tests).
- **Execution Result:** **`524` passed, `7` skipped, `0` failed** in `268.85s` (`0:04:28`).
- **Exact Reasons for All 7 Skipped Tests (Environment-Dependent, Not Silent Failures):**
  1. `tests/integration/test_container_model_integration.py` (`5` skipped): `"Docker daemon is not running or 'neuro_adhd_pipeline:v2' image is not built."`
  2. `tests/unit/test_phase_a4_model_compatibility.py` (`2` skipped — Cases H & I): `"NEUROADHD_MODEL_DIR is not set or artifacts are unavailable."`
- **Branch Comparison Note:** On `main` (`1bce052`), `test_13_dashboard_pilot_readiness_endpoint_and_ui_warnings` fails because UI changes on `main` removed the fail-closed `REAL-DATA PILOT BLOCKED` warning; on `fix/dashboard-pilot-warning` (`43905f0`), that warning was restored, inline CSS/JS were extracted for strict CSP compliance, client-side simulated runs/probabilities (`52.4% / 47.6%`, `Math.sin`) were removed, and all `524` active tests pass.

### 5.2 Measured Statement Coverage Across `src/` (`5,851` Statements, `1,039` Missed -> **`82%`**)
| Module | Statements | Missed | Coverage | Primary Scope Verified |
|---|---:|---:|---:|---|
| `src/features/connectivity.py` | 28 | 0 | **100%** | Pearson corr, upper triangle `19,900`, `arctanh`, constant ROI guard |
| `src/preprocessing/qc.py` | 234 | 4 | **98%** | Grid alignment validation, 3-plane contour PNGs, QC metrics |
| `src/validation/bids_validator.py` | 34 | 2 | **94%** | BIDS `bold.json` `RepetitionTime` / `TaskName` validation |
| `src/preprocessing/motion.py` | 101 | 7 | **93%** | 6-DOF rigid estimation, transform application, Power FD, Friston-24 |
| `src/preprocessing/slice_timing.py` | 519 | 46 | **91%** | Metadata/header `slice_dim`, 4-TR odd reflection, BIDS STC derivatives |
| `src/preprocessing/nuisance.py` | 106 | 12 | **89%** | 5 aCompCor + Friston-24 (`31` cols, SVD rank), `clean_img` bandpass |
| `src/parcellation/extractor.py` | 98 | 13 | **87%** | Canonical CC200 SHA-256/affine verification, censoring, `roi_CC200.csv` |
| `src/preprocessing/defacing.py` | 849 | 122 | **86%** | Pure-Python Quickshear, quarantine/QC, metadata sanitization, privacy gate |
| `src/validation/authorization_gate.py` | 388 | 59 | **85%** | Register schema, SHA-256 evidence, HMAC-SHA256, anti-bypass, audit trail |
| `src/preprocessing/segmentation.py` | 179 | 30 | **83%** | `median_otsu`, log-poly bias, 3-class GMM (`hmrf` path untested in unit suite), `0.96` erosion |
| `src/preprocessing/susceptibility_distortion.py` | 1,092 | 193 | **82%** | Fieldmap discovery, PE/TRT rules, odd-slice TOPUP config, Jacobian `J>0`, QC gate |
| `src/validation/memory_guard.py` | 70 | 13 | **81%** | Cgroup v1/v2 `2560 MiB` checks & RSS tracking |
| `src/dashboard/service.py` | 241 | 50 | **79%** | Synthetic cohort reader, path/symlink/HMAC enforcement |
| `src/preprocessing/registration.py` | 297 | 68 | **77%** | EPI-T1w rigid, MNI SyN, composed single-step pullback, mask resampling |
| `src/validation/authorization_evidence.py` | 433 | 102 | **76%** | Two-phase documentary validator, draft/placeholder rejection, `N=6` scoping |
| `src/intake/service.py` | 1,065 | 269 | **75%** | Streamed intake, ZIP safety, `dcm2niix` inspection & gated conversion, PDF reports |
| `src/integration/model_verifier.py` | 102 | 49 | **52%** | Frozen SHA-256/architecture verification (live `.joblib` path skipped when `NEUROADHD_MODEL_DIR` unset) |

### 5.3 Test Suite Inventory by Category
| Category | Files / Key Suites | Tests | What Each Suite Validates (Synthetic vs. Governance/Security) |
|---|---|---:|---|
| **Security & Authorization Governance** | `test_phase_a7_adversarial_authorization.py` (14), `test_phase_a6_authorization_gate.py` (16), `test_phase_a4_safety_gate.py` (8), `test_step2_research_authorization_gate.py` (16), `test_step8_authorization_evidence.py` (12), `test_dicom_conversion_gate.py` (11) | **77** | Bypass env vars (`8`), JSON Draft-07 schema, path traversal/symlink substitution, non-exempt `NOT_APPLICABLE` rejection, HMAC tamper detection, `run_single_scan_poc.py` block, audit log injection, Step 8 draft/placeholder/tier/participant scoping, fail-closed `convert_dicom` authorization. *(Uses temp mock registers/keys cleanly without touching repo register.)* |
| **Synthetic Preprocessing & Scientific Math** | `test_susceptibility_distortion.py` (53), `test_slice_timing.py` (52), `test_registration.py` (31), `test_step3_preprocessing_validation.py` (28), `test_segmentation.py` (21), `test_nuisance.py` (18), `test_sdc_step5_1_verification.py` (17), `test_connectivity.py` (16), `test_phase_a9_scientific_hardening.py` (16), `test_scientific_registration_validation.py` (16), `test_defacing.py` (13), `test_qc.py` (10), `test_memory_guard.py` (9), `test_input_validation.py` (6), `test_syn_transform_math.py` (6) | **312** | Analytical STC RMSE & 5-region reflection bounds; all 6 SDC PE directions + mocked `topup`; Jacobian `J>0`; pure-Python Quickshear `0.0` brain loss + idempotency; `31`-col confound SVD rank; `19,900` Fisher-$z$ textbook match; MNI SyN & composed transform landmark math; RSS/cgroup `2.5 GB` guards. *(100% synthetic/mathematical phantoms.)* |
| **E2E Synthetic Pipeline, Cohort & Container** | `test_runner_poc_v2_synthetic.py` (28), `test_pipeline_v2_synthetic.py` (1), `test_synthetic_cohort_runner.py` (8), `test_step9_n6_pilot_readiness.py` (13), `test_container_model_integration.py` (5, *skipped without Docker*), `test_phase_a4_model_compatibility.py` (16, *2 skipped without `NEUROADHD_MODEL_DIR`*) | **71** | Full 23-stage synthetic runs, manifest HMAC fail-closed checks, deterministic repeatability (`0.0` diff), cohort resume/retry integrity, `N=6` synthetic dry-run profile & UI warning gating, frozen model SHA-256 contract. |
| **Intake & Dashboard Web/API/CSP Hardening** | `test_dicom_bids_ingestion.py` (19), `test_intake_service.py` (13), `test_dashboard_server.py` (15), `test_dashboard_service.py` (13), `test_dashboard_authorization_endpoint.py` (3), `test_dashboard_pilot_warning_ui.py` (3), `test_dashboard_ui_hardening.py` (5) | **71** | DICOM inspection & ZIP extraction, BIDS staging, loopback Origin/Host checks, HTTP API routes, strict CSP (`no 'unsafe-inline'`), no client-side fake classifier probabilities (`52.4%`/`47.6%`, `Math.sin`), dynamic verification/defacing/pilot banners. |

### 5.4 Verification of the Previously Reported "284 Passing Tests" Claim
- **Finding:** Searching `README.md`, `docs/`, all tracked files, and full Git history across all branches (`git log --all -G"284.*test|test.*284|284.*pass|pass.*284"`) produced **zero matches** in `NeuroADHD_RawMRI-PipeLine`.
- **Recorded Git Evolution in `README.md`:** Documented historical checkpoints progressed from `206 passed` (Phase A.7 `docs/PHASE_A_7_ADVERSARIAL_TEST_REPORT.md`) -> `343` -> `398` (`405` collected) -> `405` (`412` collected) -> `458` (`465` collected) -> `494` (`501` collected) -> `516` (`523` collected on `main`) -> `519` (`526` collected) -> **`524 passed, 7 skipped, 0 failed` (`531` collected)** measured directly on `fix/dashboard-pilot-warning` (`43905f0`).
- **Verdict:** The figure **`284 passing tests` is obsolete / uncorroborated inside this repository** (likely originating from an external summary slide deck or an intermediate uncommitted Phase A.9/intake checkpoint) and must be superseded by **`524 passed, 7 skipped, 0 failed (531 collected; 82% src/ coverage)`**.

---

## 6. GitHub Development History

- **Current Branch:** `fix/dashboard-pilot-warning` (`7` commits ahead of `origin/main` `1bce052`).
- **Latest Commit:** `43905f0` (*"test(dashboard): add UI hardening checks and update measured README metrics"*, Nov 30, 2026).
- **Working Tree Status:** **Clean** (`git status -s` produces empty output; zero uncommitted changes, zero tags).
- **Local Branches (`25` total):** `main`, `fix/dashboard-pilot-warning` *(checked out)*, `feat/steps-7-9`, `feat/step7-governance-readiness`, `feat/step8-real-data-authorization`, `feat/step9-n6-pilot-readiness`, `feat/step6-defacing`, `feat/step6-mri-defacing`, `feat/stc-sdc-preprocessing`, `feat/step4-slice-timing-correction`, `fix/sdc-step5-1-bugs`, `verify/sdc-step5-1`, `fix/pepolar-bold-polarity`, `feat/dicom-to-bids-ingestion`, `feat/gate-dicom-conversion`, `fix/keep-mri-data-outside-repo`, `ci/github-actions`, `ci/extend-existing-workflow`, `docs/refresh-22-stage`, `docs/refresh-after-dicom-intake`, `fix/audit-cleanup`, `fix/dicom-test-portability`, `fix/doc-numbers-and-paths`, `fix/followup-checks`, `fix/test-env-isolation`. (Remotes also retain `feature/mri-upload-intake`, `feature/neuroadhd-dashboard`, `feature/synthetic-cohort-runner`, `vercel-public-preview`.)

### Milestone Verification from Actual Git Commits

| Date (2026) | Commit Hash | Milestone / Change Verified in Commit Diff |
|---|---|---|
| **Nov 2** | `8dddb5c`, `a54e2d0`, `14ff974`, `7ad0bd2` | **Initial PoC V2 & Phase A.1:** Core `19-stage` synthetic runner (`scripts/run_poc_v2.py`), canonical CC200 atlas decoupling, mandatory HMAC manifests, failure staging isolation. |
| **Nov 2** | `0b333c2`, `cc208ad`, **`303edd4`** | **Phase A.2–A.3.1 (Step 3.1 Security/Deployment):** `Dockerfile`, `verify_container_memory.sh`, OS cgroup `2560 MiB` isolation; **`303edd4`** (*"fix(deployment): resolve Phase A.3.1 audit findings for HMAC policy and canonical affine"*) removed fallback HMAC keys and pinned canonical atlas affine verification. |
| **Nov 2** | `1296038`, `26b9441`, `d6673c4` | **Phase A.4–A.4.2:** `src/integration/model_verifier.py`, read-only `NEUROADHD_MODEL_DIR` frozen classifier contract & Docker integration tests. |
| **Nov 2** | `de3150b`, `0547574`, `4be77d0`, `f637fe2` | **Phase A.6–A.9:** Implemented `ResearchAuthorizationGate`, passed independent adversarial security audit (`14/14`), mathematically hardened motion/registration/CC200 (`<1e-7` diff). |
| **Nov 3–7** | `e2f309d`, `c0aa74d`, `196ca66`, `88d32b6` | **Cohort Runner & Local Dashboard:** Bounded sequential synthetic cohort runner + stdlib loopback server (`:8765`) + `DashboardDataService`. |
| **Nov 7–11** | `9335ab8` *(Step 2)*, `bf21386`, `74acbfc`, **`4a8acac`**, `4676cb5` | **DICOM-to-BIDS & Step 2 Authorization (`verified`):** `9335ab8` introduced Step 2 `ResearchAuthorizationGate` register hardening; `bf21386` added `+1,545` lines for `dcm2niix` inspection/conversion (`src/intake/service.py`); `74acbfc` moved default MRI storage outside Git (`~/NeuroADHD_Data`); **`4a8acac`** fail-closed gated `convert_dicom_to_bids` behind `ResearchAuthorizationGate`; `4676cb5` fixed ZIP root detection & raw isolation. |
| **Nov 11** | `4be44b5` *(Step 3)*, `c6e46ea`, `1ac7e29` | **Step 3 Validation & CI/CD:** Added `validate_step3_pipeline.py` & `validate_mni152_syn_registration.py`; `.github/workflows/ci.yml` configured Python 3.11 pytest, `pip-audit`, and tracked-file hygiene. |
| **Nov 11–12** | `d9f4c95`, `df4653f`, `de7c93c` | **Step 4–4.2 (STC, 21 Stages):** Metadata-driven `DEC-STC-01`, moved motion estimation strictly pre-STC, odd-reflection spline boundaries, composed transform landmarks. |
| **Nov 12–15** | `42036e1`, `05ab478`, `553b839`, **`088bde1`** | **Step 5–5.1 (SDC, 22 Stages) + PR #21 Fix:** BIDS `fmap/` association, Jacobian `J>0`, odd-37 TOPUP `subsamp=1`, post-SDC QC gate, and PR #21 multi-fieldmap PEPOLAR polarity fix including target BOLD PE (`088bde1`). |
| **Nov 13–14** | `f5c4fcd`, **`29b5660`** | **Step 6 (Defacing, 23 Stages):** Stage 7 pure-Python Quickshear defacing, metadata denylist sanitization, privacy export gate, quarantine reports (`src/preprocessing/defacing.py`). |
| **Nov 12–15** | **`9c0b96e`** *(Step 7)*, **`92236fb`** / **`aabb810`** *(Step 8)*, `ba8e53f`, **`f77de35`** *(Step 9)*, `24a1555` | **Steps 7–9 Governance & N=6 Dry Run:** **`9c0b96e`** created `12` Step 7 governance docs/checklists (`APPROVAL_TRACKER.csv`, protocol/consent/privacy/IEC drafts); `aabb810`/`92236fb` added `AuthorizationEvidenceValidator` (Step 8); `ba8e53f` added `enforce_before_data_access()` + DRAFT notices; `f77de35` added `pilot_n6` synthetic dry-run profile & CPAC concordance plan (Step 9). *Note:* **`9c0b96e` verified as software/documentation templates only — zero approvals have been signed.** |
| **Nov 17** | `ce9514e`, `1bce052` | **UI Regression on `main`:** Replaced static UI and removed the fail-closed `REAL-DATA PILOT BLOCKED` warning while injecting synthetic/Math.sin probabilities (`main` currently fails `test_13`). |
| **Nov 30** | `0af739a`..**`43905f0`** | **Dashboard Security & Honesty Hardening (`fix/dashboard-pilot-warning`):** Restored endpoint-driven pilot warning, extracted external CSS/JS for strict CSP (zero `'unsafe-inline'`), removed fake `52.4%/47.6%` & `Math.sin` probabilities, drove safe/defacing telemetry dynamically, updated measured `README.md` metrics (`524 passed`). |

---

## 7. Current Technical Status Matrix

*(Statuses restricted to `COMPLETED`, `PARTIALLY COMPLETED`, `BLOCKED`, or `NOT STARTED`, distinguishing synthetic engineering readiness from real-data validation.)*

| Pipeline Stage | Implementation | Tests | Status | Remaining Work |
|---|---|---|---|---|
| **DICOM ingestion** | `src/intake/service.py` (`upload_file`, `_extract_zip`, `inspect_dicom_series`, `~/NeuroADHD_Data`) | `test_intake_service.py` (13), `test_dicom_bids_ingestion.py` (19) | **PARTIALLY COMPLETED** | Local upload, `dcm2niix` inspection, and isolation complete; real multi-vendor clinical DICOM archive validation and upstream DICOM binary PHI anonymizer integration remain unexecuted. |
| **BIDS conversion** | `src/intake/service.py` (`convert_dicom_to_bids`, `_validate_bids_output`, `create_bids_session_zip`) | `test_dicom_bids_ingestion.py` (19), `test_dicom_conversion_gate.py` (11) | **BLOCKED** | Code + `dcm2niix` BIDS layout implemented, but real-subject `convert_dicom` is fail-closed **BLOCKED** behind `ResearchAuthorizationGate`; also lacks automatic `fmap/` DICOM conversion and `participants.tsv` emission. |
| **Authorization** | `src/validation/authorization_gate.py` + `authorization_evidence.py` (`23` checklist + `12` `GOV-APP` items) | `77` security/auth tests across 6 suites (`0` failures) | **PARTIALLY COMPLETED** | Cryptographic & documentary software engine is complete and fail-closed, but **`23/23` register items and `12/12` `GOV-APP` approvals remain `PENDING`**, locking real data. |
| **Defacing** | `src/preprocessing/defacing.py` (Stage 7: pure-Python Quickshear + `pydeface` probe + metadata sanitizer) | `test_defacing.py` (13), `test_runner_poc_v2_synthetic.py` | **PARTIALLY COMPLETED** | Pure-Python Quickshear (`0.0` brain voxel loss, idempotent) + metadata denylist completed on synthetic volumes; **`pydeface` + FSL `flirt` missing on host** (`SKIPPED_TOOL_UNAVAILABLE`) and real-head manual QC unverified. |
| **STC** | `src/preprocessing/slice_timing.py` (Stage 3: 4-TR odd-reflected SciPy `CubicSpline`, header `slice_dim`) | `test_slice_timing.py` (52), `validate_step4_slice_timing.py` | **PARTIALLY COMPLETED** | SciPy STC mathematically verified (`97%` RMSE drop on synthetic `37x240`), but **AFNI `3dTshift` / FSL `slicetimer` absent on host** (`AFNI` numerical cross-check & real multi-band human scan timing audit unrun). |
| **SDC** | `src/preprocessing/susceptibility_distortion.py` (Stage 4: BIDS discovery, Jacobian `J>0`, direct Hz/rad/s) | `test_susceptibility_distortion.py` (53), `test_sdc_step5_1_verification.py` (17), `validate_step5_sdc.py` | **PARTIALLY COMPLETED** | Direct `Hz`/`rad/s` unwarping works on synthetic data (`0.051 mm` TRE); **FSL `topup`/`prelude`/`fugue` absent on host** (`SKIPPED_TOOL_UNAVAILABLE`, PEPOLAR/phasediff tested via mocks only); header-only fmap alignment. |
| **Motion correction** | `src/preprocessing/motion.py` (Stages 2 & 5: DIPY `RigidTransform3D` MI + Power FD + Friston-24) | `test_phase_a9_scientific_hardening.py`, `test_step3_preprocessing_validation.py` | **PARTIALLY COMPLETED** | Validated on synthetic rigid phantoms (`< 0.01 mm` translation) and bit-identical pre-STC/SDC; real pediatric ADHD high-motion sensitivity and censoring cutoffs (`PENDING_SUPERVISOR_APPROVAL`) unverified. |
| **Preprocessing** | `segmentation.py`, `registration.py`, `nuisance.py`, `qc.py`, `run_poc_v2.py` (Stages 1, 6, 8–19, 22) | `test_segmentation.py` (21), `test_registration.py` (31), `test_nuisance.py` (18), `test_qc.py` (10), `test_syn_transform_math.py` (6), `test_runner_poc_v2_synthetic.py` (28) | **COMPLETED** *(Synthetic Only)* | End-to-end 23-stage synthetic execution (`<= 2.50 GB` RAM, `0.0` determinism diff) completed; **real in-vivo neuroimaging validation is `NOT STARTED` / `BLOCKED`**. |
| **CC200 extraction** | `src/parcellation/extractor.py` (Stage 20: canonical SHA-256 `9467afce...`, `NiftiLabelsMasker`, censoring) | `test_phase_a9_scientific_hardening.py` (16), `test_step3_preprocessing_validation.py` | **COMPLETED** | Exact `(63, 75, 61)` grid lock (`resampling_target=None`), `200` ROIs, `(200, 1+T)` `roi_CC200.csv` contract verified. |
| **Connectivity** | `src/features/connectivity.py` (Stage 21: `19,900` Fisher-$z$ upper triangle, `epsilon=1e-7`) | `test_connectivity.py` (16, **100% cov**), `test_phase_a9_scientific_hardening.py` | **COMPLETED** | Bitwise/textbook accuracy (`< 1e-7`, `4.93e-10` vs historical CSV), zero-variance rejection verified. |
| **Feature export** | `run_poc_v2.py` + `src/integration/model_verifier.py` (`roi_CC200.csv`, `.npy`/`.csv`, `provenance.json`, `.joblib` verifier) | `test_phase_a4_model_compatibility.py` (16, 2 skipped), `test_container_model_integration.py` (5, skipped) | **PARTIALLY COMPLETED** | CSV/NPY/provenance export completed; frozen model SHA-256 verification implemented cleanly, **but `NEUROADHD_MODEL_DIR` unmounted locally** (`52%` coverage on `model_verifier.py`) and real clinical classification export **`BLOCKED`**. |
| **Governance** | `configs/research_authorization_register.json`, `docs/governance/*` (14 files), `docs/pilot/*` (4 files) | `test_step8_authorization_evidence.py` (12), `test_step9_n6_pilot_readiness.py` (13) | **BLOCKED** | Draft dossiers, checklists, tracker (`GOV-APP-001..012`), and readiness validator exist, **but zero institutional approvals (IEC, DUA, DPO, Supervisor, HoD) are signed**. |

---

## 8. Remaining Development

Every pending component below requires completion before moving beyond `STRICTLY_SYNTHETIC_ONLY`:

1. **Institutional Governance Signoff (`GOV-APP-001..012` / `REG-NA-A6-001`):**
   - *Dependencies:* Human supervisor (`[SUPERVISOR_NAME]`), PI (`[PI_NAME]`), registered IEC (`[IEC_NAME]`), Legal/INDI/NITRC office (`DUA`), institutional Data Protection Officer (`DPDP Rules 2025 G.S.R. 846(E)`), and IT InfoSec attestation (`AES-256` disk encryption, NIST 800-88 wipe SOP). Reconcile historical `153` vs `114`/`134` ADHD-200 manifest counts.
   - *Acceptance Criteria:* All draft markers replaced by signed PDFs with verified SHA-256 hashes; `configs/research_authorization_register.json` `23/23` items resolved cleanly; `AuthorizationEvidenceValidator.evaluate_evidence_package()` transitions from `NOT_AUTHORIZED` / `PENDING_EVIDENCE` to `APPROVED_SCOPED`.

2. **HMAC Key Management & Production Signing (`GOV-APP-012`):**
   - *Dependencies:* Completion of Item 1 approvals; secure generation and offline/secret-store provisioning of production `NEUROADHD_HMAC_KEY`.
   - *Acceptance Criteria:* Genuine dataset/participant records (`AUTH-DS-*`) signed canonically, verified via `verify_dataset_authorization()`, zero test/hardcoded keys used in runtime (`ci_test_...` keys never used for real records), and CLI real-data execution mode wired safely into `run_poc_v2.py` with mandatory `--strict-*` flags.

3. **STC External Tool Validation (`DEC-STC-01`):**
   - *Dependencies:* Installing AFNI `3dTshift` (and/or FSL `slicetimer`) in the target execution container (`Dockerfile`) alongside Python dependencies.
   - *Acceptance Criteria:* Cross-benchmark SciPy 4-TR odd-reflected `CubicSpline` against `3dTshift` on matched interleaved/sequential/multiband datasets and verify multi-band `SliceTiming` edge cases on real pilot BIDS sidecars.

4. **SDC External Tooling & PEPOLAR/Phasediff Validation (`DEC-SDC-02`):**
   - *Dependencies:* Installing FSL (`topup`, `applytopup`, `prelude`, `fugue`) in `Dockerfile`/host environment.
   - *Acceptance Criteria:* Execute live `APPLIED_PEPOLAR_TOPUP` (with `odd_dimension_safe_subsamp1` on odd-slice scans) and `APPLIED_PHASEDIFF` tests **without mocks**, verify real Jacobian `min J > 0` and Stage 12 QC alignment improvement, and decide/document whether legacy fieldmap-less ADHD-200 scans will run `--sdc-method none` (documented in concordance plan) or acquire B0 estimation.

5. **Anatomical Defacing Runtime Tooling & Manual Visual QC (`DEC-DEF-03`):**
   - *Dependencies:* Installing `pydeface` + FSL `flirt` (optional secondary cross-check to built-in pure-Python Quickshear) and defining certified human visual QC sign-off SOP across orthogonal slices.
   - *Acceptance Criteria:* Live human T1w defacing achieves `brain_max_diff == 0.0` (retention `>= 0.99`, Dice `>= 0.95`), removes identifiable nasal/orbital/chin contours under independent visual inspection (`manual_review_status` signed off), and upstream DICOM header scrubbing (`dicom_header_phi_removed = true`) is verified before BIDS export.

6. **Authorized `N=6` Technical Feasibility Pilot (`DOC-PILOT-EXEC-001`):**
   - *Dependencies:* Items 1, 2, 4/5 operational readiness, supervisor ratification of QC cutoffs (`DOC-PILOT-QC-001`: `mean_fd_mm`, tSNR/exclusion thresholds), and explicit participant-scoped approvals (`0 / 6` currently cleared).
   - *Acceptance Criteria:* `6 / 6` authorized sessions (`--atlas-mode canonical --strict-slice-timing --strict-sdc --strict-defacing --require-export-ready`) complete within `<= 2.50 GB` peak RSS (`<= 2560 MiB` cgroup), pass Validation Gates 1–6, pass manual defacing QC, and produce complete SHA-256 provenance manifests.

7. **Historical C-PAC Concordance Validation (`target r >= 0.85`, `DOC-PILOT-CPAC-001`):**
   - *Dependencies:* Completion of Item 6 on `N=6` matched ADHD-200 scans that also have archival `C-PAC` CC200 derivatives.
   - *Acceptance Criteria:* Out-of-band comparison script computes motion FD correlation (`r`), brain mask Dice (`>= 0.85` target), MNI landmark/NMI alignment, ROI time-series correlation (`200/200`), and full `19,900`-edge Fisher-$z$ Pearson concordance (`r >= 0.85` target, MAE, RMSE, Bland-Altman bias, frozen RF probability delta) **without tuning classifier weights on the pilot cohort**.

8. **Frozen Model Integration via `NEUROADHD_MODEL_DIR`:**
   - *Dependencies:* Mounting the sibling repo's frozen `final_preprocessing_pipeline.joblib` & `final_model.joblib` read-only into `NEUROADHD_MODEL_DIR` and building/running Docker image `neuro_adhd_pipeline:v2`.
   - *Acceptance Criteria:* Eliminate all `7` skipped tests (`test_phase_a4_model_compatibility.py` Cases H & I = `2/2` pass; `test_container_model_integration.py` = `5/5` pass inside `docker`), confirm `model_verifier.py` statement coverage rises above `~90%`, and verify `--require-model-inference` runs end-to-end inside `--network none` `--memory=2560m`.

9. **Upstream-to-Downstream Integration with Main `NeuroADHD` Classification System (+ Dashboard `main` Merge):**
   - *Dependencies:* Reconciling `200`-ROI (`19,900` edges, Study 1/frozen pipeline) vs `190`-ROI (`17,955` edges, Study 2/2b exploratory `PREREGISTRATION.md`), defining batch phenotypic/site-harmonization handoff (ComBat / covariate adjustment — site `Peking_2` holdout was `AUC = 0.56` due to domain shift), merging `fix/dashboard-pilot-warning` into `main`, and updating CI `.github/workflows/ci.yml` (`node --check` on `workbench.js` & `pilot-readiness.js`).

---

## 9. Scientific Validation

### 9.1 What Scientific Properties Are Currently Verified (Synthetic Only)
1. **BIDS Compliance:** `BIDSInputValidator` (`configs/input_validation_config.json`) + `convert_dicom_to_bids()` + `slice_timing.py` + `susceptibility_distortion.py` enforce `BIDS 1.8.0` sidecar constraints (`RepetitionTime`, `TaskName`, `SliceTiming`, `SliceEncodingDirection` vs `slice_dim`, `B0FieldSource`/`IntendedFor`, `PhaseEncodingDirection`, `TotalReadoutTime`), failing closed on malformed or conflicting metadata.
2. **Motion Quality Control:** Stage 2 fits `6-DOF` rigid body parameters and Power `FD` (`r = 50 mm`) directly on raw uncorrected BOLD prior to STC/SDC. Synthetic validation (`PHASE_A_9_MOTION_AND_REGISTRATION_VALIDATION.md`) measured translation error `< 0.01 mm` (`0.0004–0.0091 mm`) and documented an expected `0.10–0.15 deg` angular quantization floor on `3mm` voxel grids.
3. **Registration Quality:** Composed `EPI-to-T1w` (`6-DOF`) + `T1w-to-MNI` (`12-DOF` + DIPY `SyN`) pullback (`compose_transformations`, `compose_sdc_transform`) avoids multi-step blurring: `5`-landmark asymmetric `3D` evaluation measured forward max error `0.198 mm` (`0.079 vox`), composed SDC max TRE `0.0508 mm` with **`+11.48` intensity sharpness gain** vs sequential resampling (`validate_step5_sdc.py`), and `2.67–2.89 mm` error detection if matrix multiplication order is swapped.
4. **ROI Time-Series & Connectivity Reproducibility:** `extract_cc200_timeseries` preserves exact `200 x T` (`(200, T+1)` CSV with `node/volume`) with `resampling_target=None` and explicit post-bandpass censoring (`resolve_censor_volumes`). Across Stage 22/23 `validate_step3_pipeline.py`, `validate_step4_slice_timing.py` (`37x240`), and `validate_step5_sdc.py` (`64x64x37x240`), synthetic `64x64x37x240` runs recovered injected positive (`r = +0.9791` to `+0.9821`) and negative (`r = -0.9800` to `-0.9864`) ground-truth correlations with **`0.0` maximum numerical difference** across repeated runs (`<= 1e-7` tolerance) within **`0.93–1.12 GB` peak RSS** (`<= 2.50 GB` ceiling).

### 9.2 Reference-Pipeline Concordance Plan & $N=6$ Pilot Limitations (`DOC-PILOT-CPAC-001`)
Because synthetic phantoms cannot model in-vivo susceptibility dropout, physiological CSF/cardiac pulsation harmonics, scanner vendor differences (`Siemens`/`GE`/`Phillips`, `1.5T`/`3T`), or pediatric ADHD head movement, scientific equivalence must be proven on real authorized `N=6` ADHD-200 sessions against matched archival `C-PAC` derivatives across 5 domains (`motion FD`, `brain masks DSC >= 0.85`, `MNI NMI/NCC/landmark < 3mm`, `200/200` `roi_CC200.csv`, and `19,900`-edge Fisher-$z$ vectors).

**Why `Pearson r >= 0.85` Matters — And What It Does & Does NOT Establish:**
- **Why `r >= 0.85` is necessary:** It acts as a coarse structural & cross-pipeline compatibility sanity threshold confirming that the pure-Python `PoC V2` implementation (`DIPY`/`SciPy`/`nilearn`) recovers the same macro-scale functional connectome topology as the legacy C++ `C-PAC` (`AFNI`/`FSL`/`ANTs`) pipeline that produced the frozen ML training features—contrast V1's catastrophic `r = 0.2512` failure caused by missing registration.
- **What `r >= 0.85` establishes:** Good linear monotonic agreement across the `19,900` edge connectivity pattern of the matched subject.
- **What `r >= 0.85` does NOT establish:**
  1. It is invariant to global affine scaling or additive constant shifts (`r(X, aX + b) = 1.0`), so **`MAE`, `RMSE`, and Bland-Altman bias must be co-reported** alongside `r` so systematic Fisher-$z$ magnitude attenuation/inflation cannot hide behind high correlation.
  2. It does **not** localize regional failures (e.g., orbitofrontal/temporal susceptibility zones can be degraded while posterior parcels preserve high global `r`), requiring per-ROI inspection and SDC `QC_METRIC_INTERPRETATION` boundaries.
  3. With only **$N = 6$ subjects** (and known `C-PAC 0.3.9.1` differences: sequential vs simultaneous filtering, non-GSR vs GSR, absence of legacy fieldmaps, `3dTshift` vs SciPy splines), $N=6$ has **zero statistical power** to estimate diagnostic ADHD accuracy (`AUC`), validate cross-site generalizability (where `Peking_2` previously showed `AUC = 0.56` site shift), or justify tuning classifier hyperparameters.

---

## 10. Final Deliverables — Diagrams & Integrated Engineering Map

*(Note: All 10 requested deliverables map directly into this report: `[1]` Sections 1–2 & 4, `[2]` Section 2.2, `[3]` Section 10.1, `[4]` Section 10.2, `[5]` Section 7, `[6]` Sections 5 & 9, `[7]` Section 4, `[8]` Sections 8 & 11, `[9]` Section 10.3, `[10]` Section 10.4 & Section 11.)*

### 10.1 Deliverable 3: End-to-End Processing Flow Diagram

```text
+===================================================================================================+
|                     UPSTREAM INTAKE & GOVERNANCE GATE (Outside Git Repo)                          |
+===================================================================================================+
  Raw DICOM / BIDS / Radiology Reports
     |
     v
  [IntakeService] (src/intake/service.py) --> ~/NeuroADHD_Data/{staged_sessions, neuroadhd_bids}
     |-- kind="report" --> pdftotext/OCR (.txt ONLY; NEVER feeds fMRI pipeline)
     |-- kind="scan"   --> dcm2niix -n inspection --> [ResearchAuthorizationGate]
                                                         |-- NOT_AUTHORIZED / missing HMAC --> BLOCKED
                                                         '-- APPROVED + DICOM_CONVERSION ----> BIDS NIfTI

+===================================================================================================+
|                   23-STAGE PREPROCESSING PIPELINE (scripts/run_poc_v2.py)                         |
+===================================================================================================+
  Pre-Flight: ResearchAuthorizationGate + check_safety_guards() + verify_canonical_cc200_atlas()
     |        [Enforces STRICTLY_SYNTHETIC_ONLY, blocks real IDs/symlinks/env bypasses, <=2.5 GB]
     v
  [Stage  1] BIDS Input & Sidecar Validation (4D BOLD T>=50, TR in [0.5,5.0]s, Task='rest')
     v
  [Stage  2] Raw BOLD 3D Rigid Motion Estimation (DIPY 6-DOF MI -> motion_parameters.tsv & Power FD)
     v
  [Stage  3] Metadata-Driven Slice-Timing Correction (DEC-STC-01; SciPy 4-TR odd-reflected CubicSpline)
     |       (Defaults to SKIPPED_* if missing timings/slice_dim; fails under --strict-slice-timing)
     v
  [Stage  4] B0 Susceptibility Distortion Correction (DEC-SDC-02; direct Hz/rad/s, odd-TOPUP cfg, J>0)
     |       (FSL topup/prelude/fugue missing locally -> PEPOLAR/phasediff SKIPPED_TOOL_UNAVAILABLE)
     v
  [Stages 5-6] Apply Motion (+Optional SDC) -> Native Aligned Reference -> Temporal Mean EPI + EPI Mask
     |
     v
  [Stage  7] Anatomical MRI Defacing & Metadata Audit (DEC-DEF-03; pure-Python Quickshear -> T1w)
     |       (Verifies raw SHA-256 unchanged, 0.0 brain loss, strips metadata PII into derivatives/)
     v
  [Stages 8-11] Defaced T1w -> median_otsu -> Log-Poly Bias -> 3-Class GMM -> P>=0.96 Eroded WM & CSF
     |
     v
  [Stages 12-13] Rigid EPI-to-T1w (6-DOF MI)  +  T1w-to-MNI152 (12-DOF Affine + DIPY SyN CC3)
     |
     v
  [Stages 14-15] SINGLE-STEP COMPOSED PULLBACK RESAMPLING (Motion + SDC + Coreg + SyN on unresampled STC)
     |           + Nearest-Neighbor Mask Resampling onto CC200 Grid (63 x 75 x 61, 3.0mm)
     v
  [Stages 16-19] 5 aCompCor + Friston-24 + 2 Trends (31 cols, SVD rank) -> nilearn clean_img GLM + [0.01-0.10Hz] (GSR OFF)
     |
     v
  [Stages 20-21] CC200 Parcellation (roi_CC200.csv: 200 x (1+T)) -> 19,900 Upper-Tri Fisher-z Vector
     |
     v
  [Stages 22-23] 4 Orthogonal QC PNGs + Schema Provenance (provenance.json) + HMAC output_manifest.json
     |
     v (Only if NEUROADHD_MODEL_DIR mounted & verified via SHA-256)
  [Downstream ML] Zero-Refit Frozen Pipeline (Imputer -> VarThresh -> Scaler -> SelectKBest 100 -> 50-Tree RF)
                  --> model_prediction.json (evaluation_mode = "SYNTHETIC_DEMONSTRATION_ONLY")
```

### 10.2 Deliverable 4: Technical Dependency Diagram

```text
                    +-------------------------------------------+
                    |   External Binaries (Host / Container)    |
                    |  dcm2niix [INSTALLED] | FSL/AFNI/PyDeface |
                    |  (topup/prelude/fugue/3dTshift) [MISSING] |
                    +---------------------+---------------------+
                                          | subprocess / probe
  +-------------------------+             v             +------------------------------+
  |  Browser / HTTP (:8765) |    +-----------------+    |   Governance & Configs       |
  |  frontend/*.{html,js,   |--->| serve_dashboard |<---| configs/*.json (register,    |
  |  css} (strict CSP)      |    +--------+--------+    | schema, provenance, rules)   |
  +-------------------------+             |             | docs/governance/APPROVAL*.csv|
                                 +--------+--------+    +--------------+---------------+
                                 |                 |                   |
                                 v                 v                   v
                    +------------------+  +------------------+  +--------------------+
                    | DashboardDataSvc |  |  IntakeService   |  | AuthorizationGate  |
                    | dashboard/service|  |  intake/service  |->| & EvidenceValidator|
                    +--------+---------+  +--------+---------+  +---------+----------+
                             |                     |                      |
                             v                     v                      v
                    +----------------------------------------------------------------+
                    |              scripts/run_poc_v2.py (+ run_synthetic_cohort.py) |
                    |              & src/validation/{bids_validator,memory_guard}    |
                    +---+-------------------+---------------------+--------------+---+
                        |                   |                     |              |
         +--------------+       +-----------+         +-----------+              +------------+
         v                      v                     v                                       v
+----------------+    +------------------+   +-----------------+                   +-------------------+
| src/prep/      |    | src/prep/        |   | src/parcellation|                   | src/integration/  |
| - motion       |    | - segmentation   |   | & features/     |                   | model_verifier.py |
| - slice_timing |--->| - registration   |-->| - extractor.py  |------------------>| (SHA-256 pinned   |
| - sdc (B0)     |    | - nuisance       |   | - connectivity  |  19,900 Fisher-z  |  .joblib loader)  |
| - defacing     |    | - qc             |   +-----------------+                   +-------------------+
+----------------+    +------------------+                                                    ^
         \___________________  |  ____________________________________________________________/
                             v v v
                [DIPY 1.12.1 | nibabel 5.4.2 | nilearn 0.14.1 | SciPy 1.17.1 | sklearn 1.9.1]
                [Pinned Container Python 3.11 Runtime — 2560 MiB OS Cgroup Ceiling]
```

### 10.3 Deliverable 9: Prioritized Development Roadmap
1. **Priority 0 (Repo Hygiene & CI Alignment):** Merge `fix/dashboard-pilot-warning` into `main` so `test_13` passes on `main`, and extend `.github/workflows/ci.yml` to run `node --check` on `frontend/workbench.js` and `frontend/pilot-readiness.js` alongside `frontend/app.js`.
2. **Priority 1 (Model Integration Closure):** Verify Docker container build (`neuro_adhd_pipeline:v2`) and mount `NEUROADHD_MODEL_DIR` from the read-only sibling ML workspace in CI/local verification so all `531/531` tests execute with **`0` skips**, resolving the `153` vs `114`/`134` historical dataset manifest ambiguity in documentation.
3. **Priority 2 (Containerized External Neuroimaging Toolchain):** Add reproducible installs of `pydeface`, FSL (`flirt`, `topup`, `prelude`, `fugue`), and AFNI `3dTshift` (or formally freeze/document pure-Python defaults where clinical tools are omitted) so SDC PEPOLAR/phasediff and STC cross-validation execute without mocks.
4. **Priority 3 (Human Governance & Crypto Activation):** Obtain genuine supervisor, IEC, INDI/NITRC DUA, DPO (`G.S.R. 846(E)`), and InfoSec signatures (`GOV-APP-001..012`), provision production `NEUROADHD_HMAC_KEY`, and sign participant-scoped `N=6` pilot entries via `AuthorizationEvidenceValidator`.
5. **Priority 4 (Authorized `N=6` Pilot & C-PAC Concordance Study):** Run the 23-stage pipeline strictly (`--strict-*`, `--require-export-ready`) on `6` authorized real sessions, execute manual orthoslice defacing QC, and run the out-of-band concordance comparison (`target r >= 0.85` + MAE/RMSE/Bland-Altman) against archival `C-PAC` derivatives.
6. **Priority 5 (Phenotypic Integration & Cohort Scaling):** Decide `200`-ROI (`19,900` edges) vs `190`-ROI (`17,955` edges Study 2b) alignment with the downstream `NeuroADHD` ML research team and implement authorized multi-site covariate/motion metadata linkage before any cohort scaling.

### 10.4 Deliverable 10: Overall Technical Assessment
From a **software architecture, numerical hygiene, container isolation, and governance-engineering standpoint**, `NeuroADHD_RawMRI-PipeLine` is exceptionally well engineered: separation of concerns across preprocessing stages is clean, DIPY coordinate directions and single-step pullback composition avoid the exact registration bug that doomed V1, fail-closed security gates resist bypass attempts across CLI/API/filesystem/dashboard boundaries, and test coverage (`82%` across `src/`, `524` active passing tests) is high.

Scientifically and clinically, however, the project remains **a synthetic-validated proof-of-concept and governance readiness framework, not yet an empirically validated real-MRI production system**: zero real brains have passed through `run_poc_v2.py`, key external FSL/AFNI/PyDeface tools are absent locally, and all institutional/ethical clearances remain `PENDING`.

---

## 11. Final Questions

1. **What exactly have we built?**  
   A `23`-stage Python resting-state fMRI preprocessing and `CC200` feature-extraction pipeline (`scripts/run_poc_v2.py` + `src/preprocessing/*`), an isolated `dcm2niix` DICOM-to-BIDS intake service (`src/intake/service.py`), a CSP-hardened local monitoring/intake web dashboard (`scripts/serve_dashboard.py`), a Docker `2.50 GB` memory-isolated runtime, and a two-layer fail-closed governance/HMAC authorization engine (`ResearchAuthorizationGate` + `AuthorizationEvidenceValidator`), backed by `531` tests (`524` passing locally, `7` skipped cleanly when Docker/frozen model dirs are absent).

2. **What can the pipeline currently do?**  
   On **synthetic BIDS/phantom data**, it can reliably estimate raw 6-DOF motion & Power FD, run SciPy slice-timing correction, apply calibrated direct `Hz`/`rad/s` $B_0$ distortion unwarping, run pure-Python Quickshear defacing + metadata PII sanitization, segment tissues, perform EPI-to-T1w + MNI152 `SyN` registration with single-step composed pullback resampling, regress 31 aCompCor+Friston-24 confounds + `[0.01–0.10] Hz` bandpass (GSR OFF), extract `(200, 1+T)` `roi_CC200.csv` tables and `19,900` Fisher-$z$ features deterministically (`0.0` diff) under `~1.0 GB` peak RSS, generate 4 QC PNGs + SHA-256/HMAC manifests, inspect local DICOMs, and (when `NEUROADHD_MODEL_DIR` is mounted) run zero-refit frozen Random Forest demonstration inference.

3. **What cannot it do yet?**  
   It **cannot** process real human participant fMRI scans (`--mode real` does not exist in `run_poc_v2.py`, `real_data_authorized = false`, DICOM conversion blocks without HMAC-signed `APPROVED` records), **cannot** execute live FSL `topup`/`prelude`/`fugue`, `pydeface`/`flirt`, or AFNI `3dTshift` (all missing locally), **cannot** ingest or harmonize clinical phenotype tables (`age`, `sex`, `site`, diagnosis) or auto-convert `fmap/` DICOMs, and **cannot** produce clinical diagnoses or cross-pipeline (`C-PAC`) concordance numbers.

4. **Is it ready for real MRI data?**  
   **No.** `23/23` register checklist items and `12/12` `GOV-APP` items are `PENDING`, `cryptographic_signature` is `null` on `sub-01`, all governance docs remain `DRAFT`, external clinical binaries are missing locally, and real-scan CLI execution is intentionally unimplemented/locked.

5. **Is it ready for research-grade processing?**  
   For **synthetic method benchmarking, software verification, and pre-pilot governance rehearsal**: **yes**. For **real human research neuroimaging studies**: **not yet** — it requires institutional approvals, external tool verification (`pydeface`, FSL/AFNI), and passing the `N=6` `C-PAC` concordance pilot (`r >= 0.85` + MAE/Bland-Altman + visual QC) first.

6. **What is the biggest technical blocker?**  
   Beyond the **external legal/IEC governance lock (`23/23 PENDING`)**, the biggest **technical** blocker is **unverified external real-scan neuroimaging behavior & missing host/container clinical tools (`topup`, `prelude`, `fugue`, `pydeface`, `flirt`, `3dTshift`) combined with zero empirical in-vivo concordance data** (`historical_concordance_status = NOT_ASSESSED`) — especially given legacy ADHD-200 scans often lack opposite-PE fieldmaps and exhibit heavy multi-site domain shift (`Peking_2` holdout `AUC = 0.56`).

7. **What is the next development milestone?**  
   1. Immediate engineering cleanup: merge `fix/dashboard-pilot-warning` to `main`, verify Docker container + `NEUROADHD_MODEL_DIR` test pass (`531/531` with `0` skips), and containerize `FSL`/`pydeface`/`AFNI` if PEPOLAR/PyDeface execution is required.  
   2. Operational/Research milestone: **Step 8 Authorization Activation (`APPROVED_SCOPED`) -> Step 9 Authorized $N=6$ Feasibility Pilot & C-PAC Concordance Evaluation**.

8. **How will its output connect to our ADHD classification model?**  
   Stage 20 emits `roi_CC200.csv` (`200` rows labeled `node/volume` `1..200`, matching historical C-PAC format) and Stage 21 emits `19,900` lexicographically ordered Fisher-$z$ edges (`ROI_001__ROI_002`..`ROI_199__ROI_200`). `src/integration/model_verifier.py` verifies `NEUROADHD_MODEL_DIR` via SHA-256 checksums, confirms the frozen `SelectKBest` (`100` exact indices) + `RandomForestClassifier` (`50` trees, `max_depth=3`) contract, and runs `run_frozen_inference()` without refitting (`model_prediction.json`). *(Note: any integration with newer `NeuroADHD` Study 2b `190`-ROI Athena models would require a matching `190`-ROI parcellation adapter rather than `200`-ROI `CC200`.)*

9. **What evidence do we have that the pipeline is correct?**  
   - **Code & Math:** `524` passing automated tests (`0` failures, `82%` `src/` coverage), analytical STC boundary proofs (`97%` RMSE drop), `12`-regime SDC directional recovery + Jacobian `det(J) > 0` checks, `0.0508–0.198 mm` composed `SyN` landmark TRE (`+11.48` single-step sharpness gain), `< 1e-7` textbook Fisher-$z$ error (`4.93e-10` vs historical CSV), `0.0` cross-run determinism diff, and `+0.98` / `-0.98` synthetic connectivity recovery within `~1 GB` RAM.
   - **Security:** `77` passing security/gate/auth tests + OS Docker `2560 MiB` cgroup/OOM verification + strict CSP verification.
   - **Limitation of Evidence:** All imaging correctness evidence to date rests strictly on **synthetic phantoms**, not human brains.

10. **What remains before we can claim a complete end-to-end research system?**  
    1. Signed IEC, DUA, DPO, InfoSec, and Supervisor approvals (`23/23` resolved) + production HMAC key provisioning.  
    2. Reconciled `NeuroADHD` historical training manifest (`153` vs `114/134`) and `200`-vs-`190` ROI alignment decision.  
    3. Containerized external clinical binaries (`pydeface`, `FSL`, `AFNI` where required by strict mode).  
    4. Executed authorized **$N=6$ real-human pilot** passing manual orthoslice defacing QC, `<= 2.50 GB` RAM, and **`C-PAC` concordance (`r >= 0.85` + MAE/RMSE/Bland-Altman)**.  
    5. Clean multi-site cohort validation showing site-disjoint generalizability rather than scanner/site leakage.
