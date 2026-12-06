# Study 2 Documentation Index & Reading Order

This index organizes the 24 tracked documentation, audit, protocol, and result files of Study 2 in chronological and procedural reading order.

---

## Stage 1: Protocol & Pre-Registration (Commit `2d7ed3b`)
1. [`PREREGISTRATION.md`](PREREGISTRATION.md) — The locked pre-registered study protocol (SHA-256 `e227005c1386dddef3d8b265579f293483769c249cccf31d1cf7f8ec8e09e7ec`).
2. [`REGISTRATION_RECORD.md`](REGISTRATION_RECORD.md) — OSF registration metadata, timestamps, and registration identifiers.
3. [`OSF_RECORD.md`](OSF_RECORD.md) — Official OSF registration record and cross-references ([https://osf.io/grbt2](https://osf.io/grbt2) / [https://osf.io/db7nv](https://osf.io/db7nv)).
4. [`OSF_REGISTRATION.md`](OSF_REGISTRATION.md) — Submission log and OSF platform validation receipt.

---

## Stage 2: Acquisition, Integrity & Feasibility
5. [`ATHENA_FEASIBILITY.md`](ATHENA_FEASIBILITY.md) — Pre-acquisition assessment of Athena CC200 derivative availability and sample sizes.
6. [`ATHENA_SOURCE_VERIFICATION.md`](ATHENA_SOURCE_VERIFICATION.md) — Verification of NITRC Release 1600 server URLs and download links.
7. [`ATHENA_ACQUISITION_MANIFEST.md`](ATHENA_ACQUISITION_MANIFEST.md) — Itemized inventory of acquired archives, sizes, and file counts.
8. [`ATHENA_ACQUISITION_REPORT.md`](ATHENA_ACQUISITION_REPORT.md) — Checksum and byte-integrity verification report of all staged archives.

---

## Stage 3: Motion Recovery & Confound Calibration
9. [`ATHENA_NATIVE_MOTION_RECOVERY_PLAN.md`](ATHENA_NATIVE_MOTION_RECOVERY_PLAN.md) — Plan to extract framewise rigid-body motion traces from transformation archives.
10. [`ATHENA_NATIVE_MOTION_RECOVERY_REPORT.md`](ATHENA_NATIVE_MOTION_RECOVERY_REPORT.md) — Technical report on rigid-body affine transformation extraction.
11. [`FRAMEWISE_MOTION_TRACE_VALIDATION.md`](FRAMEWISE_MOTION_TRACE_VALIDATION.md) — Validation of timepoint alignment ($T$) against BOLD volume lengths.
12. [`FRAMEWISE_MOTION_RECOVERY_REPORT.md`](FRAMEWISE_MOTION_RECOVERY_REPORT.md) — Execution of Power et al. (2012) framewise displacement (FD) calculations.
13. [`MOTION_TRANSFORM_PROVENANCE_REPORT.md`](MOTION_TRANSFORM_PROVENANCE_REPORT.md) — Provenance trace connecting raw transformation files to computed FD metrics.
14. [`MOTION_ALIGNMENT_RESOLUTION_REPORT.md`](MOTION_ALIGNMENT_RESOLUTION_REPORT.md) — Resolution of initial dummy-frame alignment and volume indexing.
15. [`NIAK_VS_ATHENA_MOTION_VALIDATION.md`](NIAK_VS_ATHENA_MOTION_VALIDATION.md) — Cross-pipeline motion validation comparing Athena-derived FD to NIAK FD.

---

## Stage 4: Development Analysis & Code Freeze (Commit `6e812b7`, Tag `study2-dev-analysis-frozen`)
16. [`DEV_FEATURE_SET_PLAN.md`](DEV_FEATURE_SET_PLAN.md) — Specification of the 190-ROI CC200 Fisher-$z$ tangent space development feature extraction.
17. [`ANALYSIS_FREEZE_2026-11-18.md`](ANALYSIS_FREEZE_2026-11-18.md) — Formal checksum freeze of the development analysis runner, test suite, and feature matrices prior to label access.
18. [`COHORT_COUNTS_2026-11-18.md`](COHORT_COUNTS_2026-11-18.md) — Verified subject counts across the 4 development sites ($N = 368$ primary, $N = 404$ sensitivity).
19. [`DEV_RESULTS_2026-11-18.md`](DEV_RESULTS_2026-11-18.md) — Frozen development results (Tag `study2-dev-results`, commit `c9a5ca7`), documenting failure to meet Section 8.1 criteria.

---

## Stage 5: Sealed External Evaluation (Commit `b96d1ed`, Tag `study2-sealed-frozen`)
20. [`SEALED_RUN_PLAN.md`](SEALED_RUN_PLAN.md) — Execution plan for the guarded, one-shot evaluation on the sealed NYU holdout.
21. [`SEALED_FREEZE_2026-11-18.md`](SEALED_FREEZE_2026-11-18.md) — Pre-sealed freeze document locking the evaluation script, test suite, and overwrite guards prior to unblinding NYU.
22. [`SEALED_RESULTS_2026-11-18.md`](SEALED_RESULTS_2026-11-18.md) — Frozen outcome of the single sealed run on NYU ($N = 196$ primary, $N = 216$ sensitivity; Tag `study2-sealed-results`, commit `65baffc`).

---

## Stage 6: Audit, Synthesis & Deviations
23. [`DEVIATIONS.md`](DEVIATIONS.md) — Complete log of methodological deviations, procedural notes, and operational adaptations relative to the pre-registration.
24. [`STUDY2_REPORT.md`](STUDY2_REPORT.md) (and companion [`STUDY2_SUMMARY.md`](STUDY2_SUMMARY.md)) — Comprehensive, archival final report detailing the complete pre-registered follow-up findings, baselines, and scientific conclusions.
