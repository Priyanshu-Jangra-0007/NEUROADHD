# Exploratory Hybrid Modeling Code Freeze Proposal

> [!IMPORTANT]
> **PRE-EXECUTION INTEGRITY LOCK — EXPLORATORY PROTOCOL**  
> This analysis is **strictly exploratory**: **NYU was scored once in Study 2 and is no longer sealed**, and Study 2 / Study 2b outcomes are known. Any positive signal is a hypothesis for a new external cohort, not confirmatory.  
> **Tag `hybrid-frozen` has NOT been created.**  
> Real diagnostic label columns (`DX`, etc.) remain completely unread and untouched.

---

## 1. Frozen Artifact Checksums (SHA-256 at Final Commit)

| Component | Path | SHA-256 Checksum |
| :--- | :--- | :--- |
| **Protocol Plan** | [`docs/exploratory/HYBRID_PLAN.md`](HYBRID_PLAN.md) | `fbe08906bbf78a90b5959a4e5d9a8903cf591421c38da3056b7d5d8713604185` |
| **Analysis Runner** | [`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) | `24b0458e7e908cef5c9aa02f2544d5acccc957fc0cec20e366237aef3ba37182` |
| **Synthetic Test Suite** | [`tests/test_run_hybrid_exploration.py`](../../tests/test_run_hybrid_exploration.py) | `7612553a6b21ec5771a3e1a1c78dfdc1614d80ab1ffe7bd3aae72d7e58b0d7ce` |
| **Slow Rehearsal Tests** | [`scripts/run_hybrid_slow_tests.py`](../../scripts/run_hybrid_slow_tests.py) | `e821e78e4e87bd3725740e087b00da4311b0e15b947fa8ffb0add07076fd433d` |

---

## 2. Hard Guards & Two-Pool Selection Contract

[`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) enforces three mandatory guards inside `enforce_hybrid_guards(...)` prior to reading any phenotype/label file:
1. **CLI Intent Guard:** Refuses execution unless `--execute-real` is passed explicitly.
2. **Git Tag Ancestry Guard:** Verifies via `git merge-base --is-ancestor hybrid-frozen HEAD` that the annotated tag `hybrid-frozen` exists and is an ancestor of `HEAD`.
3. **Runtime SHA-256 Checksum Guard:** Parses the expected checksums of `docs/exploratory/HYBRID_PLAN.md`, `scripts/run_hybrid_exploration.py`, `tests/test_run_hybrid_exploration.py`, and `scripts/run_hybrid_slow_tests.py` from this file (`docs/exploratory/HYBRID_FREEZE_PROPOSAL.md`) and refuses `--execute-real` unless all four files match byte-for-byte.
4. **Two Pre-Registered Disjoint Pools (`97.5%` CIs vs. `motion_age_sex` ONLY):** Nested inner-LOIO selection runs separately inside `Q1_CONN_ONLY_IDS` (`32` connectivity-only candidates: `HYB_01`–`HYB_29` + `ENS_01`–`ENS_03`) and `Q2_COV_INCLUDED_IDS` (`6` covariate-including candidates: `HYB_30`–`HYB_32` + `ENS_04`–`ENS_06`), issuing separate improvement verdicts using `97.5%` paired-bootstrap intervals (`[1.25%, 98.75%]`).
5. **Privacy & Output Invariants:** Never prints subject IDs; stdout prints only `[nested ...]` progress lines; results JSON is strictly write-once (`NeuroADHD/data/athena/results/hybrid_results.json`); checkpoint is null-only (`completed_cohorts` + `null_only: true`).

---

## 3. Freeze & Execution Commands

### Step A: Create Freeze Tag (ONLY Upon Explicit User Approval)
Do **NOT** create this tag until the user explicitly approves running on real labels:

```bash
git tag -a hybrid-frozen -m "freeze: lock hybrid nested LOIO exploratory plan, runner, and synthetic tests prior to label unblinding"
```

### Step B: Exact Execution Command (`8 GiB` Host, `--n-workers 1`)

```bash
caffeinate -dimsu ./NeuroADHD/.venv/bin/python scripts/run_hybrid_exploration.py --execute-real --n-boot 2000 --n-workers 1 --checkpoint NeuroADHD/data/athena/results/hybrid_checkpoint.json
```

---

## 4. Rehearsal Resource Profile & Runtime Estimate

Measured via `--rehearsal --n-boot 50` on the real label-free cache (`exploratory_label_free_cache.npz`) with synthetic stratified 45%-positive labels (`n_workers = 1`):
- **All Rehearsal Stages:** `load_label_free_inputs` (`0.115 s`, PASS), `build_cohorts` (`0.096 s`, PASS), `run_full_hybrid_analysis` (`710.458 s`, PASS), `write_rehearsal_results` (PASS); `0` failed configs in both `primary_564` and `all_620`.
- **Warnings (`warning_counts_by_category`):** `0` total warnings (`0` `ConvergenceWarning` across all configs and folds in both `primary_564` and `all_620`).
- **Peak Memory (`resource.getrusage`):** `peak_rss_mb = 1804.77 MB` (~`1.76 GiB` on `8 GiB` host), `child_max_rss_mb = 1.0 MB`.
- **Rehearsal Phase Timings (`n_boot = 50`):**
  - `cov_precompute_sec`: `0.363 s`
  - `primary_564`: `tangent_precompute_sec = 206.51 s`, `nested_loio_sec = 136.624 s`, `bootstrap_sec = 3.434 s` (`total_cohort_sec = 346.622 s`)
  - `all_620`: `tangent_precompute_sec = 207.642 s`, `nested_loio_sec = 152.065 s`, `bootstrap_sec = 3.573 s` (`total_cohort_sec = 363.329 s`)
- **Extrapolated Total for Real Run (`n_boot = 2000`, `n_workers = 1` — *ESTIMATE*):**
  - `primary_564` estimate: **`~480.5 s`** (~`8.01 min`)
  - `all_620` estimate: **`~502.6 s`** (~`8.38 min`)
  - **Total estimated runtime:** **`~983.5 s` (`~16.39 min`, *estimate*)** — well below the `4 hour` ceiling (policy: if extrapolated runtime exceeded `4 hours`, stop before freezing/running and propose budget/bootstrap reductions).
