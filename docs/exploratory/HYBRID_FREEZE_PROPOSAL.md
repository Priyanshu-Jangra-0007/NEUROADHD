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
| **Protocol Plan** | [`docs/exploratory/HYBRID_PLAN.md`](HYBRID_PLAN.md) | `002e0782d95cc5bb1a8cebcb6965c21ba6f432d0498bbf35a0e9874a8ee870de` |
| **Analysis Runner** | [`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) | `a8bfbf265811dbe82bc7968274f872b5eee2bdecc8895fd6a7bc78e665a2a1fa` |
| **Synthetic Test Suite** | [`tests/test_run_hybrid_exploration.py`](../../tests/test_run_hybrid_exploration.py) | `0db293789276f9a77d6545d6c4c1ae265bd7f091ca6c179824c0645de494385c` |

---

## 2. Hard Guards Verification

[`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) enforces three mandatory guards inside `enforce_hybrid_guards(...)` prior to reading any phenotype/label file:
1. **CLI Intent Guard:** Refuses execution unless `--execute-real` is passed explicitly.
2. **Git Tag Ancestry Guard:** Verifies via `git merge-base --is-ancestor hybrid-frozen HEAD` that the annotated tag `hybrid-frozen` exists and is an ancestor of `HEAD`.
3. **Runtime SHA-256 Checksum Guard:** Parses the expected checksums of `docs/exploratory/HYBRID_PLAN.md`, `scripts/run_hybrid_exploration.py`, and `tests/test_run_hybrid_exploration.py` from this file (`docs/exploratory/HYBRID_FREEZE_PROPOSAL.md`) and refuses `--execute-real` unless all three files match byte-for-byte.
4. **Privacy & Output Invariants:** Never prints subject IDs; stdout prints only `[nested ...]` progress lines; results JSON is strictly write-once (`NeuroADHD/data/athena/results/hybrid_results.json`); checkpoint is null-only (`completed_cohorts` + `null_only: true`).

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
- **All Rehearsal Stages:** `load_label_free_inputs` (`0.087 s`, PASS), `build_cohorts` (`0.061 s`, PASS), `run_full_hybrid_analysis` (`726.757 s`, PASS), `write_rehearsal_results` (PASS); `0` failed configs in both `primary_564` and `all_620`.
- **Warnings (`warning_counts_by_category`):** `0` total warnings (`0` `ConvergenceWarning` across all configs and folds in both `primary_564` and `all_620`).
- **Peak Memory (`resource.getrusage`):** `peak_rss_mb = 1909.56 MB` (~`1.86 GiB` on `8 GiB` host), `child_max_rss_mb = 1.0 MB`.
- **Rehearsal Phase Timings (`n_boot = 50`):**
  - `cov_precompute_sec`: `0.438 s`
  - `primary_564`: `tangent_precompute_sec = 208.478 s`, `nested_loio_sec = 136.138 s`, `bootstrap_sec = 3.439 s` (`total_cohort_sec = 348.107 s`)
  - `all_620`: `tangent_precompute_sec = 216.576 s`, `nested_loio_sec = 157.606 s`, `bootstrap_sec = 3.653 s` (`total_cohort_sec = 378.128 s`)
- **Extrapolated Total for Real Run (`n_boot = 2000`, `n_workers = 1` — *ESTIMATE*):**
  - `primary_564` estimate: **`~482.2 s`** (~`8.04 min`)
  - `all_620` estimate: **`~520.3 s`** (~`8.67 min`)
  - **Total estimated runtime:** **`~1002.9 s` (`~16.72 min`, *estimate*)** — well below the `4 hour` ceiling (policy: if extrapolated runtime exceeded `4 hours`, stop before freezing/running and propose budget/bootstrap reductions).
