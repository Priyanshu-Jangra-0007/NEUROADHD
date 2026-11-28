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
| **Protocol Plan** | [`docs/exploratory/HYBRID_PLAN.md`](HYBRID_PLAN.md) | `4564f92cfc78255ebbe9b53fd7afd12cf1c5329d8646cfd580746f0dfa26af9e` |
| **Analysis Runner** | [`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) | `db65dc924d1b671f0587ff831155eca0a93a23bb3b2e32aeaabfa15a4ec67450` |
| **Synthetic Test Suite** | [`tests/test_run_hybrid_exploration.py`](../../tests/test_run_hybrid_exploration.py) | `24a90e316c8020862bf62ba096c1bbcd823702076911e5a9dd8150ab6283531e` |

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
- **All Rehearsal Stages:** `load_label_free_inputs` (`0.157 s`, PASS), `build_cohorts` (`0.096 s`, PASS), `run_full_hybrid_analysis` (`740.133 s`, PASS), `write_rehearsal_results` (PASS); `0` failed configs in both `primary_564` and `all_620`.
- **Warnings (`warning_counts_by_category`):** `0` total warnings (`0` `ConvergenceWarning` across all configs and folds in both `primary_564` and `all_620`).
- **Peak Memory (`resource.getrusage`):** `peak_rss_mb = 2022.41 MB` (~`1.97 GiB` on `8 GiB` host), `child_max_rss_mb = 1.0 MB`.
- **Rehearsal Phase Timings (`n_boot = 50`):**
  - `cov_precompute_sec`: `0.39 s`
  - `primary_564`: `tangent_precompute_sec = 214.165 s`, `nested_loio_sec = 149.819 s`, `bootstrap_sec = 2.65 s` (`total_cohort_sec = 366.794 s`)
  - `all_620`: `tangent_precompute_sec = 208.972 s`, `nested_loio_sec = 161.117 s`, `bootstrap_sec = 2.647 s` (`total_cohort_sec = 372.798 s`)
- **Extrapolated Total for Real Run (`n_boot = 2000`, `n_workers = 1` — *ESTIMATE*):**
  - `primary_564` estimate: **`~470.0 s`** (~`7.83 min`)
  - `all_620` estimate: **`~476.0 s`** (~`7.93 min`)
  - **Total estimated runtime:** **`~946.3 s` (`~15.77 min`, *estimate*)** — well below the `4 hour` ceiling (no budget cuts needed).
