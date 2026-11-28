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
| **Protocol Plan** | [`docs/exploratory/HYBRID_PLAN.md`](HYBRID_PLAN.md) | `085c011d938a200443f6dda033baf9c55b838bde757d13d834c72c71d2065999` |
| **Analysis Runner** | [`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) | `51f53c79fa68ad23ad453297dc97329dc0aecd69ec35ee2ef792680adeb4d32c` |
| **Synthetic Test Suite** | [`tests/test_run_hybrid_exploration.py`](../../tests/test_run_hybrid_exploration.py) | `d6e26ed64175085c59c798e205ce8b05758af24f34e6b1f3e5fb09afab33f921` |

---

## 2. Hard Guards Verification

[`scripts/run_hybrid_exploration.py`](../../scripts/run_hybrid_exploration.py) enforces two mandatory guards prior to reading any phenotype/label file:
1. **CLI Intent Guard:** Refuses execution unless `--execute-real` is passed explicitly.
2. **Git Tag Ancestry Guard:** Verifies via `git merge-base --is-ancestor hybrid-frozen HEAD` that the annotated tag `hybrid-frozen` exists and is an ancestor of `HEAD`.
3. **Privacy & Output Invariants:** Never prints subject IDs; stdout prints only `[nested ...]` progress lines; results JSON is strictly write-once (`NeuroADHD/data/athena/results/hybrid_results.json`); checkpoint is null-only (`completed_cohorts` + `null_only: true`).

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

Measured once via `--rehearsal --n-boot 50` on the real label-free cache (`exploratory_label_free_cache.npz`) with synthetic stratified 45%-positive labels (`n_workers = 1`):
- **All Rehearsal Stages:** `load_label_free_inputs` (`0.125 s`, PASS), `build_cohorts` (`0.069 s`, PASS), `run_full_hybrid_analysis` (`689.369 s`, PASS), `write_rehearsal_results` (PASS); `0` failed configs in both `primary_564` and `all_620`.
- **Warnings:** `18` total (`ConvergenceWarning: 18` from `LinearSVC`, `0` deprecation/other warnings).
- **Peak Memory (`resource.getrusage`):** `peak_rss_mb = 2819.73 MB` (~`2.75 GiB` on `8 GiB` host), `child_max_rss_mb = 1.0 MB`.
- **Rehearsal Phase Timings (`n_boot = 50`):**
  - `cov_precompute_sec`: `0.353 s`
  - `primary_564`: `tangent_precompute_sec = 226.769 s`, `nested_loio_sec = 107.929 s`, `bootstrap_sec = 1.838 s` (`total = 336.662 s`)
  - `all_620`: `tangent_precompute_sec = 231.207 s`, `nested_loio_sec = 118.328 s`, `bootstrap_sec = 1.891 s` (`total = 351.702 s`)
- **Extrapolated Total for Real Run (`n_boot = 2000`, `n_workers = 1` — *ESTIMATE*):**
  - `primary_564` estimate: **`~408.2 s`** (~`6.8 min`)
  - `all_620` estimate: **`~425.2 s`** (~`7.1 min`)
  - **Total estimated runtime:** **`~833.7 s` (`~13.9 min`, *estimate*)** — well below the `4 hour` ceiling (no budget cuts needed).
