#!/usr/bin/env python3
"""
Label-Free Cohort Counter & Stepwise Exclusion Audit.

Prints site-level counts ONLY (NEVER prints subject IDs):
- Raw phenotype rows by site
- Missing phenotype covariate counts (Age, Gender)
- QC_Athena / QC_NIAK pass counts per site
- Multi-class archive + motion retention (N = 620)
- Primary Section 5.3 motion exclusion retention (N = 564)
- Stricter mean FD <= 0.20 mm sensitivity retention
- Flags any active site with fewer than 40 subjects

Never reads any diagnosis label column (DX, Secondary Dx, ADHD*) unless
`count_diagnosis_by_site(...)` is invoked explicitly behind BOTH
`--execute-real` AND annotated Git tag `hybrid-frozen`.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np

from scripts.run_exploratory import SITE_CODE_TO_INSTITUTION, load_labels_last
from scripts.run_hybrid_exploration import (
    REQUIRED_FREEZE_TAG,
    enforce_hybrid_guards,
    load_label_free_inputs,
)

ALL_SITE_CODE_NAMES: Dict[str, str] = {
    "1": "Peking",
    "2": "Brown",
    "3": "KKI",
    "4": "NeuroIMAGE",
    "5": "NYU",
    "6": "OHSU",
    "7": "Pittsburgh",
    "8": "WashU",
}
LOW_SITE_THRESHOLD = 40
STRICT_FD_THRESHOLD_MM = 0.20


def compute_label_free_site_counts(
    data_root: Path = Path("NeuroADHD/data/athena"),
    cache_path: Optional[Path] = Path("NeuroADHD/data/athena/features/exploratory_label_free_cache.npz"),
    min_site_threshold: int = LOW_SITE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Count subjects per site across phenotype, QC, archive/motion (N=620),
    and primary FD exclusion (N=564) WITHOUT reading any diagnosis column.
    """
    phenotypes_tsv = data_root / "phenotypes" / "adhd200_preprocessed_phenotypics.tsv"
    pheno_stats: Dict[str, Dict[str, int]] = defaultdict(
        lambda: {
            "pheno_total": 0,
            "missing_age": 0,
            "missing_sex": 0,
            "qc_athena_pass": 0,
            "qc_athena_fail_or_na": 0,
            "qc_niak_pass": 0,
            "qc_niak_fail_or_na": 0,
        }
    )

    with open(phenotypes_tsv, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter="\t")
        # Never touch DX / ADHD columns; inspect strictly non-label columns
        for row in reader:
            code = str(row.get("Site", "")).strip()
            site = ALL_SITE_CODE_NAMES.get(code, f"SiteCode_{code}")
            st = pheno_stats[site]
            st["pheno_total"] += 1

            age_str = str(row.get("Age", "")).strip()
            try:
                v = float(age_str)
                if not math.isfinite(v):
                    raise ValueError
            except ValueError:
                st["missing_age"] += 1

            sex_str = str(row.get("Gender", "")).strip()
            try:
                v = float(sex_str)
                if not math.isfinite(v):
                    raise ValueError
            except ValueError:
                st["missing_sex"] += 1

            if str(row.get("QC_Athena", "")).strip() == "1":
                st["qc_athena_pass"] += 1
            else:
                st["qc_athena_fail_or_na"] += 1

            if str(row.get("QC_NIAK", "")).strip() == "1":
                st["qc_niak_pass"] += 1
            else:
                st["qc_niak_fail_or_na"] += 1

    inputs = load_label_free_inputs(data_root=data_root, cache_path=cache_path, force_rebuild=False)
    inst = np.asarray([str(s) for s in inputs.institutions])
    excl_050 = np.asarray(inputs.exclude_primary_050, dtype=np.int64)
    mean_fd = np.asarray(inputs.motion_covariates[:, 0], dtype=np.float64)
    as_cov = np.asarray(inputs.age_sex_covariates, dtype=np.float64)

    included_sites = sorted(set(SITE_CODE_TO_INSTITUTION.values()))
    per_site: Dict[str, Dict[str, Any]] = {}
    flagged_lt_40: Dict[str, List[str]] = {"n_620": [], "n_564": [], "strict_fd_020": []}

    for site in sorted(pheno_stats.keys()):
        p = dict(pheno_stats[site])
        if site in included_sites:
            m_all = inst == site
            m_clean = m_all & (excl_050 == 0)
            m_strict = m_all & (mean_fd <= STRICT_FD_THRESHOLD_MM)
            n_620 = int(np.sum(m_all))
            n_564 = int(np.sum(m_clean))
            n_strict = int(np.sum(m_strict))
            n_excl_motion = n_620 - n_564
            n_omitted_archive_or_motion = p["pheno_total"] - n_620
            miss_age_620 = int(np.sum(np.isnan(as_cov[m_all, 0])))
            miss_sex_620 = int(np.sum(np.isnan(as_cov[m_all, 1])))
            flags = {
                "n_620_lt_40": n_620 < min_site_threshold,
                "n_564_lt_40": n_564 < min_site_threshold,
                "strict_fd_020_lt_40": n_strict < min_site_threshold,
            }
            if flags["n_620_lt_40"]:
                flagged_lt_40["n_620"].append(site)
            if flags["n_564_lt_40"]:
                flagged_lt_40["n_564"].append(site)
            if flags["strict_fd_020_lt_40"]:
                flagged_lt_40["strict_fd_020"].append(site)
            per_site[site] = {
                "included_multiclass": True,
                **p,
                "omitted_missing_archive_or_motion": n_omitted_archive_or_motion,
                "retained_n620": n_620,
                "excluded_primary_motion_050": n_excl_motion,
                "retained_n564": n_564,
                "retained_strict_fd_020": n_strict,
                "retained_n620_missing_age": miss_age_620,
                "retained_n620_missing_sex_imputed_in_fold": miss_sex_620,
                "flags_lt_40": flags,
            }
        else:
            per_site[site] = {
                "included_multiclass": False,
                "exclusion_reason": "Single-class or pending labels (excluded a priori)",
                **p,
                "retained_n620": 0,
                "retained_n564": 0,
            }

    totals = {
        "pheno_total_all_sites": int(sum(v["pheno_total"] for v in pheno_stats.values())),
        "retained_n620_total": int(len(inst)),
        "retained_n564_total": int(np.sum(excl_050 == 0)),
        "excluded_primary_motion_total": int(np.sum(excl_050 != 0)),
        "retained_strict_fd_020_total": int(np.sum(mean_fd <= STRICT_FD_THRESHOLD_MM)),
        "flagged_sites_lt_40": flagged_lt_40,
    }
    return {
        "label_free": True,
        "min_site_threshold": min_site_threshold,
        "strict_fd_threshold_mm": STRICT_FD_THRESHOLD_MM,
        "totals": totals,
        "per_site": per_site,
    }


def count_diagnosis_by_site(
    execute_real: bool = False,
    data_root: Path = Path("NeuroADHD/data/athena"),
    cache_path: Optional[Path] = Path("NeuroADHD/data/athena/features/exploratory_label_free_cache.npz"),
    tag_name: str = REQUIRED_FREEZE_TAG,
    min_site_threshold: int = LOW_SITE_THRESHOLD,
) -> Dict[str, Any]:
    """
    Separate guarded diagnosis-by-site counter.
    Strictly refuses to read any DX column unless `--execute-real` AND `hybrid-frozen` guard passes.
    Returns aggregate counts only (zero subject IDs).
    """
    enforce_hybrid_guards(execute_real=execute_real, tag_name=tag_name)
    inputs = load_label_free_inputs(data_root=data_root, cache_path=cache_path, force_rebuild=False)
    phenotypes_tsv = data_root / "phenotypes" / "adhd200_preprocessed_phenotypics.tsv"
    labels = load_labels_last(phenotypes_tsv, inputs.subject_ids)

    inst = np.asarray([str(s) for s in inputs.institutions])
    excl_050 = np.asarray(inputs.exclude_primary_050, dtype=np.int64)
    out: Dict[str, Any] = {}
    for cohort_label, mask_base in [("N620", np.ones(len(labels), dtype=bool)), ("N564", excl_050 == 0)]:
        site_counts: Dict[str, Dict[str, Any]] = {}
        for site in sorted(set(inst.tolist())):
            m = mask_base & (inst == site)
            n_tot = int(np.sum(m))
            n_adhd = int(np.sum(labels[m] == 1))
            n_tdc = int(np.sum(labels[m] == 0))
            site_counts[site] = {
                "total": n_tot,
                "tdc": n_tdc,
                "adhd": n_adhd,
                "lt_40_flag": n_tot < min_site_threshold,
            }
        out[cohort_label] = site_counts
    return {"guarded_labels_read": True, "cohorts": out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Label-free cohort step counter (no subject IDs).")
    parser.add_argument(
        "--with-diagnosis-counts",
        action="store_true",
        help="Include diagnosis counts per site (requires --execute-real and hybrid-frozen tag).",
    )
    parser.add_argument(
        "--execute-real",
        action="store_true",
        help="Authorization flag required for guarded diagnosis-by-site counts.",
    )
    args = parser.parse_args()

    report: Dict[str, Any] = compute_label_free_site_counts()
    if args.with_diagnosis_counts:
        report["diagnosis_counts"] = count_diagnosis_by_site(execute_real=args.execute_real)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
