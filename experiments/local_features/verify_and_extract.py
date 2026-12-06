"""Part 1: Verify 16 NITRC fALFF/ReHo archives, extract to experiments/local_features/, and check alignment/coverage/scaling."""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
from pathlib import Path
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np

ROOT = Path("/Users/apple/Documents/Codex/2026-09-29/down")
STAGING = ROOT / "NeuroADHD/data/athena/staging"
OUT_DIR = Path(__file__).resolve().parent
EXTRACT_DIR = OUT_DIR / "extracted"

ARCHIVE_NAMES = [
    "KKI_falff_filtfix.tar.gz",
    "KKI_reho_filtfix.tar.gz",
    "NYU_falff_filtfix.tar.gz",
    "NYU_reho_filtfix.tar.gz",
    "NeuroIMAGE_falff_filtfix.tar.gz",
    "NeuroIMAGE_reho_filtfix.tar.gz",
    "OHSU_falff_filtfix.tar.gz",
    "OHSU_reho_filtfix.tar.gz",
    "Peking_1_falff_filtfix.tar.gz",
    "Peking_1_reho_filtfix.tar.gz",
    "Peking_2_falff_filtfix.tar.gz",
    "Peking_2_reho_filtfix.tar.gz",
    "Peking_3_falff_filtfix.tar.gz",
    "Peking_3_reho_filtfix.tar.gz",
    "falff_testRelease.tar",
    "reho_testRelease.tar",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_sid(raw: str) -> str:
    return str(raw).strip().lstrip("0") or "0"


def main() -> None:
    # 1. Confirm project identity
    cache_path = ROOT / "NeuroADHD/data/athena/features/exploratory_label_free_cache.npz"
    tcs_tar = STAGING / "ADHD200_CC200_TCs_filtfix.tar.gz"
    roi_meta_path = ROOT / "NeuroADHD/data/athena/features/dev_valid_roi_set.json"
    assert cache_path.exists() and tcs_tar.exists() and roi_meta_path.exists(), "Project mismatch!"

    # 2. Check all 16 archives: size, SHA-256, integrity
    archive_records = []
    total_bytes = 0
    for name in ARCHIVE_NAMES:
        p = STAGING / name
        if not p.exists():
            raise FileNotFoundError(f"Missing archive: {p}")
        sz = p.stat().st_size
        total_bytes += sz
        digest = sha256_file(p)
        mode = "r:gz" if name.endswith(".tar.gz") else "r:"
        n_members = 0
        with tarfile.open(p, mode) as tf:
            for m in tf.getmembers():
                if m.isfile():
                    n_members += 1
                    # Verify member stream readability
                    fobj = tf.extractfile(m)
                    assert fobj is not None
                    _ = fobj.read(64)
        archive_records.append({"name": name, "bytes": sz, "sha256": digest, "n_files": n_members})
        print(f"VERIFIED {name:32s} | {sz:10,d} bytes | files={n_members:4d} | sha256={digest[:16]}...")

    print(f"TOTAL ARCHIVE BYTES: {total_bytes:,} (expected 246,961,673)")
    assert total_bytes == 246_961_673, f"Total byte mismatch: {total_bytes} != 246961673"

    # 3. Extract CC200 atlas template into extracted/
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    atlas_out = EXTRACT_DIR / "ADHD200_parcellate_200.nii.gz"
    if not atlas_out.exists():
        with tarfile.open(tcs_tar, "r:gz") as tf:
            m = tf.getmember("templates/ADHD200_parcellate_200.nii.gz")
            atlas_out.write_bytes(tf.extractfile(m).read())

    atlas_img = nib.load(str(atlas_out))
    atlas_data = np.rint(atlas_img.get_fdata()).astype(int)
    atlas_shape = atlas_data.shape
    atlas_affine = atlas_img.affine

    roi_meta = json.loads(roi_meta_path.read_text(encoding="utf-8"))
    kept_roi_ids = [int(r.split("_")[1]) for r in roi_meta["kept_roi_names"]]
    assert len(kept_roi_ids) == 190
    roi_masks = [atlas_data == rid for rid in kept_roi_ids]
    voxel_counts = [int(m.sum()) for m in roi_masks]
    print(f"CC200 Atlas: shape={atlas_shape}, ROIs={len(kept_roi_ids)}, voxels/ROI min={min(voxel_counts)}, median={int(np.median(voxel_counts))}, max={max(voxel_counts)}")

    # 4. Load Study 2 564 subject IDs and sites
    z = np.load(cache_path, allow_pickle=True)
    mask564 = z["exclude_primary_050"] == 0
    sids564 = [norm_sid(s) for s in z["subject_ids"][mask564]]
    sites564 = z["institutions"][mask564]
    target_set = set(sids564)
    assert len(target_set) == 564

    # 5. Extract fALFF and ReHo rest_1 maps for target subjects into experiments/local_features/extracted/
    falff_dir = EXTRACT_DIR / "falff"
    reho_dir = EXTRACT_DIR / "reho"
    falff_dir.mkdir(exist_ok=True)
    reho_dir.mkdir(exist_ok=True)

    falff_files: Dict[str, Tuple[Path, str]] = {}  # sid -> (path, source_archive)
    reho_files: Dict[str, Tuple[Path, str]] = {}

    for name in ARCHIVE_NAMES:
        p = STAGING / name
        mode = "r:gz" if name.endswith(".tar.gz") else "r:"
        is_falff = "falff" in name.lower()
        is_test_rel = "testrelease" in name.lower()
        release_tag = "test_release" if is_test_rel else "train_release"
        dest_base = falff_dir if is_falff else reho_dir
        target_dict = falff_files if is_falff else reho_files

        with tarfile.open(p, mode) as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                fname = Path(m.name).name
                if not fname.endswith(".nii.gz"):
                    continue
                # Match rest_1 (or session_1_rest_1) — avoid rest_2 / rest_3
                if "rest_2" in fname or "rest_3" in fname or "rest2" in fname or "rest3" in fname:
                    continue
                # Extract 7-digit or numeric subject ID from filename
                # e.g. sfnwmrda0010001_session_1_rest_1_falff.nii.gz or ..._rest_1_ReHo.nii.gz
                match = re.search(r"(\d{5,7})_session_1_rest_?1", fname)
                if not match:
                    # Try generic digits after prefix
                    match = re.search(r"[a-zA-Z_](\d{5,7})_", fname)
                if not match:
                    continue
                sid = norm_sid(match.group(1))
                if sid not in target_set:
                    continue
                out_file = dest_base / f"{sid}_{fname}"
                if not out_file.exists():
                    out_file.write_bytes(tf.extractfile(m).read())
                if sid not in target_dict:
                    target_dict[sid] = (out_file, release_tag)

    # Check per-site coverage
    coverage = {}
    missing_falff, missing_reho = [], []
    for s in sorted(np.unique(sites564)):
        idx = np.where(sites564 == s)[0]
        nf = sum(1 for i in idx if sids564[i] in falff_files)
        nr = sum(1 for i in idx if sids564[i] in reho_files)
        coverage[s] = {"total": int(len(idx)), "falff": nf, "reho": nr}
    for sid in sids564:
        if sid not in falff_files:
            missing_falff.append(sid)
        if sid not in reho_files:
            missing_reho.append(sid)

    print("Per-site coverage:", coverage)
    if missing_falff or missing_reho:
        print(f"MISSING MAPS! missing_falff={len(missing_falff)} ({missing_falff[:10]}), missing_reho={len(missing_reho)} ({missing_reho[:10]})")
        raise RuntimeError("Missing fALFF or ReHo maps for some subjects!")

    # 6. Check space/affine alignment, extract ROI means, and compare train vs test_release scaling
    X_falff = np.zeros((564, 190), dtype=np.float64)
    X_reho = np.zeros((564, 190), dtype=np.float64)
    falff_stats = {"train_release": [], "test_release": []}
    reho_stats = {"train_release": [], "test_release": []}
    affine_mismatches = 0
    shape_mismatches = 0

    for i, sid in enumerate(sids564):
        for kind, fdict, X_mat, st_dict in [
            ("falff", falff_files, X_falff, falff_stats),
            ("reho", reho_files, X_reho, reho_stats),
        ]:
            fpath, rel_tag = fdict[sid]
            img = nib.load(str(fpath))
            if img.shape[:3] != atlas_shape:
                shape_mismatches += 1
            if not np.allclose(img.affine, atlas_affine, atol=1e-3):
                affine_mismatches += 1
            vol = img.get_fdata()
            if vol.ndim == 4:
                vol = vol[..., 0]
            assert np.isfinite(vol).all(), f"Non-finite values in {fpath}"
            means = np.array([float(np.mean(vol[m])) for m in roi_masks], dtype=np.float64)
            X_mat[i] = means
            st_dict[rel_tag].append({
                "mean": float(np.mean(means)),
                "std": float(np.std(means)),
                "p05": float(np.percentile(means, 5)),
                "p95": float(np.percentile(means, 95)),
            })

    print(f"Alignment check: shape_mismatches={shape_mismatches}, affine_mismatches={affine_mismatches}")
    assert shape_mismatches == 0 and affine_mismatches == 0, "Spatial alignment mismatch!"

    def summarize_rel(lst):
        return {
            "n": len(lst),
            "mean": float(np.mean([x["mean"] for x in lst])) if lst else None,
            "std": float(np.mean([x["std"] for x in lst])) if lst else None,
            "p05": float(np.mean([x["p05"] for x in lst])) if lst else None,
            "p95": float(np.mean([x["p95"] for x in lst])) if lst else None,
        }

    scaling_summary = {
        "falff_train_release": summarize_rel(falff_stats["train_release"]),
        "falff_test_release": summarize_rel(falff_stats["test_release"]),
        "reho_train_release": summarize_rel(reho_stats["train_release"]),
        "reho_test_release": summarize_rel(reho_stats["test_release"]),
    }
    print("Scaling consistency (train_release vs test_release):")
    print(json.dumps(scaling_summary, indent=2))

    report = {
        "archives": archive_records,
        "total_bytes": total_bytes,
        "atlas_shape": list(atlas_shape),
        "n_rois": len(kept_roi_ids),
        "roi_voxel_counts": {"min": min(voxel_counts), "median": int(np.median(voxel_counts)), "max": max(voxel_counts)},
        "coverage_per_site": coverage,
        "shape_mismatches": shape_mismatches,
        "affine_mismatches": affine_mismatches,
        "scaling_summary": scaling_summary,
    }
    (OUT_DIR / "verification_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez(OUT_DIR / "local_features_564.npz", X_falff=X_falff, X_reho=X_reho, sids=np.array(sids564), sites=sites564)
    print("ALL VERIFICATION CHECKS PASSED! Saved verification_report.json and local_features_564.npz")


if __name__ == "__main__":
    main()
