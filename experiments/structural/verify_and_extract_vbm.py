"""Verify DARTEL_mwrc1.tar.gz, check 564 coverage & MNI alignment, resample CC200 (NN), and extract 190 ROI GM means."""
from __future__ import annotations

import hashlib
import json
import re
import tarfile
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform

ROOT = Path("/Users/apple/Documents/Codex/2026-09-29/down")
STAGING = ROOT / "NeuroADHD/data/athena/staging"
OUT_DIR = Path(__file__).resolve().parent
EXTRACT_DIR = OUT_DIR / "extracted"
ART_DIR = Path("/Users/apple/.gemini/antigravity/brain/72beb8f0-e8f4-4500-a3b7-f02ea5ad3a8c")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def norm_sid(raw: str) -> str:
    return str(raw).strip().lstrip("0") or "0"


def main() -> None:
    archive = STAGING / "DARTEL_mwrc1.tar.gz"
    assert archive.exists(), f"Missing {archive}"
    sz = archive.stat().st_size
    with open(archive, "rb") as f:
        magic = f.read(2)
    assert magic == b"\x1f\x8b", f"Not a gzip file (magic={magic!r})"
    digest = sha256_file(archive)
    print(f"Archive: {archive.name} | size={sz:,} bytes | sha256={digest}")

    # Load 564 Study 2 subjects & sites
    z = np.load(ROOT / "NeuroADHD/data/athena/features/exploratory_label_free_cache.npz", allow_pickle=True)
    mask564 = z["exclude_primary_050"] == 0
    sids564 = [norm_sid(s) for s in z["subject_ids"][mask564]]
    sites564 = z["institutions"][mask564]
    target_set = set(sids564)
    assert len(target_set) == 564

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    n_total_files = 0
    matched_files: Dict[str, Path] = {}
    sample_names = []

    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            n_total_files += 1
            if len(sample_names) < 8:
                sample_names.append(m.name)
            fname = Path(m.name).name
            if not (fname.endswith(".nii") or fname.endswith(".nii.gz")):
                continue
            # Match 5-7 digit subject ID in filename/path
            match = re.search(r"(\d{5,7})", m.name)
            if not match:
                continue
            sid = norm_sid(match.group(1))
            if sid not in target_set:
                continue
            out_p = EXTRACT_DIR / f"{sid}_{fname}"
            if not out_p.exists():
                out_p.write_bytes(tf.extractfile(m).read())
            if sid not in matched_files:
                matched_files[sid] = out_p

    print(f"Archive integrity OK: total_files={n_total_files}, sample={sample_names[:4]}")

    coverage = {}
    missing = []
    for s in sorted(np.unique(sites564)):
        idx = np.where(sites564 == s)[0]
        cnt = sum(1 for i in idx if sids564[i] in matched_files)
        coverage[str(s)] = {"total": int(len(idx)), "matched": cnt}
    for sid in sids564:
        if sid not in matched_files:
            missing.append(sid)

    print("Per-site coverage:", coverage)
    if missing:
        raise RuntimeError(f"MISSING VBM MAPS for {len(missing)} subjects: {missing[:15]}")

    # Check MNI space & header of VBM maps
    first_img = nib.load(str(matched_files[sids564[0]]))
    vbm_shape = first_img.shape[:3]
    vbm_affine = first_img.affine
    hdr = first_img.header
    sform_code = int(hdr["sform_code"])
    qform_code = int(hdr["qform_code"])
    descrip = str(hdr["descrip"].tobytes().decode("latin1", errors="ignore")).strip("\x00 ")
    vox_sizes = tuple(round(float(x), 3) for x in hdr.get_zooms()[:3])
    # Bounding box in world mm
    corners = np.array([[i, j, k, 1] for i in (0, vbm_shape[0]-1) for j in (0, vbm_shape[1]-1) for k in (0, vbm_shape[2]-1)])
    world_corners = (vbm_affine @ corners.T).T[:, :3]
    bbox_min = world_corners.min(axis=0).round(1).tolist()
    bbox_max = world_corners.max(axis=0).round(1).tolist()
    print(f"VBM header: shape={vbm_shape}, vox={vox_sizes}mm, sform_code={sform_code}, qform_code={qform_code}, bbox_mm=({bbox_min}, {bbox_max}), descrip='{descrip}'")

    # Confirm all 564 VBM maps share identical shape & affine
    for sid in sids564:
        im = nib.load(str(matched_files[sid]))
        assert im.shape[:3] == vbm_shape, f"Shape mismatch for {sid}: {im.shape}"
        assert np.allclose(im.affine, vbm_affine, atol=1e-3), f"Affine mismatch for {sid}"

    # Load CC200 atlas (from local_features or ADHD200_CC200_TCs_filtfix.tar.gz)
    atlas_src = ROOT / "experiments/local_features/extracted/ADHD200_parcellate_200.nii.gz"
    if not atlas_src.exists():
        with tarfile.open(STAGING / "ADHD200_CC200_TCs_filtfix.tar.gz", "r:gz") as tf:
            m = tf.getmember("templates/ADHD200_parcellate_200.nii.gz")
            atlas_src = EXTRACT_DIR / "ADHD200_parcellate_200.nii.gz"
            atlas_src.write_bytes(tf.extractfile(m).read())
    atlas_img = nib.load(str(atlas_src))
    atlas_data = np.rint(atlas_img.get_fdata()).astype(np.int32)

    # Nearest-neighbor resample CC200 atlas -> VBM grid:
    # For voxel v_vbm, corresponding v_atlas = inv(atlas_affine) @ vbm_affine @ v_vbm
    T_vbm_to_atlas = np.linalg.inv(atlas_img.affine) @ vbm_affine
    atlas_resamp = affine_transform(
        atlas_data,
        matrix=T_vbm_to_atlas[:3, :3],
        offset=T_vbm_to_atlas[:3, 3],
        output_shape=vbm_shape,
        order=0,
        mode="constant",
        cval=0,
    ).astype(np.int32)

    roi_meta = json.loads((ROOT / "NeuroADHD/data/athena/features/dev_valid_roi_set.json").read_text(encoding="utf-8"))
    kept_roi_ids = [int(r.split("_")[1]) for r in roi_meta["kept_roi_names"]]
    assert len(kept_roi_ids) == 190

    roi_masks = [atlas_resamp == rid for rid in kept_roi_ids]
    vox_counts = [int(m.sum()) for m in roi_masks]
    print(f"Resampled CC200 on VBM grid: ROIs={len(kept_roi_ids)}, min_vox={min(vox_counts)}, median_vox={int(np.median(vox_counts))}, max_vox={max(vox_counts)}, zero_vox_rois={sum(1 for c in vox_counts if c == 0)}")
    assert all(c > 0 for c in vox_counts), "Some ROI has 0 voxels after resampling!"

    # Extract (564, 190) GM means & accumulate grand mean VBM volume for overlay check
    X_gm = np.zeros((564, 190), dtype=np.float64)
    mean_vol = np.zeros(vbm_shape, dtype=np.float64)
    for i, sid in enumerate(sids564):
        vol = nib.load(str(matched_files[sid])).get_fdata()
        if vol.ndim == 4:
            vol = vol[..., 0]
        assert np.isfinite(vol).all(), f"Non-finite values in {sid}"
        mean_vol += vol
        X_gm[i] = [float(np.mean(vol[m])) for m in roi_masks]
    mean_vol /= len(sids564)

    # Check mean GM inside CC200 mask vs outside CC200 mask (MNI alignment sanity check)
    inside_gm = float(np.mean(mean_vol[atlas_resamp > 0]))
    outside_gm = float(np.mean(mean_vol[atlas_resamp == 0]))
    print(f"Alignment sanity check: mean GM inside CC200={inside_gm:.4f}, outside CC200={outside_gm:.4f}")
    assert inside_gm > outside_gm * 2.0, "Alignment sanity check failed (inside GM not higher than outside)!"

    # Save 3-plane overlay image (axial, coronal, sagittal)
    cx, cy, cz = vbm_shape[0] // 2, vbm_shape[1] // 2, vbm_shape[2] // 2
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5), dpi=160)
    slices = [
        (mean_vol[:, :, cz].T, (atlas_resamp[:, :, cz] > 0).T, f"Axial z={cz}"),
        (mean_vol[:, cy, :].T, (atlas_resamp[:, cy, :] > 0).T, f"Coronal y={cy}"),
        (mean_vol[cx, :, :].T, (atlas_resamp[cx, :, :] > 0).T, f"Sagittal x={cx}"),
    ]
    for ax, (bg, mask_sl, title) in zip(axes, slices):
        ax.imshow(bg, cmap="gray", origin="lower")
        ax.contour(mask_sl.astype(float), levels=[0.5], colors=["#00E5FF"], linewidths=0.9)
        ax.imshow(np.ma.masked_where(~mask_sl, mask_sl), cmap="cool", alpha=0.22, origin="lower")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle(f"Mean DARTEL GM (N=564) + Nearest-Neighbor Resampled CC200 Atlas\n{vbm_shape}, {vox_sizes} mm, sform={sform_code}", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "vbm_cc200_overlay.png", bbox_inches="tight", dpi=160)
    fig.savefig(ART_DIR / "vbm_cc200_overlay.png", bbox_inches="tight", dpi=160)

    rep = {
        "archive_name": archive.name,
        "archive_bytes": sz,
        "archive_sha256": digest,
        "total_files_in_archive": n_total_files,
        "coverage_per_site": coverage,
        "vbm_shape": list(vbm_shape),
        "vbm_voxel_mm": list(vox_sizes),
        "vbm_sform_code": sform_code,
        "vbm_qform_code": qform_code,
        "vbm_bbox_mm": {"min": bbox_min, "max": bbox_max},
        "vbm_descrip": descrip,
        "vbm_affine": vbm_affine.tolist(),
        "roi_voxel_counts": {"min": min(vox_counts), "median": int(np.median(vox_counts)), "max": max(vox_counts), "all_190_counts": vox_counts},
        "mean_gm_inside_cc200": inside_gm,
        "mean_gm_outside_cc200": outside_gm,
    }
    (OUT_DIR / "vbm_verification_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    np.savez(OUT_DIR / "vbm_gm_564.npz", X_gm=X_gm, sids=np.array(sids564), sites=sites564)
    print("ALL PART 1 CHECKS PASSED! Saved vbm_verification_report.json, vbm_cc200_overlay.png, and vbm_gm_564.npz")


if __name__ == "__main__":
    main()
