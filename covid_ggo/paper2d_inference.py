"""
2D-only inference post-processing following Nguyen et al., "Combination of 2D and 3D nnU-Net for ground glass
opacity segmentation in CT images of Post-COVID-19 patients" (Comput. Biol. Med. 195, 2025, 110376).

What is taken from the paper (2D branch only, no 3D model):
  * Stage 1: a lung mask restricts where lesions may be (3.2). The paper trains a U-Net for it; there is no lung
    model here, so a classical HU-threshold lung mask stands in (see lung_mask()).
  * Intensity window -1000..100 HU for the intensity statistics (3.3.1).
  * Algorithm 6, with every 2D component treated as a "weak GGO": a component is kept only if it overlaps the lung
    mask by more than 20 voxels and its mean intensity exceeds mean - std of the remaining lung (lung minus all
    predictions).

The network prediction itself comes from an existing nnU-Net 2D run; this script does not train or change anything.

Usage:
  python paper2d_inference.py --ct-dir DIR --ct-suffix _0000.nii.gz --pred-dir DIR --out-dir DIR [--label-dir DIR]
"""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk
from skimage.segmentation import clear_border

HU_MIN, HU_MAX = -1000, 100
AIR_THRESHOLD = -320
MIN_LUNG_OVERLAP = 20  # Algorithm 6, lines 12 and 21


def lung_mask(hu, spacing_xy):
    """Classical stand-in for the paper's stage-1 U-Net. hu has shape (x, y, z)."""
    air = hu < AIR_THRESHOLD
    for z in range(air.shape[2]):
        air[:, :, z] = clear_border(air[:, :, z])  # drops the air around the patient
    lab, n = ndi.label(air)
    if n == 0:
        return np.zeros(hu.shape, bool)
    sizes = ndi.sum(air, lab, range(1, n + 1))
    keep = np.argsort(sizes)[::-1][:2] + 1  # paper: keep the 1-2 largest components
    lung = np.isin(lab, keep[sizes[keep - 1] > 0.1 * sizes.max()])
    radius = max(1, int(round(10.0 / float(np.mean(spacing_xy)))))  # ~10 mm, closes dense lesions at the pleura
    se = disk(radius)
    for z in range(lung.shape[2]):
        if lung[:, :, z].any():
            lung[:, :, z] = ndi.binary_fill_holes(ndi.binary_closing(lung[:, :, z], se))
    return lung


def paper_postprocess(pred, hu, lung):
    """Algorithm 6 for a single (2D) model."""
    pred = pred > 0
    if not pred.any() or not lung.any():
        return np.zeros_like(pred)
    hu = np.clip(hu, HU_MIN, HU_MAX)
    lab, n = ndi.label(pred, structure=np.ones((3, 3, 3)))
    ids = np.arange(1, n + 1)
    overlap = ndi.sum(lung, lab, ids)
    rest = lung & ~pred
    mean, std = float(hu[rest].mean()), float(hu[rest].std())
    comp_mean = np.asarray(ndi.mean(hu, lab, ids))
    keep = ids[(overlap > MIN_LUNG_OVERLAP) & (comp_mean > mean - std)]
    return np.isin(lab, keep)


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * np.logical_and(a, b).sum() / s


def save(arr, ref, path):
    nib.save(nib.Nifti1Image(arr.astype(np.uint8), ref.affine, ref.header), str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ct-dir", required=True, type=Path)
    ap.add_argument("--ct-suffix", required=True)
    ap.add_argument("--pred-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--label-dir", type=Path, default=None)
    args = ap.parse_args()

    (args.out_dir / "masks").mkdir(parents=True, exist_ok=True)
    (args.out_dir / "lung").mkdir(exist_ok=True)
    rows = []
    for pred_path in sorted(args.pred_dir.glob("*.nii.gz")):
        case = pred_path.name[:-len(".nii.gz")]
        ct_img = nib.load(str(args.ct_dir / f"{case}{args.ct_suffix}"))
        pred = np.asarray(nib.load(str(pred_path)).dataobj) > 0
        hu = np.asarray(ct_img.dataobj, dtype=np.float32)
        if hu.shape != pred.shape:
            raise ValueError(f"{case}: CT {hu.shape} != prediction {pred.shape}")
        zooms = ct_img.header.get_zooms()
        lung = lung_mask(hu, zooms[:2])
        out = paper_postprocess(pred, hu, lung)
        save(out, ct_img, args.out_dir / "masks" / f"{case}.nii.gz")
        save(lung, ct_img, args.out_dir / "lung" / f"{case}_lung.nii.gz")
        ml = float(np.prod(zooms[:3])) / 1000.0
        row = {"case": case, "lung_ml": lung.sum() * ml, "baseline_ml": pred.sum() * ml, "paper_ml": out.sum() * ml}
        if args.label_dir is not None:
            gt = np.asarray(nib.load(str(args.label_dir / f"{case}.nii.gz")).dataobj) > 0
            row.update(gt_ml=gt.sum() * ml, baseline_dice=dice(pred, gt), paper_dice=dice(out, gt),
                       lesion_in_lung=float(np.logical_and(gt, lung).sum() / max(gt.sum(), 1)))
        rows.append(row)
        print(case, {k: round(v, 3) for k, v in row.items() if k != "case"}, flush=True)

    with open(args.out_dir / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if args.label_dir is not None:
        for k in ("baseline_dice", "paper_dice"):
            print(f"mean {k}: {np.mean([r[k] for r in rows]):.4f}")


if __name__ == "__main__":
    main()
