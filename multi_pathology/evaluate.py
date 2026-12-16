"""
Per-source evaluation for partially annotated test data, in the original image space (predictions as exported by
nnU-Net, i.e. resampled back to the original grid).

For every case only the class its source annotates is scored (COVID -> ggo, LIDC -> nodule, FUMPE -> pe). LIDC
ignore voxels (label 4) are removed from both prediction and reference before scoring, and predicted components that
touch an ignore region are not counted as false-positive lesions.

Metrics per case: Dice, IoU, precision, recall (sensitivity), specificity, HD95 and ASSD (mm), surface Dice at 2 mm,
reference / predicted volume (mL), lesion-level detection (reference components hit, false-positive predicted
components; 26-connectivity). Aggregates: mean +/- std over cases, plus pooled ('global') Dice, lesion sensitivity
and false positives per scan.

Usage:
  python evaluate.py --pred DIR --test-json test_set.json --raw-dir DATASET510 --out metrics.json
         [--label-map covid_:1 ...]   (class value in the prediction files; default: combined labels 1/2/3)
         [--only-prefix covid_]       (e.g. for a single-pathology baseline whose predictions use label 1)
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

SOURCE_CLASS = {'covid_': 1, 'lidc_': 2, 'fumpe_': 3}
IGNORE = 4
SURFACE_TOL_MM = 2.0


def _surface(mask):
    return mask & ~ndi.binary_erosion(mask, np.ones((3, 3, 3), bool))


def surface_metrics(pred, ref, spacing_zyx):
    if not pred.any() or not ref.any():
        return np.nan, np.nan, np.nan
    # crop to the union bounding box (+ margin) for speed
    union = pred | ref
    sl = ndi.find_objects(union.astype(np.uint8))[0]
    sl = tuple(slice(max(s.start - 3, 0), s.stop + 3) for s in sl)
    p, r = pred[sl], ref[sl]
    sp, sr = _surface(p), _surface(r)
    dt_r = ndi.distance_transform_edt(~sr, sampling=spacing_zyx)
    dt_p = ndi.distance_transform_edt(~sp, sampling=spacing_zyx)
    d_pr, d_rp = dt_r[sp], dt_p[sr]
    all_d = np.concatenate([d_pr, d_rp])
    nsd = ((d_pr <= SURFACE_TOL_MM).sum() + (d_rp <= SURFACE_TOL_MM).sum()) / max(len(all_d), 1)
    return float(np.percentile(all_d, 95)), float(all_d.mean()), float(nsd)


def lesion_detection(pred, ref, ignore):
    struct = np.ones((3, 3, 3), bool)
    lr, nr = ndi.label(ref, struct)
    lp, npred = ndi.label(pred, struct)
    hit = np.unique(lr[pred & (lr > 0)])
    detected = int((hit > 0).sum())
    touching = set(np.unique(lp[(lp > 0) & (ref | ignore)]).tolist()) - {0}
    fp = npred - len(touching)
    return nr, detected, int(fp)


def evaluate_case(args):
    case, pred_file, ref_file, pred_label = args
    cls = SOURCE_CLASS[[p for p in SOURCE_CLASS if case.startswith(p)][0]]
    ref_img = sitk.ReadImage(ref_file)
    pred_img = sitk.ReadImage(pred_file)
    ref_arr = sitk.GetArrayFromImage(ref_img)
    pred_arr = sitk.GetArrayFromImage(pred_img)
    assert ref_arr.shape == pred_arr.shape, f'{case}: shape {pred_arr.shape} vs {ref_arr.shape}'
    assert np.allclose(ref_img.GetSpacing(), pred_img.GetSpacing(), rtol=1e-3), f'{case}: spacing differs'
    spacing_zyx = ref_img.GetSpacing()[::-1]
    ignore = ref_arr == IGNORE
    ref = (ref_arr == cls) & ~ignore
    pred = (pred_arr == pred_label) & ~ignore
    tp = int((pred & ref).sum()); fp = int((pred & ~ref).sum()); fn = int((~pred & ref).sum())
    tn = int(ref.size - ignore.sum() - tp - fp - fn)
    voxel_ml = float(np.prod(spacing_zyx)) / 1000.
    hd95, assd, nsd = surface_metrics(pred, ref, spacing_zyx)
    n_ref, n_det, n_fp = lesion_detection(pred, ref, ignore)
    denom = 2 * tp + fp + fn
    return case, {
        'class': cls, 'tp': tp, 'fp': fp, 'fn': fn,
        'dice': 2 * tp / denom if denom else np.nan,
        'iou': tp / (tp + fp + fn) if denom else np.nan,
        'precision': tp / (tp + fp) if tp + fp else np.nan,
        'recall': tp / (tp + fn) if tp + fn else np.nan,
        'specificity': tn / (tn + fp) if tn + fp else np.nan,
        'hd95_mm': hd95, 'assd_mm': assd, f'surface_dice_{SURFACE_TOL_MM:g}mm': nsd,
        'ref_volume_ml': (tp + fn) * voxel_ml, 'pred_volume_ml': (tp + fp) * voxel_ml,
        'abs_volume_error_ml': abs(fp - fn) * voxel_ml,
        'ref_lesions': n_ref, 'detected_lesions': n_det, 'fp_lesions': n_fp,
        'other_classes_predicted_voxels': {int(c): int((pred_arr == c).sum()) for c in np.unique(pred_arr)
                                           if c not in (0, pred_label)},
    }


def summarize(per_case):
    out = {}
    for prefix, cls in SOURCE_CLASS.items():
        rows = [r for c, r in per_case.items() if c.startswith(prefix)]
        if not rows:
            continue
        agg = {'n_cases': len(rows)}
        for k in ('dice', 'iou', 'precision', 'recall', 'specificity', 'hd95_mm', 'assd_mm',
                  f'surface_dice_{SURFACE_TOL_MM:g}mm', 'abs_volume_error_ml', 'ref_volume_ml', 'pred_volume_ml'):
            v = np.array([r[k] for r in rows], float)
            agg[k] = {'mean': float(np.nanmean(v)) if np.isfinite(v).any() else None,
                      'std': float(np.nanstd(v)) if np.isfinite(v).any() else None,
                      'median': float(np.nanmedian(v)) if np.isfinite(v).any() else None,
                      'n_valid': int(np.isfinite(v).sum())}
        tp, fp, fn = (sum(r[k] for r in rows) for k in ('tp', 'fp', 'fn'))
        agg['global_dice'] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        n_ref = sum(r['ref_lesions'] for r in rows)
        agg['lesion_sensitivity'] = sum(r['detected_lesions'] for r in rows) / n_ref if n_ref else None
        agg['fp_lesions_per_scan'] = sum(r['fp_lesions'] for r in rows) / len(rows)
        agg['ref_lesions_total'] = n_ref
        out[prefix.rstrip('_')] = agg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--test-json', required=True)
    ap.add_argument('--raw-dir', required=True, help='Dataset510 folder (labels in test_set.json are relative to it)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--label-map', nargs='*', default=[], help='prefix:label of the class in the prediction files')
    ap.add_argument('--only-prefix', nargs='*', default=None)
    ap.add_argument('-np', type=int, default=8)
    args = ap.parse_args()
    label_map = dict(SOURCE_CLASS)
    for item in args.label_map:
        p, l = item.split(':')
        label_map[p] = int(l)
    test = json.load(open(args.test_json))['test']
    jobs = []
    for case, entry in sorted(test.items()):
        prefix = [p for p in SOURCE_CLASS if case.startswith(p)][0]
        if args.only_prefix and prefix not in args.only_prefix:
            continue
        pred_file = os.path.join(args.pred, case + '.nii.gz')
        if not os.path.isfile(pred_file):
            raise FileNotFoundError(pred_file)
        jobs.append((case, pred_file, os.path.join(args.raw_dir, entry['label']), label_map[prefix]))
    with ProcessPoolExecutor(args.np) as ex:
        per_case = dict(ex.map(evaluate_case, jobs))
    result = {'summary': summarize(per_case), 'per_case': per_case}
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1, default=lambda o: None if isinstance(o, float) and np.isnan(o) else o)
    print(json.dumps(result['summary'], indent=1))


if __name__ == '__main__':
    main()
