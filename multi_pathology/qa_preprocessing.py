"""
Checks that nnU-Net preprocessing did not lose lesion pixels or change the intensity window.

For every case and foreground class: lesion volume (mL) and number of connected lesions (26-connectivity) in the raw
label vs. in the preprocessed (cropped + resampled) label. Volume is compared in mL because resampling changes the
voxel size. Lesions that vanish entirely are listed. Also reports the intensity range of the preprocessed image,
which must lie inside the configured window after normalization.

Usage: python qa_preprocessing.py -d Dataset510_ChestCombined -c 2d [-np 8]
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import load_json, load_pickle, join
from scipy import ndimage as ndi

from nnunetv2.paths import nnUNet_preprocessed, nnUNet_raw
from nnunetv2.training.dataloading.nnunet_dataset import infer_dataset_class
from nnunetv2.utilities.utils import get_filenames_of_train_images_and_targets

STRUCT = np.ones((3, 3, 3), bool)


def check(args):
    case, raw_label, folder, classes, ignore = args
    ref = sitk.ReadImage(raw_label)
    raw = sitk.GetArrayFromImage(ref)
    raw_voxel_ml = float(np.prod(ref.GetSpacing())) / 1000.
    ds = infer_dataset_class(folder)(folder, [case])
    data, seg, _ = ds.load_case(case)
    props = load_pickle(join(folder, case + '.pkl'))
    seg = np.asarray(seg[0])
    spacing = props.get('spacing') or props['sitk_stuff']['spacing'][::-1]
    pre_voxel_ml = float(np.prod(spacing)) / 1000.
    out = {'raw_shape': list(raw.shape), 'pre_shape': list(seg.shape), 'raw_spacing_zyx': list(ref.GetSpacing()[::-1]),
           'pre_spacing_zyx': [float(s) for s in spacing],
           'image_min': float(np.min(data[0])), 'image_max': float(np.max(data[0])), 'classes': {}}
    for c in classes:
        r, p = raw == c, seg == c
        if not r.any() and not p.any():
            continue
        lab, n_raw = ndi.label(r, STRUCT)
        _, n_pre = ndi.label(p, STRUCT)
        sizes = ndi.sum(r, lab, range(1, n_raw + 1)) * raw_voxel_ml if n_raw else []
        out['classes'][int(c)] = {'raw_ml': float(r.sum() * raw_voxel_ml), 'pre_ml': float(p.sum() * pre_voxel_ml),
                                  'raw_lesions': int(n_raw), 'pre_lesions': int(n_pre),
                                  'smallest_raw_lesion_ml': float(min(sizes)) if n_raw else None}
    return case, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-d', required=True)
    ap.add_argument('-c', required=True)
    ap.add_argument('-p', default='nnUNetPlans')
    ap.add_argument('-np', type=int, default=8)
    args = ap.parse_args()
    raw_dir = join(nnUNet_raw, args.d)
    dj = load_json(join(raw_dir, 'dataset.json'))
    plans = load_json(join(nnUNet_preprocessed, args.d, args.p + '.json'))
    folder = join(nnUNet_preprocessed, args.d, plans['configurations'][args.c]['data_identifier'])
    ignore = dj['labels'].get('ignore')
    classes = [v for k, v in dj['labels'].items() if v != 0 and k != 'ignore']
    files = get_filenames_of_train_images_and_targets(raw_dir, dj)
    jobs = [(c, f['label'], folder, classes, ignore) for c, f in sorted(files.items())]
    with ProcessPoolExecutor(args.np) as ex:
        res = dict(ex.map(check, jobs))
    summary = {}
    for c in classes:
        rows = [r['classes'][c] for r in res.values() if c in r['classes']]
        if not rows:
            continue
        raw_ml = sum(r['raw_ml'] for r in rows); pre_ml = sum(r['pre_ml'] for r in rows)
        lost = [(case, r['classes'][c]) for case, r in res.items() if c in r['classes'] and
                r['classes'][c]['raw_lesions'] > 0 and r['classes'][c]['pre_lesions'] == 0]
        summary[c] = {'cases': len(rows), 'raw_ml_total': raw_ml, 'pre_ml_total': pre_ml,
                      'volume_ratio': pre_ml / raw_ml if raw_ml else None,
                      'raw_lesions_total': sum(r['raw_lesions'] for r in rows),
                      'pre_lesions_total': sum(r['pre_lesions'] for r in rows),
                      'cases_where_all_lesions_vanished': [x[0] for x in lost],
                      'worst_case_volume_ratio': min(((r['pre_ml'] / r['raw_ml']), case) for case, r0 in res.items()
                                                     for r in [r0['classes'].get(c)] if r and r['raw_ml'] > 0)}
    norm = plans['foreground_intensity_properties_per_channel']['0']
    summary['intensity'] = {'window_hu': [norm['percentile_00_5'], norm['percentile_99_5']],
                            'expected_normalized_range': [(norm['percentile_00_5'] - norm['mean']) / norm['std'],
                                                          (norm['percentile_99_5'] - norm['mean']) / norm['std']],
                            'observed_min': min(r['image_min'] for r in res.values()),
                            'observed_max': max(r['image_max'] for r in res.values())}
    out = join(nnUNet_preprocessed, args.d, f'qa_preprocessing_{args.c}.json')
    with open(out, 'w') as f:
        json.dump({'summary': summary, 'per_case': res}, f, indent=1)
    print(json.dumps(summary, indent=1))
    print('written to', out)


if __name__ == '__main__':
    main()
