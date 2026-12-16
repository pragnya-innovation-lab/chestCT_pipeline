"""
Builds Dataset510_ChestCombined from the three single-pathology datasets, plus a held-out test set and the
train/validation split.

Labels: 0 background, 1 ggo (COVID-19-20 lesion), 2 nodule (LIDC, >= 2 readers), 3 pe (FUMPE), 4 ignore (LIDC
single-reader nodules and small-nodule marks). Each source annotates only its own class; dataset.json carries
"partial_annotation" for nnUNetTrainerPartialLabels.

Images are NOT copied or modified: dataset.json references the original int16 HU files (dataset key). Only the
relabelled segmentations are written (labelsTr / labelsTs).

Split (seed 12345):
- test: COVID = the 40 validation cases of the existing COVID 2D baseline (fold 0 of Dataset501), so both models can
  be compared on cases neither trained on; LIDC = 20% random; FUMPE = 20% random (of the cases with a mask).
- the rest: 5 folds stratified by source -> nnUNet_preprocessed/Dataset510_ChestCombined/splits_final.json.
FUMPE cases with an empty mask (all FUMPE scans are PE positive) are excluded.
"""
import json
import os

import numpy as np
import SimpleITK as sitk
from batchgenerators.utilities.file_and_folder_operations import load_json, save_json, maybe_mkdir_p, join

from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed

NAME = 'Dataset510_ChestCombined'
OUT = join(nnUNet_raw, NAME)
SEED = 12345
TEST_FRACTION = 0.2
SOURCES = {
    # prefix: (raw dataset, {source label: combined label})
    'covid_': ('Dataset501_COVID1920', {0: 0, 1: 1}),
    'lidc_': ('Dataset502_LIDCNodule', {0: 0, 1: 2, 2: 4}),
    'fumpe_': ('Dataset503_FUMPE', {0: 0, 1: 3}),
}


def relabel(src_file, dst_file, mapping):
    img = sitk.ReadImage(src_file)
    arr = sitk.GetArrayFromImage(img)
    present = set(np.unique(arr).tolist())
    assert present <= set(mapping), f'{src_file}: unexpected labels {present - set(mapping)}'
    lut = np.zeros(max(mapping) + 1, np.uint8)
    for k, v in mapping.items():
        lut[k] = v
    out = sitk.GetImageFromArray(lut[arr])
    out.CopyInformation(img)
    sitk.WriteImage(out, dst_file, True)
    return int((arr > 0).sum())


def main():
    rng = np.random.RandomState(SEED)
    for d in ('labelsTr', 'labelsTs'):
        maybe_mkdir_p(join(OUT, d))
    covid_baseline_val = set(load_json(join(nnUNet_preprocessed, 'Dataset501_COVID1920', 'splits_final.json'))[0]['val'])

    train, test, excluded = {}, {}, {}
    for prefix, (ds, mapping) in SOURCES.items():
        cases = sorted(f[:-len('_0000.nii.gz')] for f in os.listdir(join(nnUNet_raw, ds, 'imagesTr'))
                       if f.endswith('_0000.nii.gz'))
        if prefix == 'fumpe_':
            log = load_json(join(nnUNet_raw, ds, 'conversion_log.json'))
            for c in cases:
                if log[c]['pe_voxels'] == 0:
                    excluded[c] = 'empty PE mask (FUMPE scans are all PE positive)'
            cases = [c for c in cases if c not in excluded]
        if prefix == 'covid_':
            test_cases = sorted(c for c in cases if c in covid_baseline_val)
            assert len(test_cases) == len(covid_baseline_val)
        else:
            test_cases = sorted(rng.choice(cases, int(round(len(cases) * TEST_FRACTION)), replace=False).tolist())
        for c in cases:
            image = join('..', ds, 'imagesTr', c + '_0000.nii.gz')
            is_test = c in test_cases
            label = join('labelsTs' if is_test else 'labelsTr', c + '.nii.gz')
            relabel(join(nnUNet_raw, ds, 'labelsTr', c + '.nii.gz'), join(OUT, label), mapping)
            (test if is_test else train)[c] = {'images': [image], 'label': label}
        print(f'{prefix}: {len(cases) - len(test_cases)} train/val, {len(test_cases)} test', flush=True)

    dataset_json = {
        'channel_names': {'0': 'CT'},
        'labels': {'background': 0, 'ggo': 1, 'nodule': 2, 'pe': 3, 'ignore': 4},
        'numTraining': len(train),
        'file_ending': '.nii.gz',
        'dataset': train,
        'partial_annotation': {
            'prefix_to_labels': {'covid_': [1], 'lidc_': [2], 'fumpe_': [3]},
            'source_sampling_weights': {'covid_': 1, 'lidc_': 1, 'fumpe_': 1},
        },
        'description': 'GGO (COVID-19-20) + lung nodules (LIDC-IDRI) + pulmonary embolism (FUMPE). Images are the '
                       'unmodified int16 HU files of Dataset501/502/503. Built by multi_pathology/build_combined.py.',
    }
    save_json(dataset_json, join(OUT, 'dataset.json'), sort_keys=False)
    save_json({'test': test, 'excluded': excluded}, join(OUT, 'test_set.json'), sort_keys=False)

    # 5 folds stratified by source
    folds = [{'train': [], 'val': []} for _ in range(5)]
    for prefix in SOURCES:
        cases = sorted(c for c in train if c.startswith(prefix))
        perm = rng.permutation(len(cases))
        for f in range(5):
            val = sorted(cases[i] for i in perm[f::5])
            folds[f]['val'] += val
            folds[f]['train'] += sorted(set(cases) - set(val))
    pre = join(nnUNet_preprocessed, NAME)
    maybe_mkdir_p(pre)
    save_json(folds, join(pre, 'splits_final.json'))
    save_json(folds, join(OUT, 'splits_final.json'))
    print('fold 0:', len(folds[0]['train']), 'train', len(folds[0]['val']), 'val; test', len(test),
          '; excluded', excluded)


if __name__ == '__main__':
    main()
