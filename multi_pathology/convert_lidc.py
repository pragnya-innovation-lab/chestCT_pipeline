"""
LIDC-IDRI -> nnU-Net raw dataset (Dataset502_LIDCNodule), built directly from the local DICOM download.

Images: one CT per patient (the annotated series; if a patient has several, the one with the most reading sessions),
written losslessly as int16 Hounsfield units at the original voxel spacing and matrix. No resampling, no cropping, no
windowing. Slices are ordered by z. Repeated z positions keep the first acquisition (by InstanceNumber), and at most
MAX_FILLED_SLICES isolated missing slices are filled with the mean of their two neighbours. Anything else is skipped
and the reason recorded.

Labels: produced by nnunetv2/dataset_conversion/Dataset237_LIDC.convert_case (reader XML, unchanged): 1 = nodule
(>= 2 of 4 readers), 2 = ignore (single-reader nodules, small-nodule marks), 0 = background. convert_case verifies
the image against the DICOM pixel data.

Run:  python convert_lidc.py -np 8
"""
import argparse
import csv
import glob
import json
import os
import traceback
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
import pydicom
import SimpleITK as sitk

from nnunetv2.dataset_conversion import Dataset237_LIDC as D237
from nnunetv2.paths import nnUNet_raw

DICOM_ROOT = r'E:\LIRDC\lidc_idri'
XML_ROOT = r'E:\LIRDC\LIDC-XML-only'
META = r'E:\LIRDC\metadata'
OUT = os.path.join(nnUNet_raw, 'Dataset502_LIDCNodule')
MAX_FILLED_SLICES = 3


def complete_series():
    """{series uid: number of DICOM objects in the IDC bucket} (from check_lidc_completeness.py). The local count is
    compared at conversion time, so series completed by a later download are picked up."""
    return {r['series_uid']: int(r['expected'])
            for r in csv.DictReader(open(os.path.join(META, 'series_completeness.csv'))) if int(r['expected']) > 0}


def build_image(headers, out_file):
    """Writes the series as int16 HU on its own z grid. Returns notes; raises ValueError if the series is unusable."""
    iop = np.array(headers[0].ImageOrientationPatient, float)
    ps = [float(v) for v in headers[0].PixelSpacing]
    if any(not np.allclose(np.array(h.ImageOrientationPatient, float), iop, atol=1e-4) for h in headers):
        raise ValueError('mixed orientations')
    if not np.allclose(np.abs(iop), [1, 0, 0, 0, 1, 0], atol=1e-4):
        raise ValueError(f'not axial: {iop}')
    notes = []
    by_z = {}
    for h in sorted(headers, key=lambda h: int(getattr(h, 'InstanceNumber', 0) or 0)):
        z = round(float(h.ImagePositionPatient[2]), 2)
        if z in by_z:
            notes.append(f'repeated z {z}: kept first acquisition')
            continue
        by_z[z] = h
    zs = np.array(sorted(by_z))
    dz = float(np.median(np.diff(zs)))
    k = (zs - zs[0]) / dz
    if np.any(np.abs(k - np.round(k)) > 0.05):
        raise ValueError('slices not on a uniform z grid')
    k = np.round(k).astype(int)
    n = k[-1] + 1
    missing = sorted(set(range(n)) - set(k))
    if len(missing) > MAX_FILLED_SLICES or any(m - 1 in missing or m + 1 in missing for m in missing):
        raise ValueError(f'{len(missing)} missing slices (incomplete series?)')
    first = by_z[zs[0]]
    arr = np.zeros((n, first.Rows, first.Columns), np.int16)
    for z, kk in zip(zs, k):
        hu = D237._hounsfield(by_z[z])
        if hu.min() < -32768 or hu.max() > 32767:
            raise ValueError('HU outside int16')
        arr[kk] = hu
    for m in missing:
        arr[m] = np.round((arr[m - 1].astype(np.int32) + arr[m + 1]) / 2).astype(np.int16)
        notes.append(f'slice {m} missing, filled with neighbour mean')
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((ps[1], ps[0], dz))
    img.SetOrigin(tuple(float(v) for v in first.ImagePositionPatient))
    img.SetDirection((iop[0], iop[3], 0., iop[1], iop[4], 0., iop[2], iop[5], 1.))
    sitk.WriteImage(img, out_file, True)
    return sorted(set(notes)) if len(notes) < 20 else [f'{len(notes)} notes, e.g. {notes[0]}']


_READS, _COMPLETE = None, None


def _init(reads, complete):
    global _READS, _COMPLETE
    _READS, _COMPLETE = reads, complete
    D237._set_reads(reads)


def convert_patient(patient_folder):
    pid = os.path.basename(patient_folder)
    case = 'lidc_' + pid.split('-')[-1]
    try:
        series = D237.read_ct_series(patient_folder)
        annotated = [uid for uid in series if uid in _READS]
        if not annotated:
            return case, 'skipped', 'no annotated CT series'
        uid = max(annotated, key=lambda u: (len(_READS[u][1]), len(series[u])))
        if len(series[uid]) < _COMPLETE.get(uid, 10 ** 9):
            return case, 'skipped', (f'annotated series incompletely downloaded '
                                     f'({len(series[uid])}/{_COMPLETE.get(uid, "?")} slices)')
        image_file = os.path.join(OUT, 'imagesTr', case + '_0000.nii.gz')
        notes = build_image(series[uid], image_file)
        _, info = D237.convert_case(case, image_file, patient_folder, OUT, _READS)
        info['image_notes'] = notes
        return case, 'ok', info
    except ValueError as e:
        return case, 'skipped', str(e)
    except Exception:
        return case, 'error', traceback.format_exc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-np', type=int, default=8)
    ap.add_argument('--limit', type=int, default=None, help='only the first N patients (testing)')
    args = ap.parse_args()
    for d in ('imagesTr', 'labelsTr', 'readersTr', 'readersTr_single'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    reads = D237.load_ct_reads(XML_ROOT)
    complete = complete_series()
    patients = sorted(glob.glob(os.path.join(DICOM_ROOT, 'LIDC-IDRI-*')))[:args.limit]
    print(f'{len(patients)} patients, {len(reads)} annotated CT series, {len(complete)} complete series', flush=True)
    results = {}
    with Pool(args.np, initializer=_init, initargs=(reads, complete)) as pool:
        for i, (case, status, info) in enumerate(pool.imap_unordered(convert_patient, patients), 1):
            results[case] = {'status': status, 'info': info}
            if status != 'ok':
                print(case, status, info if status == 'skipped' else info.splitlines()[-1], flush=True)
            if i % 50 == 0:
                print(f'{i}/{len(patients)}', flush=True)
    ok = sorted(c for c, r in results.items() if r['status'] == 'ok')
    # remove images of cases that failed after the image was written
    for c, r in results.items():
        if r['status'] != 'ok':
            for f in glob.glob(os.path.join(OUT, '*', c + '*')):
                os.remove(f)
    with open(os.path.join(OUT, 'conversion_log.json'), 'w') as f:
        json.dump(dict(sorted(results.items())), f, indent=1)
    json.dump({'channel_names': {'0': 'CT'}, 'labels': {'background': 0, 'nodule': 1, 'ignore': 2},
               'numTraining': len(ok), 'file_ending': '.nii.gz',
               'description': 'LIDC-IDRI nodules, labels from reader XML via Dataset237_LIDC.convert_case; images '
                              'int16 HU at original spacing, converted from DICOM by multi_pathology/convert_lidc.py'},
              open(os.path.join(OUT, 'dataset.json'), 'w'), indent=4)
    counts = defaultdict(int)
    for r in results.values():
        counts[r['status']] += 1
    print(dict(counts), flush=True)


if __name__ == '__main__':
    main()
