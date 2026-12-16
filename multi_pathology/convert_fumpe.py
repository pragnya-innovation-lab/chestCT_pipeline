"""
FUMPE (Masoudi et al., Sci Data 2018, figshare collection 4107803) -> nnU-Net raw dataset Dataset503_FUMPE.

35 CT pulmonary angiograms, one DICOM series per patient (PATxxx/D*.dcm), masks in label-edited/PATxxx.mat
(variable 'Mask', shape rows x cols x slices, slice k = k-th DICOM file in name order).

Images: int16 HU (pixel * slope + intercept) at original spacing and matrix, slices sorted by z. No resampling,
cropping or windowing. Mask orientation (rows = image y, slices = file order) was checked: masked voxels have clot
attenuation (median ~55-70 HU) next to contrast-filled vessel; the transposed or z-flipped mask lands in lung air.
Labels: 0 background, 1 pulmonary embolism.
"""
import glob
import json
import os

import numpy as np
import pydicom
import scipy.io as sio
import SimpleITK as sitk

from nnunetv2.paths import nnUNet_raw

SRC = r'E:\PE_data\FUMPE\extracted'
OUT = os.path.join(nnUNet_raw, 'Dataset503_FUMPE')


def convert(patient):
    files = sorted(glob.glob(os.path.join(SRC, patient, '*.dcm')))
    ds = [pydicom.dcmread(f) for f in files]
    mask = sio.loadmat(os.path.join(SRC, 'label-edited', patient + '.mat'))['Mask'].astype(np.uint8)
    assert mask.shape == (ds[0].Rows, ds[0].Columns, len(ds)), (patient, mask.shape)
    assert set(np.unique(mask)) <= {0, 1}
    iop = np.array(ds[0].ImageOrientationPatient, float)
    assert all(np.allclose(np.array(d.ImageOrientationPatient, float), iop) for d in ds)
    assert np.allclose(iop, [1, 0, 0, 0, 1, 0], atol=1e-4), (patient, iop)
    z = np.array([float(d.ImagePositionPatient[2]) for d in ds])
    order = np.argsort(z)
    dz = np.diff(z[order])
    assert np.allclose(dz, dz[0], atol=0.01) and dz[0] > 0, (patient, np.unique(dz))
    hu = np.stack([np.round(ds[i].pixel_array * float(ds[i].RescaleSlope) + float(ds[i].RescaleIntercept))
                   for i in order])
    assert hu.min() >= -32768 and hu.max() <= 32767
    seg = mask.transpose(2, 0, 1)[order]
    ps = [float(v) for v in ds[0].PixelSpacing]
    case = 'fumpe_' + patient[3:]
    for arr, f in ((hu.astype(np.int16), f'imagesTr/{case}_0000.nii.gz'), (seg, f'labelsTr/{case}.nii.gz')):
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing((ps[1], ps[0], float(dz[0])))
        img.SetOrigin(tuple(float(v) for v in ds[order[0]].ImagePositionPatient))
        sitk.WriteImage(img, os.path.join(OUT, f), True)
    return case, {'slices': len(ds), 'spacing_xyz': [ps[1], ps[0], float(dz[0])], 'pe_voxels': int(seg.sum()),
                  'hu_range': [int(hu.min()), int(hu.max())]}


if __name__ == '__main__':
    for d in ('imagesTr', 'labelsTr'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    log = {}
    for p in sorted(os.path.basename(p) for p in glob.glob(os.path.join(SRC, 'PAT*'))):
        case, info = convert(p)
        log[case] = info
        print(case, info, flush=True)
    json.dump(log, open(os.path.join(OUT, 'conversion_log.json'), 'w'), indent=1)
    json.dump({'channel_names': {'0': 'CT'}, 'labels': {'background': 0, 'pe': 1}, 'numTraining': len(log),
               'file_ending': '.nii.gz',
               'description': 'FUMPE CTPA pulmonary embolism; int16 HU at original spacing, converted by '
                              'multi_pathology/convert_fumpe.py'},
              open(os.path.join(OUT, 'dataset.json'), 'w'), indent=4)
