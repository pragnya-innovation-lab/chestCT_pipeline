
from pathlib import Path
from collections import Counter

import nibabel as nib
import numpy as np

DATASET = Path(r"E:\COVID-19-20-001\COVID-19-20_v2")
TRAIN = DATASET / "Train"

ct_files = sorted(TRAIN.glob("*_ct.nii.gz"))

label_counts = Counter()
missing_masks = []
shape_mismatches = []
total_voxels = 0

print(f"Dataset: {DATASET}")
print(f"CT volumes found: {len(ct_files)}")
print("\nInspecting CT volumes and segmentation masks...")

for i, ct_path in enumerate(ct_files, start=1):
    mask_path = ct_path.with_name(
        ct_path.name.replace("_ct.nii.gz", "_seg.nii.gz")
    )

    if not mask_path.exists():
        missing_masks.append(ct_path.name)
        continue

    ct_img = nib.load(str(ct_path))
    mask_img = nib.load(str(mask_path))

    if ct_img.shape != mask_img.shape:
        shape_mismatches.append(
            (ct_path.name, ct_img.shape, mask_img.shape)
        )
        continue

    mask = np.asarray(mask_img.dataobj)
    labels, counts = np.unique(mask, return_counts=True)

    for label, count in zip(labels, counts):
        label_counts[int(label)] += int(count)

    total_voxels += mask.size

    if i == 1:
        print("\nExample CT:", ct_path.name)
        print("Shape:", ct_img.shape)
        print("Voxel spacing:", ct_img.header.get_zooms()[:3])
        print("CT intensity range:",
              float(np.min(ct_img.dataobj)),
              float(np.max(ct_img.dataobj)))

    if i % 20 == 0:
        print(f"Checked {i}/{len(ct_files)} CT volumes")

print("\n--- AUDIT RESULTS ---")
print("Total CT volumes:", len(ct_files))
print("Paired masks:", len(ct_files) - len(missing_masks))
print("Missing masks:", len(missing_masks))
print("Shape mismatches:", len(shape_mismatches))
print("Segmentation label values:", sorted(label_counts.keys()))

print("\nVoxel counts by label:")
for label, count in sorted(label_counts.items()):
    print(f"Label {label}: {count:,} voxels")

if missing_masks:
    print("\nExamples of missing masks:", missing_masks[:10])

if shape_mismatches:
    print("\nExamples of shape mismatches:")
    for item in shape_mismatches[:10]:
        print(item)

print("\nAudit complete. Original files were not modified.")
