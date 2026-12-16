
from pathlib import Path
import json
import shutil

# Original dataset: keep this untouched
SOURCE_DIR = Path(r"E:\COVID-19-20-001\COVID-19-20_v2\Train")

# nnU-Net raw data directory
OUTPUT_DIR = Path(r"E:\nnUNetData\nnUNet_raw\Dataset501_COVID1920")

IMAGES_DIR = OUTPUT_DIR / "imagesTr"
LABELS_DIR = OUTPUT_DIR / "labelsTr"

# Find all CT volumes
ct_files = sorted(SOURCE_DIR.glob("*_ct.nii.gz"))

if not ct_files:
    raise RuntimeError(f"No CT volumes found in {SOURCE_DIR}")

# Create output folders
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

# Validate all pairs before copying anything
pairs = []

for ct_path in ct_files:
    mask_name = ct_path.name.replace("_ct.nii.gz", "_seg.nii.gz")
    mask_path = SOURCE_DIR / mask_name

    if not mask_path.exists():
        raise FileNotFoundError(f"Missing mask for {ct_path.name}")

    case_id = ct_path.name.replace("_ct.nii.gz", "")

    pairs.append((case_id, ct_path, mask_path))

print(f"Found {len(pairs)} CT-mask pairs.")

# Copy and rename files to nnU-Net naming convention
for index, (case_id, ct_path, mask_path) in enumerate(pairs, start=1):
    nnunet_id = f"covid_{index:04d}"

    image_out = IMAGES_DIR / f"{nnunet_id}_0000.nii.gz"
    label_out = LABELS_DIR / f"{nnunet_id}.nii.gz"

    if not image_out.exists():
        shutil.copy2(ct_path, image_out)

    if not label_out.exists():
        shutil.copy2(mask_path, label_out)

    if index % 20 == 0 or index == len(pairs):
        print(f"Processed {index}/{len(pairs)} cases")

# Dataset metadata
dataset_json = {
    "channel_names": {
        "0": "CT"
    },
    "labels": {
        "background": 0,
        "lesion": 1
    },
    "numTraining": len(pairs),
    "file_ending": ".nii.gz"
}

json_path = OUTPUT_DIR / "dataset.json"

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(dataset_json, f, indent=4)

print("\nDataset conversion completed.")
print("Output:", OUTPUT_DIR)
print("Images:", len(list(IMAGES_DIR.glob("*.nii.gz"))))
print("Labels:", len(list(LABELS_DIR.glob("*.nii.gz"))))
print("Metadata:", json_path)
