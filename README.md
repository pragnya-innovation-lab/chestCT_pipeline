# nnU-Net Segmentation — Ground-Glass Opacity (GGO)

Lung-lesion segmentation in chest CT with [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet). This branch covers two things:

1. **COVID-19 GGO segmentation.** A 2D nnU-Net is trained on the COVID-19-20 challenge data. The 2D branch of the
   post-processing from Nguyen et al. (2025) is then applied on top of its predictions.
2. **Multi-pathology extension.** One network segments GGO, lung nodules and pulmonary embolism. It is trained on
   the union of three datasets, and each of them annotates only one of the classes. A marginal-loss trainer
   handles the missing labels.

## Repository structure

```text
.
├── covid_ggo/
│   ├── inspect_covid_dataset.py     # audit of the COVID-19-20 data (pairs, shapes, label values)
│   ├── prepare_nnunet_dataset.py    # COVID-19-20 -> nnU-Net raw Dataset501_COVID1920
│   └── paper2d_inference.py         # lung mask + Algorithm 6 post-processing of 2D predictions
├── multi_pathology/
│   ├── check_lidc_completeness.py   # compares local LIDC download against the public IDC bucket
│   ├── download_missing_lidc.py     # fetches missing LIDC series from IDC
│   ├── convert_lidc.py              # LIDC-IDRI DICOM + reader XML -> Dataset502_LIDCNodule
│   ├── convert_fumpe.py             # FUMPE CTPA + .mat masks -> Dataset503_FUMPE
│   ├── build_combined.py            # 501 + 502 + 503 -> Dataset510_ChestCombined, test set, 5-fold split
│   ├── qa_preprocessing.py          # checks that preprocessing did not lose lesions
│   └── evaluate.py                  # per-source evaluation (Dice, HD95, surface Dice, lesion detection, ...)
├── nnunetv2/training/nnUNetTrainer/variants/partial_labels/
│   └── nnUNetTrainerPartialLabels.py  # marginal CE + Dice loss for partially annotated data
└── requirements.txt
```

The `nnunetv2/...` folder mirrors where the trainer has to sit inside an nnU-Net checkout (see setup).

## Setup

Python 3.11 and an NVIDIA GPU are recommended.

```bash
# 1. nnU-Net from source (convert_lidc.py needs nnunetv2/dataset_conversion/Dataset237_LIDC.py from current master)
git clone https://github.com/MIC-DKFZ/nnUNet.git
cd nnUNet
pip install -e .

# 2. this branch's code
git clone -b nnunet-segmentation-ggo https://github.com/pragnya-innovation-lab/chestCT_pipeline.git
# copy the trainer into nnU-Net so that nnUNetv2_train can find it by name
cp -r chestCT_pipeline/nnunetv2/training/nnUNetTrainer/variants/partial_labels \
      nnunetv2/training/nnUNetTrainer/variants/

# 3. extra dependencies
pip install -r chestCT_pipeline/requirements.txt
```

To install PyTorch, follow the [official guide](https://pytorch.org/get-started/locally/) for your CUDA version.

nnU-Net needs three environment variables: `nnUNet_raw`, `nnUNet_preprocessed` and `nnUNet_results`. See
[setting environment variables](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/set_environment_variables.md).

**Paths:** the source-data locations are constants at the top of each script (`SOURCE_DIR`, `DICOM_ROOT`, `SRC`,
`META`, ...). They currently point to the drive the project was developed on. Change them before running.

## Datasets

| ID | Source | Class | Notes |
|---|---|---|---|
| 501 | [COVID-19-20 challenge](https://covid-segmentation.grand-challenge.org/) | GGO / COVID lesion | `*_ct.nii.gz` + `*_seg.nii.gz` pairs |
| 502 | [LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) | lung nodule | label = nodule marked by ≥ 2 of 4 readers; single-reader nodules become *ignore* |
| 503 | [FUMPE](https://doi.org/10.1038/sdata.2018.180) | pulmonary embolism | 35 CTPA scans; cases with an empty mask are excluded |
| 510 | 501 + 502 + 503 | 1 ggo, 2 nodule, 3 pe, 4 ignore | images are referenced, not copied |

All conversions write images as lossless int16 Hounsfield units at their original spacing. They do not resample,
crop or window the images.

## Part 1 — COVID-19 GGO (2D nnU-Net)

```bash
python covid_ggo/inspect_covid_dataset.py          # optional sanity check of the source data
python covid_ggo/prepare_nnunet_dataset.py         # writes Dataset501_COVID1920

nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
nnUNetv2_train 501 2d 0
nnUNetv2_predict -i <imagesTs> -o <pred_dir> -d 501 -c 2d -f 0
```

### Post-processing after Nguyen et al. (2D branch only)

`paper2d_inference.py` follows *"Combination of 2D and 3D nnU-Net for ground glass opacity segmentation in CT
images of Post-COVID-19 patients"* (Comput. Biol. Med. 195, 2025, 110376). It uses only the 2D branch:

- **Lung mask.** A classical mask (HU < −320, border-cleared, the 2 largest components, ~10 mm closing) replaces
  the paper's stage-1 U-Net.
- **Algorithm 6.** A predicted component is kept only if it overlaps the lung by more than 20 voxels and its mean
  intensity (window −1000..100 HU) is above *mean − std* of the remaining lung.

```bash
python covid_ggo/paper2d_inference.py --ct-dir <images> --ct-suffix _0000.nii.gz \
       --pred-dir <pred_dir> --out-dir <out_dir> [--label-dir <labels>]
```

The script writes the filtered masks, the lung masks and `metrics.csv`. That file holds the volumes and, when
labels are given, the Dice score before and after post-processing.

## Part 2 — Multi-pathology (GGO + nodule + PE)

```bash
python multi_pathology/check_lidc_completeness.py
python multi_pathology/download_missing_lidc.py     # only if series are missing
python multi_pathology/convert_lidc.py -np 8        # Dataset502_LIDCNodule
python multi_pathology/convert_fumpe.py             # Dataset503_FUMPE
python multi_pathology/build_combined.py            # Dataset510_ChestCombined + test_set.json + splits

nnUNetv2_plan_and_preprocess -d 510 --verify_dataset_integrity
python multi_pathology/qa_preprocessing.py -d Dataset510_ChestCombined -c 2d
nnUNetv2_train 510 2d 0 -tr nnUNetTrainerPartialLabels
```

**Split** (seed 12345):
- COVID test set: the 40 fold-0 validation cases of the Dataset501 baseline. Neither model trained on them, so
  the two models can be compared directly.
- LIDC and FUMPE test sets: 20 % of the cases, drawn at random.
- The remaining cases are split into 5 folds, stratified by source.

### Partial-label training

Each source annotates only its own class. In a plain merge, a nodule inside a COVID scan would be taught as
background. `nnUNetTrainerPartialLabels` uses the **marginal loss** (Shi et al., MedIA 2021) to avoid this:

- For each sample, the softmax probabilities of the classes its source does not annotate are summed into
  background before cross entropy and Dice are computed.
- Dice for a class is computed only over samples whose source annotates that class.
- Batches are sampled so that every source gets its share (`source_sampling_weights`). Otherwise the largest
  dataset would dominate.

The trainer reads its configuration from `dataset.json`. `build_combined.py` writes this block:

```json
"partial_annotation": {
    "prefix_to_labels": {"covid_": [1], "lidc_": [2], "fumpe_": [3]},
    "source_sampling_weights": {"covid_": 1, "lidc_": 1, "fumpe_": 1}
}
```

### Evaluation

nnU-Net's own `summary.json` scores every class on every case, which is meaningless here. Use the per-source
evaluation instead:

```bash
python multi_pathology/evaluate.py --pred <pred_dir> --test-json <Dataset510>/test_set.json \
       --raw-dir <nnUNet_raw>/Dataset510_ChestCombined --out metrics.json
# single-pathology baseline (predicts label 1 for its class):
python multi_pathology/evaluate.py ... --only-prefix covid_ --label-map covid_:1
```

For each case, only the class its source annotates is scored. LIDC *ignore* voxels are excluded. The metrics are:
Dice, IoU, precision, recall, specificity, HD95, ASSD, surface Dice at 2 mm, volumes, and lesion-level detection
(sensitivity and false positives per scan). They are reported per case, as mean ± std, and pooled.

## References

- Isensee et al., *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation*,
  Nature Methods 2021.
- Nguyen et al., *Combination of 2D and 3D nnU-Net for ground glass opacity segmentation in CT images of
  Post-COVID-19 patients*, Comput. Biol. Med. 195, 2025, 110376.
- Shi et al., *Marginal loss and exclusion loss for partially supervised multi-organ segmentation*, MedIA 2021.
- Masoudi et al., *A new dataset of computed-tomography angiography images for computer-aided detection of
  pulmonary embolism*, Sci. Data 2018.
