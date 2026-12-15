# MLHealth360 — Chest CT Nodule Analysis

A research pipeline for pulmonary nodule preprocessing, segmentation and malignancy-score classification using thoracic CT scans from the [LIDC-IDRI dataset](https://www.cancerimagingarchive.net/collection/lidc-idri/).

## Overview

The workflow combines radiologist annotations with deep learning to prepare CT images, segment pulmonary nodules and classify nodule patches.

| Stage | Method | Output |
| --- | --- | --- |
| Preprocessing | DICOM processing, lung segmentation and 50% annotation consensus | CT slices, masks and metadata |
| Segmentation | Residual 2D U-Net with weighted Dice and binary cross-entropy loss | Predicted nodule masks |
| Patch extraction | 64 × 64 crops around annotated nodules | Labelled nodule patches |
| Classification | Pretrained ResNet-18 fine-tuning | Binary malignancy-score predictions |
| Evaluation | Interactive Jupyter notebook | Visual comparison of annotations and predictions |

## Repository structure

```text
.
├── LIDC-IDRI-Preprocessing-master/
│   ├── prepare_dataset.py
│   ├── config_file_create.py
│   ├── utils.py
│   ├── lung.conf
│   └── data/
├── lung-nodule-segmentation-classification/
│   ├── train_segmentation.py
│   ├── extract_patches.py
│   ├── train_classifier.py
│   ├── lung-nodule-segmentation-classification.ipynb
│   └── patches/
├── requirements.txt
└── README.md
```

## Getting started

### 1. Set up the environment

Python 3.10 or 3.11 is recommended. An NVIDIA GPU with CUDA support is recommended for training.

```bash
git clone https://github.com/Jatin-Khiyani/Chest-CT-Scan-ML-Health-360.git
cd Chest-CT-Scan-ML-Health-360
python -m venv .venv
```

Activate the virtual environment:

```bash
# Linux/macOS
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

Install PyTorch using the [official installation guide](https://pytorch.org/get-started/locally/). For the CUDA 12.8 environment described in this project:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 2. Download and configure the dataset

Download the CT scans from [The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/). Create a `.pylidcrc` file in your home directory with the absolute path to the downloaded DICOM data:

```ini
[dicom]
path = /absolute/path/to/raw/lidc_idri
warn = False
```

Review the paths in `LIDC-IDRI-Preprocessing-master/lung.conf` before running preprocessing. See the [pylidc documentation](https://pylidc.github.io/) for additional configuration details.

## Running the pipeline

Run the following stages in order from the repository root.

### 1. Preprocess CT scans

```bash
cd LIDC-IDRI-Preprocessing-master
python prepare_dataset.py --resume
cd ..
```

Preprocessing applies lung segmentation, validates slice alignment, constructs masks using 50% radiologist consensus and generates non-nodule slices for negative-sample balancing. The resume option skips previously processed patients.

### 2. Train the segmentation model

```bash
cd lung-nodule-segmentation-classification
python train_segmentation.py --epochs 30 --batch-size 16 --device cuda
```

The residual U-Net uses foreground weighting and early stopping. The checkpoint with the highest validation Dice score is saved as `best_model.pth`.

### 3. Extract nodule patches

```bash
python extract_patches.py
```

Patches are extracted using radiologist consensus annotations and grouped by malignancy score:

- Scores 1–2: `patches/benign/`
- Scores 4–5: `patches/malignant/`
- Score 3: excluded because of ambiguity.

These labels represent radiologist-assigned malignancy ratings, not necessarily pathology-confirmed diagnoses.

### 4. Train the classifier

```bash
python train_classifier.py --epochs 25 --batch-size 32 --device cuda
```

The ResNet-18 classifier is evaluated using validation accuracy and cross-entropy loss. The best classifier checkpoint is saved as `best_classifier.pth`.

### 5. Inspect predictions

```bash
jupyter notebook lung-nodule-segmentation-classification.ipynb
```

The notebook displays CT slices, reference masks, predicted segmentations and malignancy-score predictions side by side.

## Results

The 2D residual U-Net was trained for 30 epochs using a combined Dice and weighted binary cross-entropy loss.

| Metric | Result |
| --- | ---: |
| Best validation Dice coefficient | **0.7366 (73.66%)** |
| Best epoch | 30 |
| Final training loss | 0.1527 |
| Initial training loss | Approximately 1.05 |

![Training loss and validation Dice over 30 epochs](figure/segmentation-training.png)

Training loss decreased throughout the run, while the validation Dice generally improved despite fluctuations. The best validation Dice was achieved at epoch 30. These results describe segmentation performance on the validation set; independent test-set and classification results are not reported here.

## Data management

Raw DICOM files, generated NumPy arrays and model checkpoints are excluded from version control. Preprocessing generates the following structure:

```text
LIDC-IDRI-Preprocessing-master/data/
├── Image/
├── Mask/
├── Clean/
│   ├── Image/
│   └── Mask/
└── Meta/
    └── meta_info.csv
```

## Contributors

Developed as part of the MLHealth360 research project by Jatin, Prarambh, Archit and Kashika. Development takes place on individual member branches.

## Acknowledgements and references

- **Original preprocessing repository:** [jaeho3690/LIDC-IDRI-Preprocessing](https://github.com/jaeho3690/LIDC-IDRI-Preprocessing). The preprocessing module is based on this upstream project. Credit for the original implementation belongs to its author and contributors.
- **Original segmentation and classification repository:** [Fazil-kagdi/lung-nodule-segmentation-classification](https://github.com/Fazil-kagdi/lung-nodule-segmentation-classification). The model workflow draws on this upstream implementation of U-Net segmentation, ResNet-based malignancy classification, and training and visualization workflows. Credit belongs to the original author and contributors.
- **Dataset:** [LIDC-IDRI, The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/lidc-idri/). Dataset DOI: `10.7937/K9/TCIA.2015.LO9QL9SX`.
- **Annotation processing:** [pylidc](https://pylidc.github.io/).

The MLHealth360 project integrates and adapts these upstream workflows for its research pipeline. Retain applicable upstream copyright notices and comply with dataset and software usage terms. The segmentation and classification repository does not list a license in its GitHub metadata; obtain permission for reuse or redistribution where required.

## Research use

This project is intended for research and educational purposes. It has not been established as a clinically validated diagnostic system.
