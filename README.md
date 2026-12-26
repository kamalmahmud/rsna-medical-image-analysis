# RSNA Breast Cancer Detection — Age-Group Fairness

This project investigates false-negative rate disparities between patients under 60 and patients aged 60 or older, and whether age-group reweighting reduces those disparities.

Dataset: [RSNA Screening Mammography Breast Cancer Detection (Kaggle)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/data)

**Report:** [RSNA Age-Group Fairness Report](RSNA_Age_Group_Fairness_Report.pdf)

## Table of contents

1. [Repository structure](#1-repository-structure)
2. [Hardware and environment](#2-hardware-and-environment)
3. [Data setup](#3-data-setup)
4. [Experiment pipeline](#4-experiment-pipeline)
5. [Reproducing the experiment](#5-reproducing-the-experiment)
6. [Results](#6-results)
7. [Generated outputs](#7-generated-outputs)

## 1. Repository structure

```text
rsna-medical-image-analysis/
├── artifacts/
│   ├── breast_predictions.csv          # Combined validation/test breast-level predictions
│   └── patient_splits.csv              # Fixed patient-level split assignments
├── src/
│   ├── data.py                         # CC cohort preparation and patient split
│   ├── preprocessing.py                # DICOM preprocessing
│   ├── features.py                     # Frozen ResNet-18 feature extraction
│   ├── baseline.py                     # Baseline classification head
│   ├── age_reweighted.py               # Age-reweighted classification head
│   ├── evaluation.py                   # Breast-level metrics and bootstrap
│   └── density_analysis.py             # Exploratory breast density analysis
├── notebooks/
│   └── run.ipynb                       # Experiment entry point
├── tests/
│   └── test_data.py                    # Cohort and split validation
├── RSNA_Age_Group_Fairness_Report.pdf  # Research report
├── requirements.txt
└── README.md
```

## 2. Hardware and environment

- The experiments were conducted using Kaggle Notebooks.
- One NVIDIA CUDA-compatible GPU is required for extracting features from DICOM images.
- The classification heads can also be trained on CPU when using an existing feature cache.
- Python dependencies are listed in `requirements.txt`.

### 2.1. Local installation (Linux/WSL2)

```bash
git clone https://github.com/kamalmahmud/rsna-medical-image-analysis.git
cd rsna-medical-image-analysis

python3 -m venv .venv
source .venv/bin/activate
```

Install CUDA-compatible PyTorch and torchvision following the [PyTorch installation guide](https://pytorch.org/get-started/locally/), matching the versions in `requirements.txt` where specified. Then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

### 2.2. Kaggle setup

1. Create a Kaggle notebook and upload `notebooks/run.ipynb`.
2. Enable a GPU accelerator.
3. Attach this repository and the RSNA competition dataset as notebook inputs.
4. Install any missing dependencies from `requirements.txt` using the actual mounted repository path, for example:

```python
%pip install -r /kaggle/input/datasets/kamalalqedra/rnsa-files/RNSA_task/requirements.txt
```

Internet access may be required for package installation and the initial download of the ImageNet weights. Use a compatible CUDA-enabled PyTorch installation.

## 3. Data setup

### 3.1. RSNA dataset

Obtain access to the [RSNA competition training data](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/data).

For local execution, arrange the files as follows:

```text
data/
└── rsna/
    ├── train.csv
    └── train_images/
        └── <patient_id>/
            └── <image_id>.dcm
```

Only `train.csv` is needed from the original dataset when using a compatible precomputed feature cache. The training mammograms are needed for fresh feature extraction.

### 3.2. Precomputed features (optional)

To skip feature extraction, use `cc_features.npz` from the [feature cache dataset](https://www.kaggle.com/datasets/kamalalqedra/features-2).

- **Kaggle:** attach the feature dataset as an input.
- **Local:** download the cache into `data/features/cc_features.npz`.

With the [authenticated Kaggle CLI](https://github.com/Kaggle/kaggle-cli), the cache can be downloaded using:

```bash
kaggle datasets download kamalalqedra/features-2 -p data/features --unzip
```
Do not use a cache from a different cohort, image order or preprocessing configuration.

### 3.3. Configure paths

Edit the configuration cell in `notebooks/run.ipynb`.

**Local:**

```python
REPO_ROOT = Path.cwd().parent  # the notebook runs from notebooks/
DATA_ROOT = REPO_ROOT / "data" / "rsna"
OUTPUT_DIR = REPO_ROOT / "artifacts"
CACHED_FEATURES_PATH = REPO_ROOT / "data" / "features" / "cc_features.npz"
```

**Kaggle:**

```python
DATA_ROOT = Path("/kaggle/input/competitions/rsna-breast-cancer-detection")
REPO_ROOT = Path("/kaggle/input/datasets/kamalalqedra/rnsa-files/RNSA_task")
OUTPUT_DIR = Path("/kaggle/working/artifacts")
CACHED_FEATURES_PATH = Path("/kaggle/input/datasets/kamalalqedra/features/cc_features.npz")
```

The Kaggle paths are examples, based on the supplied notebook. Update them to match the actual mounted notebook inputs, including the feature cache directory. `REPO_ROOT` must contain the `src/` and `tests/` directories.

## 4. Experiment pipeline

```mermaid
flowchart TD
    A["RSNA training data · CC-view cohort"] --> B["Fixed patient-level train / validation / test split"]
    B --> C["DICOM preprocessing + frozen ResNet-18"]
    C --> D["Shared image feature cache"]
    D -->|"Training features"| E["Baseline head"]
    D -->|"Training features"| F["Age-reweighted head"]
    E --> G["Breast-level scores and validation thresholds"]
    F --> G
    G --> H["Held-out test · age-group error rates"]
    H --> I["Patient bootstrap + exploratory density analysis"]
```

1. Select CC-view images, exclude patients with no recorded age, and construct a patient-level 70/15/15 training, validation and test split.
2. Preprocess the mammograms and extract 512-dimensional features using a frozen ImageNet-pretrained ResNet-18.
3. Train the baseline classification head and the age-reweighted classification head on the same features.
4. Select model-specific validation thresholds at a target sensitivity of 85% and evaluate the held-out test set by age group.
5. Estimate uncertainty using patient-level bootstrapping and perform the exploratory density analysis.

### 4.1. Experimental configuration

| Setting | Value |
| --- | --- |
| Mammogram view | CC |
| Patient-level split | 70% train / 15% validation / 15% test |
| Age groups | Under 60 / 60 or older |
| Split and training seeds | 42 |
| Backbone | Frozen ImageNet-pretrained ResNet-18 |
| Input image size | 512 × 512 |
| Feature dimension | 512 |
| Classification head | Linear layer |
| Loss | Binary cross-entropy with logits |
| Class imbalance | Training images weighted by class, both heads |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Classification batch size | 256 |
| Training epochs | 50 |
| Checkpoint selection | Lowest unweighted validation BCE |
| Threshold target | 85% pooled validation sensitivity per model |
| Bootstrap resamples | 2,000 patient-level resamples |
| Confidence level | 95% |

### 4.2. Methodological choices

- **Controlled comparison:** Both heads use identical image features, patient splits, architecture and training settings. Age-group reweighting is the only intentional training change. Age and density are not classifier inputs.
- **Class weighting and age reweighting:** With `N` training images, the baseline weights an image in cancer class `y` by `N / (2 × N_y)`. The reweighted head uses `N / (4 × N_y,a)` for class `y` and age group `a`. This gives both age groups the same total weight within each cancer class and keeps the class totals equal to the baseline. Validation and test data are not reweighted.
- **Class-imbalance comparison:** The notebook also compares unweighted and class-weighted training on the validation set. The main baseline and age-reweighted comparison retains class weighting in both models.
- **Fairness evaluation:** Multiple eligible CC image scores are averaged at breast level. Each model's threshold is chosen on pooled validation data and held fixed for both test age groups. Comparing at the same target validation sensitivity provides a consistent operating-point selection rule without tuning on test data.
- **Uncertainty and density:** Patient-level bootstrap confidence intervals account for correlation between breasts from the same patient. The density-stratified analysis reuses the fixed test predictions and is exploratory, especially where cancer-positive subgroup counts are small.

DICOM preprocessing reference: [RSNA competition winning solution](https://github.com/dangnh0611/kaggle_rsna_breast_cancer). Its released mammography model weights are not used in this experiment.

## 5. Reproducing the experiment

For local execution, launch JupyterLab from the repository root:

```bash
jupyter lab
```
Open `notebooks/run.ipynb`. On Kaggle, use the notebook prepared in Section 2.2.

### 5.1. Train both heads using precomputed features

Use this option to skip DICOM preprocessing and feature extraction. Make sure the cache and dataset paths are configured as described in Section 3.

Set:

```python
EXTRACT_FEATURES = False
```

Run all cells in order. This recreates the cohort and fixed patient split, loads the cached features, trains both classification heads, and runs the evaluation.

### 5.2. Reproduce from scratch

Ensure that the RSNA training mammograms are available and a GPU is enabled.

Set:

```python
EXTRACT_FEATURES = True
```

Run all cells in order. The notebook creates a new feature cache at `OUTPUT_DIR/cc_features.npz` before training and evaluating both classification heads.

Keep the supplied experimental settings unchanged, particularly `SPLIT_SEED = 42`, `SEED = 42`, `IMAGE_SIZE = 512`, and `TARGET_SENSITIVITY = 0.85`. Results can vary slightly across hardware and package versions.

## 6. Results

Held-out test results from the supplied notebook run on 3,572 breasts, including 73 cancer-positive breasts.

| Metric | Baseline | Age-reweighted |
| --- | ---: | ---: |
| AUROC | 0.6294 | 0.6289 |
| AUPRC (average precision) | 0.0301 | 0.0303 |
| FNR, under 60 | 20.83% (5/24) | 16.67% (4/24) |
| FNR, 60 or older | 18.37% (9/49) | 18.37% (9/49) |
| Absolute FNR gap | 2.47 pp | 1.70 pp |
| FPR, under 60 | 65.92% (1,234/1,872) | 72.12% (1,350/1,872) |
| FPR, 60 or older | 67.55% (1,099/1,627) | 67.06% (1,091/1,627) |
| Total missed cancers | 14 | 13 |
| Total false positives | 2,333 | 2,441 |

The FNR gap narrowed because one fewer cancer was missed in the younger group, while the older group did not change. False positives in the younger group rose from 1,234 to 1,350. The paired patient-bootstrap estimate for the change in the absolute FNR gap (age-reweighted minus baseline) is −0.77 percentage points (95% CI: −11.53 to +9.75 percentage points). With only 73 cancer-positive test breasts and a confidence interval that includes zero, this is not clear evidence of an improvement.

## 7. Generated outputs

### 7.1. Committed artifacts

The [artifacts/](artifacts/) directory contains the two required CSV files from the experiment:

| File | Description |
| --- | --- |
| [`patient_splits.csv`](artifacts/patient_splits.csv) | Fixed patient-level train, validation and test assignments |
| [`breast_predictions.csv`](artifacts/breast_predictions.csv) | Combined validation and test breast-level scores and binary predictions for both models |

These files allow the saved split and predictions to be inspected without retraining.

### 7.2. Outputs generated during execution

Running the notebook saves the following files to `OUTPUT_DIR`. The two committed CSVs are regenerated, while the remaining files are intermediate outputs or optional caches and are not included in the repository.

| File | Description |
| --- | --- |
| `patient_splits.csv` | Patient-level split assignments |
| `cohort_statistics.csv` | Cohort counts |
| `cc_image_manifest.csv` | Eligible CC images |
| `cc_features.npz` | Feature cache, when generated |
| `baseline_head.pt` | Baseline head checkpoint |
| `age_reweighted_head.pt` | Reweighted head checkpoint |
| `baseline_breast_predictions.csv` | Baseline breast-level scores |
| `age_reweighted_breast_predictions.csv` | Reweighted breast-level scores |
| `breast_predictions.csv` | Combined validation/test breast-level scores and predictions |

The separate baseline and age-reweighted prediction CSVs are intermediate inputs to the evaluation module and are regenerated when the notebook runs. The evaluation metrics, bootstrap confidence intervals and density comparison tables are displayed in the notebook.

Raw mammograms must not be uploaded to the repository. Check the [competition rules](https://www.kaggle.com/competitions/rsna-breast-cancer-detection/rules) before publishing derived data.
