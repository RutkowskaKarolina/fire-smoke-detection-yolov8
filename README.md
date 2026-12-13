# Fire and Smoke Detection - YOLOv8s Experimental Study

Master's thesis research project focused on detecting fire and smoke in images using deep learning.

The study investigates how selected training hyperparameters affect the detection performance of a fixed YOLOv8s architecture.

## 1. Research Objective

The objective is to optimize the training configuration of YOLOv8s without modifying its architecture.

The investigated hyperparameters are:

- Learning rate
- Number of training epochs
- Batch size
- Data augmentation

The baseline configuration (E0) is compared with controlled experimental variants (E1-E4). A combined configuration (E5) will be selected using validation results.

### Research Hypothesis

Compared with the baseline configuration, the optimized model should achieve:

- An improvement of at least 3 percentage points in mAP@0.5.
- Recall no more than 2 percentage points below the baseline.
- A reduction of at least 5% in false positives per image (FP/image).

These criteria will be evaluated experimentally. They are not yet confirmed.

## 2. Dataset

The project uses the *Smoke Fire Detection YOLO* dataset obtained from Kaggle.

Dataset source: [Smoke Fire Detection YOLO](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo)

The dataset contains 21,527 images with YOLO-format bounding-box annotations.

### 2.1. Original Dataset Split

| Split | Images |
|---|---:|
| Training | 14,122 |
| Validation | 3,099 |
| Test | 4,306 |
| **Total** | **21,527** |

### 2.2. Classes and Annotation Format

The dataset contains two object classes:

- `0` - smoke
- `1` - fire

Each annotation follows the YOLO format:

```text
class_id x_center y_center width height
```

Bounding-box coordinates and dimensions are normalized relative to the original image dimensions.

| Variable | Description | Allowed values |
|---|---|---|
| class_id | Object class identifier | 0 or 1 |
| x_center | Normalized horizontal center | 0-1 |
| y_center | Normalized vertical center | 0-1 |
| width | Normalized bounding-box width | Greater than 0, up to 1 |
| height | Normalized bounding-box height | Greater than 0, up to 1 |

Empty annotation files represent images without annotated fire or smoke objects.

### Dataset Source and License

The dataset is based on the D-Fire dataset developed by GAIA and distributed through Kaggle by Sayed Gamal.

- Original dataset: [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset)
- Dataset distribution: [Smoke Fire Detection YOLO](https://www.kaggle.com/datasets/sayedgamal99/smoke-fire-detection-yolo)
- License declared on Kaggle: [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)
- Access method: Download from Kaggle.
- Dataset version: Version 1.
- Original dataset download size: 3.12 GB.

The dataset is used for academic research and experimental model development.

The original images and annotations are not included in this repository.

### 2.3. Dataset Structure

The project separates original, cleaned, and final modelling-ready data:

```text
data/
    raw/
        data/
            train/
                images/
                labels/
            val/
                images/
                labels/
            test/
                images/
                labels/

    processed/
        train/
            images/
            labels/
        val/
            images/
            labels/
        test/
            images/
            labels/

    model_ready/
        train/
            images/
            labels/
        val/
            images/
            labels/
        test/
            images/
            labels/
        data.yaml
```

- `data/raw/` contains the original dataset.
- `data/processed/` contains cleaned annotations and images with the original split.
- `data/model_ready/` contains the final group-based dataset split used in modelling experiments.

## 3. Data Preprocessing

### 3.1. Annotation Cleaning

The preprocessing pipeline validates annotation formats, class identifiers, numerical values, and bounding-box geometry.

The following operations were performed:

- Clipping bounding boxes extending beyond image boundaries.
- Removing invalid zero-sized bounding boxes.
- Preserving valid annotations.
- Preserving images without annotated objects.
- Recording annotation modifications in a preprocessing report.

The preprocessing procedure identified 397 annotation issues.

| Operation | Count |
|---|---:|
| Bounding-box clipping | 379 |
| Removal of zero-sized bounding boxes | 18 |
| **Total** | **397** |

All 18 images affected by bounding-box removal retained at least one valid annotation.

The images were therefore preserved in the dataset.

The preprocessing report is generated at:

```text
reports/preprocessing_report.csv
```

### 3.2. Dataset Completeness

All 21,527 images have corresponding annotation files.

No missing image-label pairs were identified.

Following preprocessing, annotation validation reported zero errors under the implemented numerical tolerance.

### 3.3. Image Preprocessing

Original image resolutions are preserved during dataset preparation.

Images are resized and padded by the Ultralytics data-loading pipeline according to the configured input image size of 640 pixels.

Image normalization is handled internally by Ultralytics.

Data augmentation is applied during training only. Validation and test images are not subject to training augmentation.

Augmentation settings will remain controlled across experiments, except when augmentation itself is the investigated factor.

### 3.4. JPEG Integrity and Dataset Version 2

During GPU environment verification, JPEG end-marker issues were identified in the final modelling-ready dataset.

A total of 85 JPEG images required repair:

- Training split: 83 images.
- Validation split: 2 images.
- Test split: 0 images modified.

One image was automatically repaired by Ultralytics during the initial GPU sanity check. The remaining 84 images were repaired explicitly using Pillow.

The explicit repair procedure uses EXIF orientation handling, RGB conversion, JPEG quality 100, and disabled chroma subsampling.

Image dimensions, annotation files, image identifiers, group assignments, and dataset split membership were preserved.

The repair procedure is documented in:

`src/preprocessing/repair_jpeg.py`

The original repair report is stored in:

`reports/preprocessing/jpeg_repair_report.csv`

The report records image paths, split membership, SHA-256 hashes before and after repair, available image dimensions, and repair status.

The repaired dataset is designated as `model_ready v2`.

The reference dataset archive and repair archive are stored in the project's Google Drive storage:

- `model_ready_v2.zip`
- `jpeg_repairs.zip`

All 85 repaired images were synchronized between Google Colab and the local environment and verified against the reference SHA-256 hashes.

Five local source images already matched their documented post-repair hashes. The validator therefore accepts either the documented pre-repair or post-repair source hash, while requiring an exact post-repair hash for the final image.

Final dataset validation confirmed:

| Validation criterion | Result |
|---|---:|
| Documented JPEG repairs | 85 |
| Verified JPEG repairs | 85 |
| Total images | 21,527 |
| Total objects | 26,539 |
| Negative images | 9,838 |
| Total groups | 12,205 |
| Cross-split groups | 0 |
| Cross-split exact hashes | 0 |
| Validation errors | 0 |

The original group-based split remains unchanged.

JPEG recompression may produce different binary outputs across software environments. Therefore, the verified reference archive, rather than repeated JPEG recompression, is used for exact reproduction of the repaired dataset.

## 4. Duplicate Detection and Data Leakage Prevention

### 4.1. Exact Duplicate Detection

SHA-256 hashing was used to identify byte-identical image files.

No exact duplicate images were reported by the initial audit.

### 4.2. Near-Duplicate Detection

Perceptual hashing (pHash) was used to identify visually similar images.

The initial cross-split analysis used a maximum Hamming distance of 5.

| Statistic | Value |
|---|---:|
| Successfully hashed images | 21,527 |
| Hashing failures | 0 |
| Detected cross-split candidate pairs | 112,592 |

Visual inspection of selected candidate pairs revealed recurring camera locations, similar backgrounds, and images captured under different environmental conditions.

These similarities introduced a potential risk of data leakage between the original training, validation, and test sets.

### 4.3. Similarity Threshold Selection

Candidate image groups were analyzed using Hamming distance thresholds of 0, 2, and 4.

A maximum Hamming distance of 4 was selected as the operational threshold for the final grouping procedure, supported by visual inspection of selected image groups.

This threshold represents an empirical similarity criterion rather than a guarantee that all related scenes are identified.

The final similarity analysis included both within-split and cross-split image pairs.

| Statistic | Value |
|---|---:|
| Successfully hashed images | 21,527 |
| Maximum Hamming distance | 4 |
| Detected similarity pairs | 218,218 |

### 4.4. Image Grouping

Connected components of the image similarity graph were constructed using a Union-Find algorithm.

Images connected through detected similarity relationships were assigned to the same group.

| Statistic | Value |
|---|---:|
| Total image groups | 12,205 |
| Single-image groups | 11,354 |
| Multi-image groups | 851 |
| Images in multi-image groups | 10,173 |
| Largest image group | 1,206 |

The grouping procedure also included images without detected similarity relationships.

Connected-component grouping may introduce chaining effects, where indirectly connected images are not necessarily similar to every other image in the same group.

### 4.5. Group-Based Dataset Splitting

A deterministic group-based splitting procedure was implemented using random seed 42.

The assignment algorithm attempts to preserve the original dataset proportions while balancing:

- Total image counts.
- Images containing smoke.
- Images containing fire.
- Images without annotated objects.
- Smoke object counts.
- Fire object counts.

Each image group is assigned exclusively to one dataset split.

### 4.6. Final Dataset Split

| Split | Original images | Final images | Final proportion |
|---|---:|---:|---:|
| Training | 14,122 | 14,042 | 65.23% |
| Validation | 3,099 | 3,128 | 14.53% |
| Test | 4,306 | 4,357 | 20.24% |
| **Total** | **21,527** | **21,527** | **100%** |

No images were removed during the group-based splitting procedure.

The final validation confirmed:

- Zero detected cross-split image groups.
- Zero cross-split similarity pairs among the 218,218 identified pairs.
- Zero cross-split exact image hashes.
- Zero missing image-label pairs.
- Zero annotation validation errors.

The final dataset split is fixed for all subsequent modelling experiments.

The procedure reduces the identified risk of data leakage but cannot guarantee complete independence between all camera locations or visually related scenes.

## 5. Exploratory Data Analysis (EDA)

### 5.1. Class Distribution

The cleaned dataset contains 26,539 annotated objects.

| Class | Objects |
|---|---:|
| Smoke | 11,854 |
| Fire | 14,685 |
| **Total** | **26,539** |

![Class distribution](reports/eda/plots/02_class_distribution.png)

Fire annotations are more frequent than smoke annotations at the object level.

However, the distribution of images containing each class differs from the distribution of individual objects.

### 5.2. Image-Level Class Distribution

| Category | Images | Percentage |
|---|---:|---:|
| Images containing smoke | 10,525 | 48.89% |
| Images containing fire | 5,822 | 27.04% |
| Images containing both classes | 4,658 | 21.64% |
| Images without annotated objects | 9,838 | 45.70% |

The smoke and fire categories overlap because a single image may contain both classes.

![Positive and negative images](reports/eda/plots/03_positive_negative_images.png)

Images without annotated objects are retained because they provide important background examples and support false-positive evaluation.

### 5.3. Class Distribution Across Final Splits

| Statistic | Train | Validation | Test |
|---|---:|---:|---:|
| Images | 14,042 | 3,128 | 4,357 |
| Smoke images | 6,958 | 1,497 | 2,070 |
| Fire images | 3,818 | 839 | 1,165 |
| Negative images | 6,503 | 1,399 | 1,936 |
| Smoke objects | 7,778 | 1,706 | 2,370 |
| Fire objects | 9,636 | 2,114 | 2,935 |

![Dataset split](reports/eda/plots/01_dataset_split.png)

The final split maintains broadly comparable image-level class proportions while keeping detected image groups separated.

### 5.4. Image Resolution

| Statistic | Width (px) | Height (px) |
|---|---:|---:|
| Minimum | 162 | 142 |
| Median | 1,061 | 700 |
| Maximum | 4,288 | 2,848 |

![Image resolutions](reports/eda/plots/04_image_resolutions.png)

The dataset contains images with substantially different resolutions.

The median aspect ratio is approximately 1.78, corresponding to a 16:9 image format.

![Aspect ratios](reports/eda/plots/05_aspect_ratios.png)

Resolution and aspect-ratio variability may affect the visibility of small objects after resizing.

### 5.5. Bounding-Box Size Distribution

Bounding-box area was analyzed relative to the original image area.

| Class | Median normalized area |
|---|---:|
| Smoke | 0.142416 |
| Fire | 0.005391 |

![Bounding-box area distribution](reports/eda/plots/06_bbox_area_distribution.png)

Smoke objects generally occupy substantially larger image regions than fire objects.

The median relative bounding-box area for smoke is approximately 26 times larger than for fire.

This difference may influence class-specific detection performance.

### 5.6. Object Size Categories

For exploratory analysis, objects were categorized using normalized bounding-box area:

- Small: less than 1% of image area.
- Medium: at least 1% and less than 10%.
- Large: at least 10%.

These are project-specific EDA categories rather than standard COCO object size definitions.

| Object size | Smoke | Fire |
|---|---:|---:|
| Small | 2,384 | 9,455 |
| Medium | 2,844 | 4,382 |
| Large | 6,626 | 848 |

![Object size categories](reports/eda/plots/07_object_size_categories.png)

Approximately 64.4% of fire objects belong to the small-object category.

In contrast, approximately 55.9% of smoke objects belong to the large-object category.

Small fire objects may be particularly difficult to detect after image resizing.

![Bounding-box dimensions](reports/eda/plots/08_bbox_dimensions.png)

### 5.7. Bounding-Box Correlations

Pearson correlations were calculated for normalized bounding-box dimensions and area.

| Variables | Correlation |
|---|---:|
| Width and height | 0.8314 |
| Width and area | 0.9234 |
| Height and area | 0.8994 |

![Bounding-box correlations](reports/eda/plots/09_bbox_correlations.png)

The strong positive correlations are consistent with bounding-box geometry.

Since area is calculated from width and height, these relationships should not be interpreted as independent predictive associations.

### 5.8. Dataset Limitations

The exploratory analysis identified several limitations:

- Repeated camera locations and similar backgrounds.
- Unequal object size distributions between classes.
- Different image resolutions and aspect ratios.
- Potential annotation inconsistencies.
- Very small annotated objects.
- Unequal numbers and sizes of image groups across dataset splits.
- Potential residual scene similarity not captured by perceptual hashing.

The dataset may contain visible individuals, vehicles, timestamps, or other contextual information.

No personal identification is performed as part of this research.

Generalization to previously unseen environments and camera locations cannot be guaranteed without additional independent evaluation.

## 6. Reproducing the Dataset Preparation Pipeline

All commands should be executed from the project root directory.

### Step 1 - Download the Dataset

Download the dataset from Kaggle and extract it into:

```text
data/raw/data/
```

The directory must contain `train`, `val`, and `test` subdirectories with corresponding `images` and `labels` folders.

### Step 2 - Prepare and Validate Annotations

```powershell
python src/preprocessing/prepare_dataset.py
python src/preprocessing/check_dataset.py
python src/preprocessing/validate_labels.py
```

### Step 3 - Perform the Initial Dataset Audit

```powershell
python src/eda/analyze_dataset.py
python src/eda/check_duplicates.py
python src/eda/check_near_duplicates.py
python src/eda/analyze_near_duplicates.py
python src/eda/visualize_duplicates.py
python src/eda/analyze_duplicate_groups.py
python src/eda/visualize_duplicate_groups.py
```

### Step 4 - Construct Image Groups

```powershell
python src/eda/check_all_near_duplicates.py
python src/eda/build_image_groups.py
python src/eda/analyze_group_labels.py
```

### Step 5 - Create and Validate the Group-Based Split

```powershell
python src/preprocessing/create_group_split.py
python src/eda/validate_group_split.py
```

### Step 6 - Inspect Images Affected by Annotation Removal

```powershell
python src/eda/visualize_removed_labels.py
```

### Step 7 - Build the Final Dataset

```powershell
python src/preprocessing/build_final_dataset.py
```

The final dataset is generated in:

```text
data/model_ready/
```

The dataset-building script generates the final YOLO dataset configuration automatically.

The target directory must not already exist when building a new final dataset.

### Step 7a - Restore the Reference Dataset Version

For Task 05 and subsequent modelling experiments, use the frozen group assignments and the reference `model_ready v2` dataset.

Do not regenerate image groups or dataset split assignments when reproducing the modelling experiments.

After building the original modelling-ready dataset, obtain the reference `jpeg_repairs.zip` archive from the project's Google Drive storage.

Extract the archive into the project root directory, preserving its internal directory structure and replacing the documented images.

Alternatively, restore the complete `model_ready_v2.zip` reference dataset archive.

Adapt the absolute dataset path in `data/model_ready/data.yaml` to the current environment.

Run the final dataset validator in the local environment with the source images in `data/processed/` available:

```powershell
python src/preprocessing/validate_final_dataset.py
```

Expected results:

- Documented JPEG repairs: 85.
- Verified JPEG repairs: 85.
- Total errors: 0.
- PASS: Final dataset validated.

When restoring only the reference archive in Colab, the full validator cannot check source images that are absent. Instead, verify image-label counts, the dataset YAML path and class mapping, and the SHA-256 hashes of all 85 repaired final images against `sha256_after` in the repair report. This is a limited restoration check, not a replacement for the full local dataset validation.

The `repair_jpeg.py` script documents the explicit repair procedure but is not required when restoring the verified reference archive.

The reference archives are not included in Git. Access to the project's external artifact storage is required for exact restoration.

### Step 8 - Generate Final EDA Statistics and Figures

```powershell
python src/eda/analyze_image_bbox_sizes.py
python src/eda/generate_eda_plots.py
```

The generated figures are stored in:

```text
reports/eda/plots/
```

### Step 9 - Verify YOLO Dataset Configuration

```powershell
python -c "from ultralytics.data.utils import check_det_dataset; d = check_det_dataset('data/model_ready/data.yaml', autodownload=False); print(d['names'])"
```

The expected class mapping is:

```text
{0: 'smoke', 1: 'fire'}
```

The generated dataset configuration contains an environment-specific absolute path.

When transferring the dataset to another machine or Google Colab, the dataset path must be adapted to the new environment.

### Generated Reproducibility Reports

The pipeline generates intermediate and final reports, including:

```text
reports/
    preprocessing_report.csv
    eda/
        exact_duplicates.csv
        near_duplicates_cross_split.csv
        near_duplicates_summary.csv
        near_duplicates_all.csv
        image_groups.csv
        group_statistics.csv
        group_split.csv
        final_dataset_manifest.csv
        image_sizes.csv
        bbox_sizes.csv
        bbox_correlations.csv
        plots/
```

Large generated reports are excluded from Git tracking and can be recreated by executing the corresponding scripts.

Selected statistical summaries, EDA figures, the preprocessing report, image group assignments, group split assignments, and the final dataset manifest are retained in the repository to support reproducibility.

## 7. Environment and Dependencies

The project was prepared locally using:

- Python 3.12.2
- Ultralytics 8.3.200
- PyTorch 2.15.0
- PyCharm
- Windows PowerShell

Both Task 05 baseline training runs and final validation evaluations were completed on NVIDIA Tesla T4 GPUs in Google Colab.

### Installation

Create and activate a virtual environment on Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

The dependency versions are recorded in `requirements.txt`.

GPU-specific PyTorch compatibility must be verified separately when configuring the Google Colab environment.

All commands should be executed from the project root directory.

### Google Colab GPU Environment

The GPU environment was configured and technically verified using Google Colab Pro.

| Component | Version or specification |
|---|---|
| Operating system | Linux |
| Python | 3.13.16 |
| Ultralytics | 8.3.200 |
| PyTorch | 2.14.1+cu130 |
| Torchvision | 0.29.1+cu130 |
| CUDA | 13.0 |
| GPU | NVIDIA Tesla T4 |
| Pillow | 11.3.0 |

CUDA availability and GPU tensor operations were verified successfully.

A one-epoch YOLOv8s sanity check was completed using approximately 5% of the training split and the full validation split.

The sanity check confirmed that the training and validation pipelines could execute successfully on the GPU.

The sanity-check checkpoint and metrics are not used as baseline research results.

Both full baseline experiments started from their respective original pretrained weights. The initial sanity-check checkpoint was not reused.

Google Drive is used for persistent dataset storage, training artifacts, and model checkpoints.

The completed baseline runs used Ultralytics 8.3.200 and PyTorch 2.14.1+cu130. Python 3.13.16 was recorded in the initial E0 session and Python 3.13.18 in subsequent sessions and final evaluations.

## 8. Baseline Training (E0)

The baseline uses the YOLOv8s architecture initialized from pretrained `yolov8s.pt` weights.

The baseline configuration is stored in:

```text
config/baseline.yaml
```

The configuration references the final dataset:

```text
data/model_ready/data.yaml
```

To start baseline training:

```powershell
python src/training/train.py --config config/baseline.yaml
```

The baseline configuration uses the following fixed training parameters:

| Parameter | Value |
|---|---|
| Model | YOLOv8s |
| Initial weights | yolov8s.pt |
| Epochs | 100 |
| Image size | 640 |
| Batch size | 16 |
| Optimizer | SGD |
| Initial learning rate | 0.01 |
| Momentum | 0.937 |
| Weight decay | 0.0005 |
| Random seed | 42 |
| Deterministic training | Enabled |

The optimizer is explicitly set to SGD rather than `auto` to prevent automatic optimizer selection from overriding the configured learning rate.

These settings define the reference configuration for subsequent controlled experiments.

Training artifacts and model checkpoints are saved under `models/` and excluded from Git tracking.

### E0 Training Results

The E0 baseline completed all 100 epochs on the full training split using `model_ready v2` and an NVIDIA Tesla T4 GPU.

| Parameter | Value |
|---|---|
| Planned / completed epochs | 100 / 100 |
| Training images | 14,042 |
| Validation images | 3,128 |
| Training status | Completed |
| Training sessions | Epochs 1-47 and 48-100 |
| Recorded training time | 31,739.7 seconds (8.8166 hours) |
| Saved checkpoints | best.pt, last.pt |

Training was interrupted during epoch 48 and resumed from the saved `last.pt` checkpoint. The original configuration was retained. The combined training history contains 100 unique consecutive epochs. The reported time is the sum of the recorded session times, not elapsed calendar time.

The final validation evaluation uses `best.pt`. The preliminary 47-epoch results are superseded by the completed experiment.

### 8.1. Additional Lightweight Baseline (YOLOv8n)

YOLOv8n is an additional lightweight reference detector for the comparative baseline analysis in Task 05. Its training and final validation evaluation have been completed.

The model is initialized from pretrained `yolov8n.pt` weights.

Its configuration is stored in:

`config/baseline_yolov8n.yaml`

To start training:

```powershell
python src/training/train.py --config config/baseline_yolov8n.yaml
```

Both baseline configurations specify the same dataset version, frozen dataset split, training hyperparameters, primary random seed, and evaluation protocol.

| Parameter | E0 | Additional baseline |
|---|---|---|
| Architecture | YOLOv8s | YOLOv8n |
| Initial weights | yolov8s.pt | yolov8n.pt |
| Epochs | 100 | 100 |
| Image size | 640 | 640 |
| Batch size | 16 | 16 |
| Optimizer | SGD | SGD |
| Initial learning rate | 0.01 | 0.01 |
| Momentum | 0.937 | 0.937 |
| Weight decay | 0.0005 | 0.0005 |
| Random seed | 42 | 42 |
| Dataset version | model_ready v2 | model_ready v2 |

YOLOv8n provides a lightweight deep-learning reference rather than a classical machine-learning baseline.

Its inclusion does not modify the primary research objective.

The additional baseline is excluded from the E0-E5 hyperparameter optimization study and is not the reference model for hypothesis H1.

YOLOv8s E0 remains the primary experimental baseline.

YOLOv8n completed 100 epochs in two sessions (epochs 1-46 and 47-100), resuming from `last.pt`. The recorded session times total 26,075.3 seconds (7.2431 hours). The final evaluation uses `best.pt`.

#### Rationale and limitations of the baseline selection

A conventional detector using handcrafted color, texture or gradient features with a classifier would additionally require region proposals or sliding windows, bounding-box generation and post-processing. The irregular shapes, variable appearance and diffuse boundaries of smoke and fire make the design of such a pipeline particularly challenging. YOLOv8n instead provides a lower-capacity detector with the same output format and evaluation protocol as YOLOv8s, enabling a controlled comparison of detection quality and computational cost.

This is a methodological rationale, not empirical evidence that classical machine learning is inferior. No classical detector was evaluated. The use of two deep-learning baselines instead of a simple and classical ML baseline is a deviation from the default Task 05 requirement and remains subject to supervisor acceptance.

## 9. Experimental Design

The experiments follow a controlled comparison:

| Experiment | Investigated factor |
|---|---|
| E0 | Baseline |
| E1 | Learning rate |
| E2 | Number of epochs |
| E3 | Batch size |
| E4 | Data augmentation |
| E5 | Combined configuration selected on validation data |

The YOLOv8s architecture, final dataset split, and initial pretrained weights remain fixed.

The test set must not be used to select hyperparameters.

The currently implemented experimental configurations are located in:

```text
config/experiments/
```

Additional configurations will be added as the experimental study progresses.

## 10. Evaluation

The evaluation script is located at:

```text
src/evaluation/evaluate.py
```

The following metrics are calculated:

- mAP@0.5
- mAP@0.5:0.95
- Precision
- Recall
- FP/image


### 10.1. Validation

After training E0, run:

```powershell
python src/evaluation/evaluate.py --weights models/E0_baseline/weights/best.pt --data data/model_ready/data.yaml --split val
```

To evaluate the additional lightweight baseline:

```powershell
python src/evaluation/evaluate.py --weights models/baseline_yolov8n/weights/best.pt --data data/model_ready/data.yaml --split val
```

Both baseline models are evaluated using identical evaluation settings.

The held-out test set is not used during baseline development or hyperparameter selection.

Validation results are used to compare experimental configurations and select the combined E5 configuration.

### 10.2. Held-Out Test

After experimental configurations have been selected and frozen, run:

```powershell
python src/evaluation/evaluate.py --weights models/E0_baseline/weights/best.pt --data data/model_ready/data.yaml --split test
```

The selected E5 checkpoint must also be evaluated on the held-out test set.

### 10.3. FP/image Methodology

False positives are counted using class-aware one-to-one matching between predictions and ground-truth bounding boxes.

| Parameter | Value |
|---|---|
| Confidence threshold for standard detection metrics | 0.001 |
| Confidence threshold for FP/image | 0.25 |
| NMS IoU threshold | 0.70 |
| Ground-truth matching IoU | 0.50 |
| Image size | 640 |

Predictions are processed in descending confidence order.

Each ground-truth object can be matched to at most one prediction of the same class.

A prediction is considered a true positive if it matches an unmatched ground-truth object of the same class with IoU greater than or equal to 0.50.

Unmatched predictions are counted as false positives.

FP/image is calculated as:

**FP/image = Total false-positive detections / Total evaluated images**

Images without annotated objects are included in the denominator.

Standard YOLO detection metrics are calculated using a confidence threshold of 0.001.

FP/image is calculated separately using a fixed confidence threshold of 0.25.

The NMS IoU threshold is 0.70 for both procedures.

These evaluation settings remain identical across all experimental configurations.

### 10.4. Final Baseline Results

Both completed baseline checkpoints (`best.pt`) were independently evaluated on the same 3,128 validation images, including 1,399 negative images and 3,820 annotated objects, using the established protocol and an NVIDIA Tesla T4 GPU.

| Metric | YOLOv8s (E0) | YOLOv8n |
|---|---:|---:|
| mAP@0.5 | 0.648607 | 0.617785 |
| mAP@0.5:0.95 | 0.348733 | 0.329856 |
| Precision | 0.638942 | 0.665844 |
| Recall | 0.610427 | 0.547009 |
| False positives | 1,121 | 1,059 |
| FP/image | 0.358376 | 0.338555 |
| Training time (hours) | 8.8166 | 7.2431 |
| Parameters (fused model) | 11,126,358 | 3,006,038 |
| GFLOPs (fused model) | 28.4 | 8.1 |
| Inference time per image (ms) | 4.8 | 2.5 |

Inference times are indicative measurements from the final validation runs, not a dedicated repeated latency benchmark.

#### Class-specific results

| Model | Class | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| YOLOv8s | Smoke | 0.542 | 0.265 | 0.616 | 0.480 |
| YOLOv8s | Fire | 0.755 | 0.432 | 0.662 | 0.741 |
| YOLOv8n | Smoke | 0.493 | 0.229 | 0.638 | 0.392 |
| YOLOv8n | Fire | 0.742 | 0.431 | 0.694 | 0.702 |

Class-specific metrics are reported to three decimal places, as displayed in the evaluation logs.

YOLOv8s achieves 3.08 percentage points higher mAP@0.5 and 6.34 percentage points higher Recall. YOLOv8n achieves higher Precision and approximately 5.53% fewer false positives per image, with approximately 73% fewer fused parameters and 18% shorter recorded training time. Neither model dominates across all metrics.

#### Error analysis

| Confusion matrix observation | YOLOv8s | YOLOv8n |
|---|---:|---:|
| Correct smoke detections | 798 | 706 |
| Correct fire detections | 1,570 | 1,535 |
| Unmatched smoke ground truths | 895 | 990 |
| Unmatched fire ground truths | 526 | 564 |
| Cross-class confusions | 31 | 25 |
| Unmatched smoke predictions | 385 | 354 |
| Unmatched fire predictions | 648 | 648 |

Smoke is the more difficult class for both models. The proportions of unmatched smoke ground truths are 52.46% and 58.03%, compared with 24.88% and 26.68% for fire, respectively. Direct cross-class confusion is less frequent than unmatched ground truths. Diffuse boundaries, transparency and background similarity are plausible explanations requiring image-level investigation.

The Ultralytics confusion matrix and the custom FP/image procedure use different matching rules. The official FP/image values are taken from `evaluate.py`, not from the confusion matrix background column.

#### Training dynamics

Both models show substantial early improvement followed by a plateau in validation mAP around epochs 50-60. Training localization losses continue to decrease while validation localization losses increase slightly in later epochs, suggesting possible localization overfitting. Validation classification loss generally improves. These observations motivate controlled investigation of training duration and other hyperparameters, but do not establish an optimal epoch count.

#### Implications for H1

The E0 validation results imply provisional optimization targets of mAP@0.5 >= 0.678607, Recall >= 0.590427 and FP/image <= 0.3404572 (using the reported rounded baseline value). All three criteria must be satisfied jointly. Final hypothesis assessment will use the held-out test set after model selection. YOLOv8n is not the H1 reference.

#### Training and Evaluation Artifacts

The final results are stored in:

- `reports/baselines/E0_baseline/`
- `reports/baselines/baseline_yolov8n/`

Each directory contains 16 files: `results.csv`, `evaluation_metrics.json`, `validation_metrics.png`, `training_validation_losses.png`, two confusion matrices, four metric curves and six example validation images (labels and predictions).

![YOLOv8s validation metrics](reports/baselines/E0_baseline/validation_metrics.png)

![YOLOv8s training and validation losses](reports/baselines/E0_baseline/training_validation_losses.png)

![YOLOv8s normalized confusion matrix](reports/baselines/E0_baseline/confusion_matrix_normalized.png)

![YOLOv8n validation metrics](reports/baselines/baseline_yolov8n/validation_metrics.png)

![YOLOv8n training and validation losses](reports/baselines/baseline_yolov8n/training_validation_losses.png)

![YOLOv8n normalized confusion matrix](reports/baselines/baseline_yolov8n/confusion_matrix_normalized.png)

#### Reproducing Training Visualizations

To regenerate training and validation plots for both
baseline models, run:

```powershell
python src/evaluation/plot_training_results.py
```

To regenerate plots for an individual baseline, run:

```powershell
python src/evaluation/plot_training_results.py --experiment E0_baseline
python src/evaluation/plot_training_results.py --experiment baseline_yolov8n
```

The script uses the complete training histories stored in
`reports/baselines/`. No model weights, dataset images,
GPU access, or additional training are required.

The script verifies epoch continuity and accounts for
training-time resets caused by resumed training sessions.

The reported training time represents the recorded
training duration, excluding interruptions and unrecorded
partial epochs.

The script also supports custom experiment CSV files
through the `--results`, `--output`, and `--model-name`
arguments, enabling reuse in subsequent E1-E5 experiments.

The held-out test set has not been used for model evaluation or hyperparameter selection. H1 remains unverified.

## 11. Technical Verification

The project has undergone local technical verification.

### Experimental Infrastructure

- One-epoch CPU smoke test completed successfully.
- Evaluation script passed Python syntax checking.
- Basic one-to-one matching tests completed.
- FP counting tested on real validation images.

These initial tests were performed before the final group-based dataset split was introduced.

The smoke test is not considered a baseline research experiment.

### Final Dataset Verification

- All 21,527 images preserved.
- All images have corresponding annotation files.
- Final annotation validation completed without errors.
- Group-based dataset split validated.
- No detected similarity pairs crossing the final dataset splits.
- No exact image hashes crossing the final dataset splits.
- Final YOLO dataset configuration successfully verified.
- Nine exploratory analysis figures generated.


### GPU and JPEG Integrity Verification

- Google Colab GPU environment successfully configured.
- One-epoch GPU sanity check completed.
- 85 JPEG repairs documented and verified.
- Reference dataset archive created and checked.
- Local dataset synchronized with the repaired reference images.
- Final dataset validation completed with zero errors.
- Original group-based dataset split preserved.

Both baseline training runs and final validation evaluations are complete. Local checks confirmed 16 artifacts per model, 100 consecutive epochs, completed training status, final validation results and no test-set evaluation.

## 12. Reproducibility

The project uses YAML configuration files and a fixed primary random seed of 42.

The original dataset is not committed to the repository.

For each full experiment, the following information should be recorded:

- Experiment configuration.
- Dataset version and source.
- Data preprocessing procedure.
- Final dataset manifest.
- Python and library versions.
- GPU environment.
- Initial model weights.
- Random seed.
- Training metrics and artifacts.
- Validation results.
- Final test results, where applicable.

To reproduce an experiment, the same dataset split, initial weights, training configuration, and evaluation protocol should be used.

Deterministic settings are enabled where supported, although exact numerical reproducibility across different hardware and software environments cannot be guaranteed. Both baselines use a single seed (42); between-seed variability has not been measured. Training checkpoints and reference dataset archives are stored externally on Google Drive and are not included in Git. For Colab training, adapt the dataset and output paths, select the GPU device, retain the configured hyperparameters and save checkpoints persistently. Both completed runs were resumed from checkpoints after interruptions.

## 13. Project Status

### Task 03 - Experimental Plan and Study Design

- [x] Research hypothesis defined.
- [x] Baseline configuration implemented.
- [x] Experimental protocol established.
- [x] Evaluation methodology implemented.
- [x] Initial technical verification completed.

### Task 04 - Data, EDA, and Feature Engineering

- [x] Dataset audit.
- [x] Annotation cleaning.
- [x] Exact duplicate analysis.
- [x] Near-duplicate analysis.
- [x] Image grouping.
- [x] Group-based dataset splitting.
- [x] Final dataset construction.
- [x] Final dataset validation.
- [x] Exploratory data analysis.
- [x] EDA visualization.
- [x] Dependency documentation.
- [x] Dataset source verification.
- [x] Dataset license verification (CC0 1.0).
- [x] Exact dataset version verification (Version 1).


### Task 05 - Baseline Models

- [x] GPU environment configuration and sanity check.
- [x] JPEG integrity verification and reference dataset version 2 preparation.
- [x] Final dataset validation.
- [x] YOLOv8s and YOLOv8n baseline configurations.
- [x] Full YOLOv8s baseline training (100/100 epochs).
- [x] Full YOLOv8n baseline training (100/100 epochs).
- [x] Checkpoint preservation and training resumption.
- [x] Final standard validation metrics and FP/image evaluation for both models.
- [x] Training and validation curve visualization.
- [x] Comparative baseline evaluation and error analysis.
- [x] Local verification of final result artifacts.
- [ ] Final revised submission and supervisor acceptance of the baseline selection.

The baseline experiments are complete. Their final validation results supersede the preliminary E0 results.

### Task 06 - Target Model

- [ ] Controlled hyperparameter experiments.
- [ ] Combined configuration selection.
- [ ] Final held-out test evaluation.
- [ ] Research hypothesis verification.

The repository is under active development. Final baseline validation results are available; target-model optimization and final held-out test evaluation remain pending.
````