# Cotton vs. Palmer Weed — Trained Models and Results

**Course:** CS 441 — Applied Machine Learning, University of Illinois Urbana-Champaign

## Overview

This experiment compares supervised deep learning (ResNet18) using both end-to-end fine-tuning and linear probing, with two traditional classifiers using raw image pixels: K-Nearest Neighbors (KNN) and logistic regression. All models classify individual plant images as Cotton or Palmer weed using identical training, validation, and testing splits.

## Dataset

The dataset consists of 4,286 individual plant images belonging to two classes: Cotton and Palmer weed.

| Split | Cotton | Palmer | Total |
|---|---:|---:|---:|
| Training | 1,127 | 1,658 | 2,785 |
| Validation | 300 | 451 | 751 |
| Testing | 300 | 450 | 750 |
| **Total** | **1,727** | **2,559** | **4,286** |

Training data is used to fit the models, validation data is used for model selection and hyperparameter tuning, and test data is reserved for final evaluation. All models are evaluated on the same 750 test images.

## Data Leakage Verification

To ensure that there are no identical images shared between the training, validation, and testing datasets, we developed a Python program named `check_data_leakage.py`.

The program uses SHA-256 hashing of image pixel data to detect duplicate images across all three dataset splits, regardless of their filenames.

To perform the verification, run:

```bash
python3 check_data_leakage.py
```

### Verification Results

```text
train: 2785 images
valid: 751 images
test: 750 images

Train vs Valid
Overlapping unique images: 0
PASS

Train vs Test
Overlapping unique images: 0
PASS

Valid vs Test
Overlapping unique images: 0
PASS

========== FINAL RESULT ==========
PASS: No identical images across dataset splits.
```

### Conclusion

All three comparisons passed successfully with zero overlapping images. These results confirm that there is no data leakage caused by identical images across the training, validation, and testing datasets. This ensures that no pixel-identical image used in one dataset split appears in another.

## Saved Models

| Model | Saved file | Description |
|---|---|---|
| ResNet18 | `resnet18_best.pth` | PyTorch checkpoint containing trained model weights |
| ResNet18 Linear Probing | `resnet18_linear_probe_best.pth` | PyTorch checkpoint containing frozen backbone and trained linear head weights |
| Raw Pixels + KNN | `knn_pixels.joblib` | Fitted scikit-learn classifier storing labeled training features |
| Raw Pixels + Logistic Regression | `logreg_pixels.joblib` | Fitted scikit-learn pipeline (standard scaler + logistic regression) |

## Project Structure

```text
final_project_AML/
├── processed_dataset/
│   ├── train/
│   │   ├── cotton/
│   │   └── palmer/
│   ├── valid/
│   │   ├── cotton/
│   │   └── palmer/
│   ├── test/
│   │   ├── cotton/
│   │   └── palmer/
│   └── README.md
├── deep_learning.py
├── linear_probe.py
├── knn.py
├── logistic_regression.py
├── check_data_leakage.py
├── resnet18_best.pth
├── resnet18_linear_probe_best.pth
├── knn_pixels.joblib
├── logreg_pixels.joblib
└── README.md
```

## Experiment 1 — Deep Learning (ResNet18)

ResNet18 is a supervised convolutional neural network used for binary image classification. The best model checkpoint is selected based on validation macro F1-score.

### Training Results

| Training statistic | Value |
|---|---:|
| Epochs completed | 30 |
| Best checkpoint epoch | 3 |
| Final training loss | 0.0034 |
| Final training accuracy | 99.86% |
| Final validation loss | 0.0011 |
| Final validation accuracy | 100.00% |
| Final validation macro F1 | 1.0000 |

The final training and validation statistics correspond to epoch 30, while the test results are obtained using the best checkpoint saved at epoch 3.

### Test Classification Report

| Class / Average | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cotton | 1.0000 | 0.9933 | 0.9967 | 300 |
| Palmer | 0.9956 | 1.0000 | 0.9978 | 450 |
| Macro average | 0.9978 | 0.9967 | 0.9972 | 750 |
| Weighted average | 0.9973 | 0.9973 | 0.9973 | 750 |

**Test accuracy: 99.73% (748/750)**

### Confusion Matrix

Rows represent actual labels, and columns represent predicted labels.

| Actual / Predicted | Cotton | Palmer |
|---|---:|---:|
| Cotton | 298 | 2 |
| Palmer | 0 | 450 |

The model correctly classified all 450 Palmer images and 298 out of 300 cotton images, resulting in only two incorrect predictions.

## Experiment 2 — Deep Learning (ResNet18 Linear Probing)

This experiment uses the same ImageNet-pretrained ResNet18 architecture, image preprocessing, data augmentation, and dataset splits as Experiment 1. Instead of end-to-end fine-tuning, the ResNet18 backbone is frozen and only the final linear classification layer (512 → 2) is trained. The best model checkpoint is selected based on validation macro F1-score.

### Training Results

| Training statistic | Value |
|---|---:|
| Epochs completed | 30 |
| Best checkpoint epoch | 28 |
| Final training loss | 0.0255 |
| Final training accuracy | 99.35% |
| Final validation loss | 0.0374 |
| Final validation accuracy | 99.60% |
| Final validation macro F1 | 0.9958 |

The final training and validation statistics correspond to epoch 30, while the test results are obtained using the best checkpoint saved at epoch 28.

### Test Classification Report

| Class / Average | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cotton | 0.9966 | 0.9900 | 0.9933 | 300 |
| Palmer | 0.9934 | 0.9978 | 0.9956 | 450 |
| Macro average | 0.9950 | 0.9939 | 0.9944 | 750 |
| Weighted average | 0.9947 | 0.9947 | 0.9947 | 750 |

**Test accuracy: 99.47% (746/750)**

### Confusion Matrix

Rows represent actual labels, and columns represent predicted labels.

| Actual / Predicted | Cotton | Palmer |
|---|---:|---:|
| Cotton | 297 | 3 |
| Palmer | 1 | 449 |

The model correctly classified 297 cotton images and 449 Palmer images, resulting in four incorrect predictions.

## Experiment 3 — Traditional KNN (Raw Pixels)

Each plant image is resized to 64 × 64 RGB and flattened into a 12,288-dimensional feature vector. KNN uses cosine distance to measure similarity between images. The optimal K value is selected based on validation macro F1-score.

### Hyperparameter Selection

| K | Validation accuracy | Validation macro F1 |
|---:|---:|---:|
| **1** | **0.8788** | **0.8780** |
| 3 | 0.8628 | 0.8623 |
| 5 | 0.8522 | 0.8518 |
| 7 | 0.8469 | 0.8465 |
| 9 | 0.8429 | 0.8426 |
| 11 | 0.8389 | 0.8386 |
| 15 | 0.8256 | 0.8254 |

**Selected K: 1**

### Test Classification Report

| Class / Average | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cotton | 0.8509 | 0.9700 | 0.9065 | 300 |
| Palmer | 0.9779 | 0.8867 | 0.9301 | 450 |
| Macro average | 0.9144 | 0.9283 | 0.9183 | 750 |
| Weighted average | 0.9271 | 0.9200 | 0.9207 | 750 |

**Test accuracy: 92.00% (690/750)**

### Confusion Matrix

| Actual / Predicted | Cotton | Palmer |
|---|---:|---:|
| Cotton | 291 | 9 |
| Palmer | 51 | 399 |

The KNN classifier correctly classified 291 cotton images and 399 Palmer images, resulting in 60 incorrect predictions.

## Experiment 4 — Logistic Regression (Raw Pixels)

Each plant image is preprocessed exactly as in the KNN experiment: padded to a square, resized to 64 × 64 RGB, and flattened into a 12,288-dimensional feature vector. Features are standardized (zero mean, unit variance) using statistics from the training set only, and an L2-regularized logistic regression classifier is fit on the training set. The inverse regularization strength C is selected based on validation macro F1-score.

### Hyperparameter Selection

| C | Validation accuracy | Validation macro F1 |
|---:|---:|---:|
| 1e-6 | 0.8602 | 0.8421 |
| **1e-5** | **0.9760** | **0.9752** |
| 1e-4 | 0.9561 | 0.9549 |
| 1e-3 | 0.9334 | 0.9322 |
| 1e-2 | 0.9308 | 0.9295 |
| 1e-1 | 0.9174 | 0.9163 |
| 1 | 0.9055 | 0.9043 |

**Selected C: 1e-5**

Strong regularization works best: with 12,288 features and only 2,785 training images, weakly regularized models overfit.

### Test Classification Report

| Class / Average | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cotton | 0.9425 | 0.9833 | 0.9625 | 300 |
| Palmer | 0.9886 | 0.9600 | 0.9741 | 450 |
| Macro average | 0.9655 | 0.9717 | 0.9683 | 750 |
| Weighted average | 0.9701 | 0.9693 | 0.9694 | 750 |

**Test accuracy: 96.93% (727/750)**

### Confusion Matrix

| Actual / Predicted | Cotton | Palmer |
|---|---:|---:|
| Cotton | 295 | 5 |
| Palmer | 18 | 432 |

The logistic regression classifier correctly classified 295 cotton images and 432 Palmer images, resulting in 23 incorrect predictions.

## Model Performance Comparison

| Metric | Raw Pixels + KNN | Raw Pixels + Logistic Regression | ResNet18 | ResNet18 Linear Probing |
|---|---:|---:|---:| ---: |
| Validation accuracy | 87.88% | 97.60% | **100.00%** | 99.60% |
| Test accuracy | 92.00% | 96.93% | **99.73%** | 99.47% |
| Macro precision | 91.44% | 96.55% | **99.78%** | 99.50% |
| Macro recall | 92.83% | 97.17% | **99.67%** | 99.39% |
| Macro F1-score | 91.83% | 96.83% | **99.72%** | 99.44% |
| Correct predictions | 690 | 727 | **748** | 746 |
| Incorrect predictions | 60 | 23 | **2** | 4 |
| Total test samples | 750 | 750 | 750 | 750 |

ResNet18 outperformed both traditional classifiers across all reported evaluation metrics. ResNet18 linear probing also outperformed both traditional classifiers, with two more test errors than end-to-end fine-tuning. Among the raw-pixel methods, logistic regression outperformed KNN, improving test accuracy by 4.93 percentage points and reducing classification errors from 60 to 23.

## Reproducing the Experiments

Navigate to the project directory and activate the virtual environment:

```bash
cd final_project_AML
python3 -m venv .venv
source venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

### Train ResNet18

```bash
python deep_learning.py --epochs 30
```

Saved model:

```text
resnet18_best.pth
```

### Train ResNet18 with Linear Probing

```bash
python linear_probe.py --epochs 30
```

Saved model:

```text
resnet18_linear_probe_best.pth
```

### Train and Evaluate KNN

```bash
python knn.py
```

Saved model:

```text
knn_pixels.joblib
```

### Train and Evaluate Logistic Regression

```bash
python logistic_regression.py
```

Saved model:

```text
logreg_pixels.joblib
```

Like `knn.py`, the script also accepts `--features resnet` (requires `resnet18_best.pth`) or `--features dinov2` to fit logistic regression on learned embeddings instead of raw pixels.

## Evaluation Methodology

- All models use identical training, validation, and testing datasets.
- ResNet18 learns model parameters exclusively from the training dataset.
- ResNet18 linear probing freezes the ImageNet-pretrained backbone and trains only the linear classification head using the training dataset.
- KNN fits its classifier using labeled training feature vectors.
- Logistic regression fits its feature scaler and weights exclusively on the training dataset.
- Validation data is used for checkpoint selection and hyperparameter tuning.
- Test data is reserved for final performance evaluation.
- Evaluation metrics include accuracy, precision, recall, F1-score, and confusion matrices.

## Limitations

- The KNN experiment produced numerical matrix multiplication warnings. Although execution completed successfully, numerical correctness should be verified.
- Several images share a source-image prefix and differ only by a crop suffix (e.g. `101_13-CH_1_..._506` to `_510`). Whether crops from the same source image or plant appear in more than one split has not been verified; such leakage would inflate validation and test scores for all models.
- The independence of physical plants and pots across dataset splits has not yet been verified.
- The reported performance reflects controlled greenhouse conditions and does not establish generalization to real-world agricultural environments.

## Future Experiments — Foundation Model Comparison

| Experiment | Test accuracy | Macro F1-score |
|---|---:|---:|
| Raw Pixels + KNN | 92.00% | 91.83% |
| Raw Pixels + Logistic Regression | 96.93% | 96.83% |
| ResNet18 | 99.73% | 99.72% |
| ResNet18 Linear Probing | 99.47% | 99.44% |
| ResNet18 Embeddings + KNN | Pending | Pending |
| DINOv2 Embeddings + KNN | Pending | Pending |
| ResNet18 Embeddings + Logistic Regression | Pending | Pending |
| DINOv2 Embeddings + Logistic Regression | Pending | Pending |

The next stage of this project will compare feature representations extracted from the trained ResNet18 model and a pretrained DINOv2 foundation model using the same KNN and logistic regression (linear probe) methodologies and dataset splits.

This comparison aims to evaluate the effectiveness of task-specific supervised representations against general-purpose foundation-model representations for plant classification.


