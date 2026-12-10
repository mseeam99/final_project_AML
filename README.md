# Cotton vs. Palmer Weed — Trained Models and Results

**Course:** CS 441 — Applied Machine Learning, University of Illinois Urbana-Champaign

## Overview

This experiment compares supervised deep learning (ResNet18) with two traditional classifiers using raw image pixels: K-Nearest Neighbors (KNN) and logistic regression. It also evaluates linear probes, which fit logistic regression on frozen ResNet18 embeddings. All models classify individual plant images as Cotton or Palmer weed using identical training, validation, and testing splits.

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
| Raw Pixels + KNN | `knn_pixels.joblib` | Fitted scikit-learn classifier storing labeled training features |
| Raw Pixels + Logistic Regression | `logreg_pixels.joblib` | Fitted scikit-learn pipeline (standard scaler + logistic regression) |
| ImageNet ResNet18 + Linear Probe | `logreg_resnet_imagenet.joblib` | Fitted scikit-learn pipeline on frozen ImageNet-pretrained embeddings |
| Fine-tuned ResNet18 + Linear Probe | `logreg_resnet.joblib` | Fitted scikit-learn pipeline on frozen embeddings from `resnet18_best.pth` |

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
├── knn.py
├── logistic_regression.py
├── check_data_leakage.py
├── resnet18_best.pth
├── knn_pixels.joblib
├── logreg_pixels.joblib
├── logreg_resnet_imagenet.joblib
├── logreg_resnet.joblib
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

## Experiment 2 — Traditional KNN (Raw Pixels)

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

## Experiment 3 — Logistic Regression (Raw Pixels)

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

## Experiment 4 — Linear Probe (Frozen ResNet18 Embeddings)

The final classification layer of ResNet18 is removed and the remaining network is frozen. Each image is padded to a square, resized to 224 × 224, and converted to a 512-dimensional embedding. Standardized, L2-regularized logistic regression is then fit on the training embeddings, following the same procedure as Experiment 3. Two backbones are compared:

- **ImageNet:** pretrained weights that were never trained on this dataset. This measures how well general-purpose features separate the two classes.
- **Fine-tuned:** the `resnet18_best.pth` checkpoint from Experiment 1. Its features were already trained on this task with the same training labels, so this is not an independent test of the representation.

### Hyperparameter Selection

| C | ImageNet: validation accuracy | ImageNet: validation macro F1 | Fine-tuned: validation accuracy | Fine-tuned: validation macro F1 |
|---:|---:|---:|---:|---:|
| 1e-6 | 0.6005 | 0.3752 | 0.9534 | 0.9503 |
| 1e-5 | 0.6565 | 0.5156 | **1.0000** | **1.0000** |
| 1e-4 | 0.9627 | 0.9608 | 1.0000 | 1.0000 |
| 1e-3 | 0.9947 | 0.9944 | 1.0000 | 1.0000 |
| 1e-2 | 0.9987 | 0.9986 | 1.0000 | 1.0000 |
| 1e-1 | **1.0000** | **1.0000** | 1.0000 | 1.0000 |
| 1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

**Selected C: 1e-1 (ImageNet), 1e-5 (fine-tuned).** Ties are resolved in favor of the smallest C (strongest regularization).

### Test Classification Report — ImageNet Backbone

| Class / Average | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cotton | 0.9966 | 0.9867 | 0.9916 | 300 |
| Palmer | 0.9912 | 0.9978 | 0.9945 | 450 |
| Macro average | 0.9939 | 0.9922 | 0.9930 | 750 |
| Weighted average | 0.9934 | 0.9933 | 0.9933 | 750 |

**Test accuracy: 99.33% (745/750)**

| Actual / Predicted | Cotton | Palmer |
|---|---:|---:|
| Cotton | 296 | 4 |
| Palmer | 1 | 449 |

### Test Classification Report — Fine-tuned Backbone

| Class / Average | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cotton | 1.0000 | 0.9933 | 0.9967 | 300 |
| Palmer | 0.9956 | 1.0000 | 0.9978 | 450 |
| Macro average | 0.9978 | 0.9967 | 0.9972 | 750 |
| Weighted average | 0.9973 | 0.9973 | 0.9973 | 750 |

**Test accuracy: 99.73% (748/750)**

| Actual / Predicted | Cotton | Palmer |
|---|---:|---:|
| Cotton | 298 | 2 |
| Palmer | 0 | 450 |

The ImageNet probe makes 5 errors without any backbone training, compared with 2 for the fine-tuned network. A three-image difference on 750 test images is too small to establish that fine-tuning is better. The fine-tuned probe has the same confusion matrix as the end-to-end ResNet18.

## Model Performance Comparison

| Metric | Raw Pixels + KNN | Raw Pixels + Logistic Regression | ImageNet ResNet18 + Linear Probe | Fine-tuned ResNet18 + Linear Probe | ResNet18 |
|---|---:|---:|---:|---:|---:|
| Validation accuracy | 87.88% | 97.60% | **100.00%** | **100.00%** | **100.00%** |
| Test accuracy | 92.00% | 96.93% | 99.33% | **99.73%** | **99.73%** |
| Macro precision | 91.44% | 96.55% | 99.39% | **99.78%** | **99.78%** |
| Macro recall | 92.83% | 97.17% | 99.22% | **99.67%** | **99.67%** |
| Macro F1-score | 91.83% | 96.83% | 99.30% | **99.72%** | **99.72%** |
| Correct predictions | 690 | 727 | 745 | **748** | **748** |
| Incorrect predictions | 60 | 23 | 5 | **2** | **2** |
| Total test samples | 750 | 750 | 750 | 750 | 750 |

ResNet18 and both linear probes outperformed the raw-pixel classifiers across all reported evaluation metrics. With the classifier type held fixed, replacing raw pixels with frozen ImageNet embeddings reduced logistic regression errors from 23 to 5. Among the raw-pixel methods, logistic regression outperformed KNN, improving test accuracy by 4.93 percentage points and reducing classification errors from 60 to 23.

## Reproducing the Experiments

Navigate to the project directory and activate the virtual environment:

```bash
cd final_project_AML
source .venv/bin/activate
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

### Train and Evaluate Linear Probes

```bash
python logistic_regression.py --features resnet_imagenet
python logistic_regression.py --features resnet
```

Saved models:

```text
logreg_resnet_imagenet.joblib
logreg_resnet.joblib
```

The first command downloads the ImageNet weights on its first run. The second requires `resnet18_best.pth`, which is stored in Git LFS (`git lfs pull --include resnet18_best.pth`). The script also accepts `--features dinov2`.

## Evaluation Methodology

- All models use identical training, validation, and testing datasets.
- ResNet18 learns model parameters exclusively from the training dataset.
- KNN fits its classifier using labeled training feature vectors.
- Logistic regression fits its feature scaler and weights exclusively on the training dataset.
- Linear probes keep the ResNet18 backbone frozen; only the scaler and logistic regression are fit.
- Validation data is used for checkpoint selection and hyperparameter tuning.
- Test data is reserved for final performance evaluation.
- Evaluation metrics include accuracy, precision, recall, F1-score, and confusion matrices.

## Limitations

- The KNN experiment produced numerical matrix multiplication warnings. Although execution completed successfully, numerical correctness should be verified.
- Based on filenames, no source photo appears in more than one split, and no photo group (e.g. `13-CH`) in the training set appears in validation or test. Two cotton groups (`13-CH` and `15-CH`) are shared between validation and test, with different photos in each.
- Filenames cannot confirm that different photo groups contain different physical plants, so plant-level independence across splits is still unverified.
- Validation scores are saturated at 100% for several values of C in the linear probes, so validation data cannot distinguish between those settings.
- The reported performance reflects controlled greenhouse conditions and does not establish generalization to real-world agricultural environments.

## Future Experiments — Foundation Model Comparison

| Experiment | Test accuracy | Macro F1-score |
|---|---:|---:|
| Raw Pixels + KNN | 92.00% | 91.83% |
| Raw Pixels + Logistic Regression | 96.93% | 96.83% |
| ResNet18 | 99.73% | 99.72% |
| ImageNet ResNet18 Embeddings + Logistic Regression | 99.33% | 99.30% |
| Fine-tuned ResNet18 Embeddings + Logistic Regression | 99.73% | 99.72% |
| ResNet18 Embeddings + KNN | Pending | Pending |
| DINOv2 Embeddings + KNN | Pending | Pending |
| DINOv2 Embeddings + Logistic Regression | Pending | Pending |

The ResNet18 linear probes are complete (Experiment 4). The next stage of this project will add KNN on ResNet18 embeddings, and KNN and a linear probe on embeddings from a pretrained DINOv2 foundation model, using the same dataset splits.

This comparison aims to evaluate the effectiveness of task-specific supervised representations against general-purpose foundation-model representations for plant classification.


