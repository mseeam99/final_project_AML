# Cotton vs. Palmer Weed — Trained Models and Results

**Course:** CS 441 — Applied Machine Learning, University of Illinois Urbana-Champaign

## Overview

This experiment compares supervised deep learning (ResNet18) with a traditional K-Nearest Neighbors (KNN) classifier using raw image pixels. Both models classify individual plant images as Cotton or Palmer weed using identical training, validation, and testing splits.

## Dataset

The dataset consists of 4,286 individual plant images belonging to two classes: Cotton and Palmer weed.

| Split | Cotton | Palmer | Total |
|---|---:|---:|---:|
| Training | 1,127 | 1,658 | 2,785 |
| Validation | 300 | 451 | 751 |
| Testing | 300 | 450 | 750 |
| **Total** | **1,727** | **2,559** | **4,286** |

Training data is used to fit the models, validation data is used for model selection and hyperparameter tuning, and test data is reserved for final evaluation. Both models are evaluated on the same 750 test images.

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
├── check_data_leakage.py
├── resnet18_best.pth
├── knn_pixels.joblib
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

## Model Performance Comparison

| Metric | Raw Pixels + KNN | ResNet18 |
|---|---:|---:|
| Validation accuracy | 87.88% | **100.00%** |
| Test accuracy | 92.00% | **99.73%** |
| Macro precision | 91.44% | **99.78%** |
| Macro recall | 92.83% | **99.67%** |
| Macro F1-score | 91.83% | **99.72%** |
| Correct predictions | 690 | **748** |
| Incorrect predictions | 60 | **2** |
| Total test samples | 750 | 750 |

ResNet18 outperformed traditional KNN across all reported evaluation metrics, improving test accuracy by 7.73 percentage points and reducing classification errors by 96.67% on the existing test split.

## Reproducing the Experiments

Navigate to the project directory and activate the virtual environment:

```bash
cd final_project_AML
source .venv/bin/activate
```

Install the required dependencies:

```bash
pip install torch torchvision scikit-learn numpy pillow joblib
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

## Evaluation Methodology

- Both models use identical training, validation, and testing datasets.
- ResNet18 learns model parameters exclusively from the training dataset.
- KNN fits its classifier using labeled training feature vectors.
- Validation data is used for checkpoint selection and hyperparameter tuning.
- Test data is reserved for final performance evaluation.
- Evaluation metrics include accuracy, precision, recall, F1-score, and confusion matrices.

## Limitations

- The KNN experiment produced numerical matrix multiplication warnings. Although execution completed successfully, numerical correctness should be verified.
- The independence of physical plants and pots across dataset splits has not yet been verified.
- The reported performance reflects controlled greenhouse conditions and does not establish generalization to real-world agricultural environments.

## Future Experiments — Foundation Model Comparison

| Experiment | Test accuracy | Macro F1-score |
|---|---:|---:|
| Raw Pixels + KNN | 92.00% | 91.83% |
| ResNet18 | 99.73% | 99.72% |
| ResNet18 Embeddings + KNN | Pending | Pending |
| DINOv2 Embeddings + KNN | Pending | Pending |

The next stage of this project will compare feature representations extracted from the trained ResNet18 model and a pretrained DINOv2 foundation model using the same KNN classification methodology and dataset splits.

This comparison aims to evaluate the effectiveness of task-specific supervised representations against general-purpose foundation-model representations for plant classification.


