# Cotton vs. Palmer Weed — Processed Dataset

## Overview

This dataset was prepared for the UIUC CS 441 Applied Machine Learning group project on binary plant classification. The objective is to distinguish cotton from Palmer weed and evaluate the performance of supervised deep learning, traditional K-nearest neighbors (KNN), and foundation-model feature representations.

The dataset contains 4,286 individual plant images in PNG format, organized into two classes:

- **Cotton:** 1,727 images
- **Palmer:** 2,559 images

## Dataset Distribution

| Split | Cotton | Palmer | Total | Percentage |
|---|---:|---:|---:|---:|
| Training | 1,127 | 1,658 | 2,785 | 64.98% |
| Validation | 300 | 451 | 751 | 17.52% |
| Testing | 300 | 450 | 750 | 17.50% |
| **Total** | **1,727** | **2,559** | **4,286** | **100%** |

## Dataset Characteristics

- **Task:** Binary image classification
- **Number of classes:** 2
- **Total images:** 4,286
- **Image format:** PNG
- **Image resolution:** Variable
- **Class distribution:** Approximately 40.3% cotton and 59.7% Palmer

## Directory Structure

```text
processed_dataset_AML/
├── README.md
├── train/
│   ├── cotton/
│   └── palmer/
├── valid/
│   ├── cotton/
│   └── palmer/
└── test/
    ├── cotton/
    └── palmer/
```

## Dataset Usage

- **Training set:** Used to train supervised models and fit KNN classifiers.
- **Validation set:** Used for hyperparameter tuning and model selection.
- **Testing set:** Reserved for final model evaluation.

All models use the same dataset splits to ensure consistent performance comparison.