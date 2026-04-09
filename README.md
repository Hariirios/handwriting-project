# Handwriting Classification

A deep learning project that classifies handwritten samples by writer using a CNN trained on image patches.

## Overview

The model extracts fixed-size patches from grayscale handwriting images and uses a CNN to identify which writer produced the sample. It supports multi-class classification with confidence scores.

## Project Structure

```
├── train.py                  # Model training and evaluation
├── run.py                    # Inference on test images
├── model.keras               # Trained model
├── classes.npy               # Saved class/writer IDs
├── result.csv                # Inference output
└── deep-learning-project.ipynb  # Notebook version
```

## Model Architecture

- 3x Conv2D blocks (32 → 64 → 128 filters) with ReLU + MaxPooling
- GlobalAveragePooling2D
- Dense(128) + Dropout(0.3)
- Softmax output layer

Input: 112×112 grayscale patches

## Setup

```bash
pip install tensorflow opencv-python scikit-learn pandas numpy
```

## Usage

**Training**

Place training images in a `train/` folder. Images should be named with the writer ID as a prefix (e.g. `12_sample1.png`).

```bash
python train.py
```

Outputs `model.keras` and `classes.npy`.

**Inference**

Place test images in a `test/` folder, then run:

```bash
python run.py
```

Outputs predictions to `result.csv` with columns: `filename`, `predicted_label`, `predicted_confidence`, `actual_label`.

## Training Config

| Parameter  | Value |
|------------|-------|
| Patch size | 112   |
| Stride     | 70    |
| Epochs     | 30    |
| Batch size | 64    |
| Val split  | 20%   |

## Metrics

Training reports: Accuracy, Confusion Matrix, Classification Report, and AUC (One-vs-Rest).
