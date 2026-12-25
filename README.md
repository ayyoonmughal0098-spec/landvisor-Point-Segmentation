# Landvisor: Point-Supervised Remote Sensing Image Segmentation

**Author:** Ayyoon Mumtaz

## Overview
Labeling every pixel in satellite and aerial imagery is expensive and time-consuming. In this project, instead of training on dense pixel-level segmentation masks, the model is trained using only sparse point annotations.

To handle unlabeled pixels during training, I implemented the Partial Focal Cross-Entropy (`pfCE`) loss function in PyTorch and trained an ImageNet pre-trained **MobileNetV2-UNet** model on the **LoveDA** (Urban and Rural) remote sensing benchmark dataset.

## Technical Report & Key Results
- **Full Technical Report:** [View Technical Report (PDF)](./Landvisor_Project_Report.pdf)
- **Point Density Scaling:** Increasing labeled point density from 0.1% to 1.0% and 10.0% improved validation mIoU from **0.1002** to **0.1457** and **0.1823** (evaluated on full dense ground-truth masks).
- **Test-Time Augmentation (TTA):** Multi-view TTA (original + horizontal/vertical flips) boosted peak validation mIoU to **0.1891** at 10.0% point supervision.

### Validation mIoU Curves
![Validation mIoU Curves](./outputs/figures/02_experiment_curves.png)

### Qualitative Segmentation Predictions
![Qualitative Predictions](./outputs/figures/03_qualitative_predictions.png)

## Project Structure
    landvisor-point-segmentation/
    ├── configs/
    │   └── config.yaml
    ├── data/
    │   └── raw/
    │       ├── train/
    │       └── val/
    ├── src/
    │   ├── __init__.py
    │   ├── data_audit.py
    │   ├── dataset.py
    │   ├── losses.py
    │   ├── metrics.py
    │   └── train_experiments.py
    ├── outputs/
    │   ├── figures/
    │   └── logs/
    ├── Landvisor_Project_Report.pdf
    ├── requirements.txt
    └── README.md

## Setup and Installation
1. Create and activate a virtual environment:
    python -m venv .venv
    .venv\Scripts\activate

2. Install the required libraries:
    pip install -r requirements.txt

## How to Run
1. Place the LoveDA `Urban` and `Rural` folders inside `data/raw/train/` and `data/raw/val/`.
2. Verify dataset files and class labels:
    python -m src.data_audit

3. Run training and evaluation experiments:
    python -m src.train_experiments

## Experiments Included
- **Point Sampling Density Comparison:** Evaluated training with 0.1%, 1.0%, and 10.0% labeled pixels against full ground-truth masks using mIoU and pixel accuracy.
- **Loss Function Ablation:** Compared standard Partial Cross-Entropy (`gamma = 0.0`) with Partial Focal Cross-Entropy (`gamma = 2.0`) at 1.0% point density.
- **Test-Time Augmentation (TTA):** Averaged softmax predictions across original and flipped images during evaluation to improve segmentation accuracy.

## Hardware & Efficiency Considerations
To ensure reproducible execution and low memory overhead on standard CPU hardware (Intel Core i5, 8GB RAM), a lightweight ImageNet-pretrained MobileNetV2-UNet architecture was selected with an input resolution of 128x128 and a batch size of 4. A balanced subset of 160 training tiles and 40 validation tiles was sampled across both Urban and Rural domains of the LoveDA dataset for controlled experimental benchmarking.
