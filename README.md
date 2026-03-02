# Fashion-MNIST Classification with Deep Learning

**Author:** Faisal Almutlaq  
**Course:** AI 100 — Midterm Project  
**Date:** March 2026

## Overview

This project explores deep learning approaches to image classification using the Fashion-MNIST dataset. Three models of increasing complexity are trained and compared: a fully connected MLP baseline, a simple CNN, and an improved CNN with Batch Normalization and Dropout.

## Repository Contents

| File | Description |
|------|-------------|
| `fashion_cnn.py` | Main training and evaluation script |
| `report.pdf` | Full project report with results and analysis |
| `requirements.txt` | Python dependencies |

## Dataset

Fashion-MNIST consists of 70,000 grayscale images (28x28 pixels) across 10 clothing categories: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, and Ankle boot. The dataset is split into 60,000 training and 10,000 test images.

## Models

1. **MLP Baseline** — Two hidden layers (256, 128 units) with ReLU activation  
2. **Simple CNN** — Two convolutional layers (32, 64 filters) with max pooling  
3. **Improved CNN** — Four convolutional layers with Batch Normalization, Dropout, and a larger classifier head  

## Quick Start

```bash
pip install -r requirements.txt
python fashion_cnn.py
```

The script will automatically download the Fashion-MNIST dataset and train all three models. Results including accuracy curves, confusion matrices, and sample predictions are saved to the `figures/` directory.

## Results

| Model | Test Accuracy |
|-------|--------------|
| MLP Baseline | 88.5% |
| Simple CNN | 91.3% |
| Improved CNN | 92.7% |

## Requirements

- Python 3.8+
- PyTorch 1.12+
- torchvision
- matplotlib
- numpy
- scikit-learn
