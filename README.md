# Explainable-SelfAttention-Lung-Disease

# Explainable Deep Learning for Lung Disease Prediction Using Self-Attention and DenseNet-169

**Authors:** Jean Aime Ishimwe, Ntivuguruzwa Jean De La Croix, Nyesheja Muhire Enan, Tohari Ahmad

## Overview
This repository contains the PyTorch implementation, training pipeline, and interactive diagnostic web application for our IEEE conference paper on explainable lung disease classification from chest radiographs (CXRs).

### Key Architecture & Features
- **Backbone:** Pretrained DenseNet-169 (`1664` feature channels)
- **Attention Module:** $1 \times 1$ Convolutional Query-Key-Value (QKV) Self-Attention
- **Two-Stage Explainable AI (XAI):**
  1. *Intrinsic Layer-Wise Analysis:* Channel-wise attention weight ranking
  2. *Post-Hoc Visual Explanation:* Gradient-weighted Class Activation Mapping (Grad-CAM)
- **Interactive Portal:** Role-authenticated Gradio diagnostic web dashboard (`app.py`)

## Experimental Results (COVID-19 Radiography Database — 21,165 Scans)

| Metric | Score |
| :--- | :--- |
| **Test Accuracy** | **94.85%** |
| **Macro Recall** | **94.64%** |
| **Macro Precision** | **95.82%** |
| **Macro F1-Score** | **95.16%** |
| **AUROC** | **99.36%** |
| **Avg Inference Latency** | **5.16 ms / image** |

## Repository Structure
- `Explainable_Lung_Disease_System.ipynb` — Complete Google Colab training, evaluation, and XAI notebook
- `app.py` — Standalone Gradio web dashboard with clinician/examiner authentication
- `training_curves.png` — Training and validation loss/accuracy convergence
- `confusion_matrix.png` — Unseen test-set confusion matrix (2,117 radiographs)
- `xai_explanation.png` — Side-by-side Grad-CAM localization and top-5 channel weights
