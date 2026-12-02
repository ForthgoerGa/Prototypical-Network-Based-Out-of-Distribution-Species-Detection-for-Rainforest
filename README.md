# Few-Shot Out-of-Distribution Species Detection for Rainforest

Implementation of the **NTU URECA** undergraduate research paper *"Prototypical-Network-Based Out-of-Distribution Species Detection for Rainforest"* (Forest Recovery Digital Companion, supervised by Dr. Ji-Jon Sit).

## Overview

Tropical forest monitoring requires identifying known tree species from limited labeled UAV canopy crops while reliably flagging unfamiliar (out-of-distribution, OOD) canopies without an exhaustive catalog of unknown species. This repository implements a **CLIP ViT-B/32 + Prototypical Networks** pipeline for few-shot canopy classification and OOD detection on 8-band multispectral UAV imagery collected from **Chestnut Nature Park** and **Casuarina Nature Park** in Singapore.

To mitigate similarity-score overlap between in-distribution (ID) and OOD canopies, the framework introduces **multi-view sampled-mean scoring** and **learned ensemble weighting** over similarity distribution statistics.

## Method

1. **Few-Shot Species Prototypes**: Map 224 × 224 pseudo-RGB canopy crops (wideband red, wideband green, and red-edge bands) through a pretrained CLIP ViT-B/32 encoder and average support embeddings per species.
2. **ROC Threshold Calibration**: Compute maximum cosine similarity to known species prototypes and calibrate the ID/OOD cutoff via Youden's *J* (`TPR − FPR`).
3. **Sampled-Mean Multi-View Scoring**: Aggregate cosine similarities across original and augmented canopy views to reduce single-crop variance.
4. **Learned Ensemble Weighting**: Combine similarity statistics (direct, mean, max, min, std, median, quartiles, IQR) with a learned weighting network trained to separate ID/OOD distributions while penalizing overlap.

## Key Results

- **84% OOD Accuracy (+20%)** on rainforest UAV canopy imagery with sampled-mean and ensemble weighting (ROC AUC **0.9271** on calibrated threshold evaluation).
- **ImageNet-1K Overlap Reduction**:
  - Sampled-mean scoring reduced ID/OOD score distribution overlap by **6–11%** over direct cosine similarity.
  - Learned ensemble weighting achieved a further **5–20%** overlap reduction over sampled-mean scoring.

| Calibration Threshold | Accuracy | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: |
| 0.551 | 0.702 | 0.917 | 0.714 | 0.802 |
| 0.615 | 0.680 | 0.756 | 0.767 | 0.761 |
| 0.591 | 0.651 | 0.744 | 0.737 | 0.740 |
| 0.576 | 0.685 | 0.801 | 0.590 | 0.679 |

## Repository Contents

- `Prototypical_FS_OOD.py` — Main CLIP ViT + Prototypical Network few-shot OOD detection pipeline (direct, sampled-mean, and ensemble paths).
- `Overlap_reduction.ipynb` — Experiments evaluating sampled-mean and learned ensemble weighting for similarity-score overlap reduction.
