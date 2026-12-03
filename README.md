# Few-Shot Out-of-Distribution Species Detection for Rainforest

**CLIP ViT-B/32 + Prototypical Networks for few-shot tree-species classification and out-of-distribution (OOD) canopy detection on 8-band UAV imagery.**

Implementation accompanying the NTU URECA research paper *"Prototypical-Network-Based Out-of-Distribution Species Detection for Rainforest"* (Forest Recovery Digital Companion, supervised by Dr. Ji-Jon Sit).

<p align="center">
  <img src="docs/figures/classifier_pipeline.png" width="820" alt="CLIP ViT + Prototypical Network OOD classifier architecture" />
</p>
<p align="center"><em>Figure 1. End-to-end few-shot OOD classification pipeline: augmented canopy crops are encoded via CLIP ViT-B/32 into class prototypes, and query crops are separated into ID vs. OOD using a calibrated cosine-similarity threshold.</em></p>

---

## Problem & Dataset

Tropical forest monitoring requires recognizing known tree species from only a handful of labeled canopy crops while reliably flagging unfamiliar (OOD) canopies—without an exhaustive catalog of unknown species.

<p align="center">
  <img src="docs/figures/uav_study_sites.png" width="600" alt="Top-down UAV canopy mosaics of Chestnut and Casuarina Nature Parks in Singapore" />
</p>
<p align="center"><em>Figure 2. Top-down 8-band multispectral UAV mosaics from Chestnut Nature Park and Casuarina Nature Park, Singapore. Wideband red, wideband green, and red-edge bands (channels 0, 1, 7) are composed into 224 × 224 pseudo-RGB crops for CLIP encoding.</em></p>

---

## Method

1. **Few-Shot Species Prototypes** — Encode 224 × 224 pseudo-RGB canopy crops with pretrained **CLIP ViT-B/32** and average augmented support embeddings per known species to form class prototypes.
2. **ROC Threshold Calibration** — Score each query by maximum cosine similarity to known prototypes and select the ID/OOD decision boundary by maximizing **Youden's *J*** (`TPR − FPR`).
3. **Sampled-Mean Multi-View Scoring** — Reduce single-crop variance by averaging pairwise similarities across multiple augmented views of the query and support canopies.
4. **Learned Ensemble Weighting** — Combine similarity distribution statistics (direct, mean, max, min, std, median, quartiles, IQR) through a lightweight learned weighting head trained to separate ID/OOD means while penalizing distribution overlap.

<p align="center">
  <img src="docs/figures/sampled_mean_pipeline.png" width="760" alt="Sampled-mean multi-view similarity scoring pipeline" />
</p>
<p align="center"><em>Figure 3. Multi-view sampled-mean similarity scoring: pairwise cosine similarities across augmented canopy crops are aggregated to improve robustness against viewpoint and illumination variation.</em></p>

---

## Key Results

- **84% OOD Accuracy** (up from 66% initial prototype baseline; **ROC AUC = 0.9271**) on 8-band Singapore rainforest UAV imagery (152 canopy polygons across 19 species at Chestnut & Casuarina Nature Parks) using multi-view scoring and Wasserstein-regularized 9-statistic ensembling.
- **ImageNet-1K Overlap Reduction**:
  - Sampled-mean scoring reduced ID/OOD score overlap by **6–11%** over direct CLIP similarity.
  - Learned ensemble weighting achieved a further **5–20%** reduction over sampled-mean scoring.

<p align="center">
  <img src="docs/figures/overlap_ensemble_summary.png" width="860" alt="ID/OOD overlap comparison across four evaluation splits and learned Wasserstein 9-statistic ensemble weights" />
</p>
<p align="center"><em>Figure 4. Left: ID/OOD distribution overlap area (lower is better) across four archived evaluation splits comparing Direct CLIP, Multi-View Sampled-Mean, and the Wasserstein 9-Statistic Ensemble. Right: Learned secondary feature weights complementing the primary Direct CLIP anchor (+0.8348), reinforcing central/upper quantiles while penalizing multi-view spread (std, IQR).</em></p>

### ID / OOD Overlap Area Comparison (Lower is Better)

| Evaluation Split | Direct CLIP ViT-B/32 | Sampled-Mean (Multi-View) | Wasserstein 9-Stat Ensemble | Note |
| :--- | :---: | :---: | :---: | :--- |
| **Split 1 (Paper Fig. 7)** | 0.2382 | 0.2964 | **0.2355** | −20.5% vs. Sampled-Mean; lowest overlap |
| **Split 2 (Archived 02)** | 0.1496 | 0.1856 | **0.1385** | −25.4% vs. Sampled-Mean; −7.4% vs. Direct |
| **Split 3 (Hard Draw)** | **0.3047** | 0.3324 | **0.3047** | Avoids Sampled-Mean degradation |
| **Split 4 (Archived 04)** | **0.2271** | 0.2410 | 0.2410 | Tight split near Direct ceiling |

<p align="center">
  <img src="docs/figures/id_ood_distributions.png" width="840" alt="ID vs OOD similarity score distributions comparing Direct CLIP, Sampled Mean, and Ensemble methods" />
</p>
<p align="center"><em>Figure 5. Native ID vs. OOD similarity score histograms across Direct CLIP, Sampled-Mean, and Learned Ensemble scoring.</em></p>

<p align="center">
  <img src="docs/figures/threshold_roc.png" width="520" alt="ROC curve for calibrated OOD threshold (AUC = 0.9271)" />
</p>
<p align="center"><em>Figure 6. Calibrated OOD detection ROC curve (AUC = 0.9271) used for Youden's J threshold selection.</em></p>

### Baseline Threshold Calibration Metrics

| Threshold | Accuracy | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: |
| **0.551** | **0.702** | **0.917** | 0.714 | **0.802** |
| 0.615 | 0.680 | 0.756 | **0.767** | 0.761 |
| 0.591 | 0.651 | 0.744 | 0.737 | 0.740 |
| 0.576 | 0.685 | 0.801 | 0.590 | 0.679 |

---

## Repository Contents

| File | Description |
| :--- | :--- |
| `Prototypical_FS_OOD.py` | Main CLIP ViT + Prototypical Network few-shot OOD detection pipeline (direct, sampled-mean, and ensemble paths) |
| `Overlap_reduction.ipynb` | Experiments analyzing similarity-score overlap reduction with sampled-mean and learned ensemble weighting |
| `docs/figures/` | Pipeline diagrams, UAV study-site mosaics, score-distribution histograms, and ROC curve |
