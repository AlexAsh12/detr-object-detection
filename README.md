<div align="center">

# DETR: End-to-End Object Detection with Transformers

**A hand-written PyTorch implementation of DETR, fine-tuned on PASCAL VOC2007.**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/dataset-PASCAL%20VOC2007-4C8BF5)
![Colab](https://img.shields.io/badge/Google-Colab%20T4-F9AB00?logo=googlecolab&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-submission-20BEFF?logo=kaggle&logoColor=white)

[Overview](#overview) · [Architecture](#architecture) · [Loss](#set-based-loss) · [Training](#training) · [Results](#results-and-lessons-learned) · [Report](Project_AI_DETR.pdf)

</div>

---

## Overview

[DETR](https://arxiv.org/abs/2005.12872) (Carion et al., 2020) treats object detection as a **direct set prediction problem**.
A Transformer decoder turns a fixed set of 100 learned *object queries* into 100 predictions in parallel, and a bipartite matching loss assigns each ground-truth object to exactly one prediction.
There are no anchor boxes and no non-maximum suppression.

In this project, every building block of DETR is written by hand in PyTorch and checked with unit tests:

| Module | What was implemented |
|---|---|
| Positional encoding | Sinusoidal 2D encoding, split between the y and x axes |
| Attention | Multi-head attention with key-padding masks |
| Encoder / decoder | 6 + 6 post-norm Transformer layers; positions added to queries and keys only |
| Prediction heads | Linear class head (20 classes + "no object") and 3-layer MLP box head |
| Matching | Hungarian matcher with `scipy.optimize.linear_sum_assignment` |
| Losses | Weighted cross-entropy, L1 and Generalized IoU box losses |

*Assignment 2 of CSE4007 Artificial Intelligence, Hanyang University (Seoul), 2026.*

## Architecture

```mermaid
flowchart LR
    I["Image"] --> B["ResNet-50<br>backbone"]
    B --> P["1x1 conv<br>2048 → 256"]
    P --> E["Transformer encoder<br>6 layers"]
    PE["2D sinusoidal<br>positional encoding"] --> E
    E -- "memory" --> D["Transformer decoder<br>6 layers"]
    Q["100 learned<br>object queries"] --> D
    D --> C["Class head<br>21 logits"]
    D --> BB["Box head (MLP)<br>cx, cy, w, h"]
```

| Hyperparameter | Value |
|---|---|
| Backbone | ResNet-50 (ImageNet pretrained) |
| Encoder / decoder layers | 6 / 6 |
| d<sub>model</sub> / heads / FFN dim | 256 / 8 / 2048 |
| Object queries | 100 |
| Dropout | 0.1 |
| Parameters | about 41 M |

## Set-based loss

**1. Hungarian matching.** For each image, find the assignment $\hat\sigma$ between the $M$ ground-truth objects and the $N = 100$ predictions that minimizes

$$\hat\sigma = \arg\min_{\sigma} \sum_{i=1}^{M} \Big[\lambda_{\text{cls}}\,\mathcal{L}_{\text{cls}}(i,\sigma(i)) + \lambda_{\text{L1}}\,\lVert b_i - \hat b_{\sigma(i)}\rVert_1 + \lambda_{\text{giou}}\,\mathcal{L}_{\text{giou}}(b_i, \hat b_{\sigma(i)})\Big]$$

with $\lambda_{\text{cls}} = 1$, $\lambda_{\text{L1}} = 5$, $\lambda_{\text{giou}} = 2$.

**2. Loss on the matched pairs.**
- **Classification**: cross-entropy over 21 classes. Unmatched queries are trained to predict "no object", with a weight of 0.1 to compensate for the imbalance (almost all of the 100 queries are background).
- **Boxes**: L1 distance on normalized $(c_x, c_y, w, h)$ plus the Generalized IoU loss

$$\text{GIoU}(A,B) = \text{IoU}(A,B) - \frac{|C \setminus (A \cup B)|}{|C|}$$

where $C$ is the smallest box enclosing $A$ and $B$.

Each module was verified with dedicated checks: output shapes, attention weights summing to 1, masked positions receiving zero weight, identity matching when predictions equal targets, zero box loss for perfect predictions, and negative GIoU for disjoint boxes.

## Training

| Setting | Value |
|---|---|
| Dataset | PASCAL VOC2007 trainval (5 011 images, 20 classes) |
| Initialization | Weights of the public `facebook/detr-resnet-50` checkpoint, except the class head (new 21-way head for VOC) |
| Input size | Shortest edge 320, longest edge 512 (instead of 800 × 1333, which runs out of memory on a T4) |
| Optimizer | Adam, learning rate 1 × 10⁻⁵ |
| Batch size / epochs | 2 / 20 (about 70 000 iterations) |
| Hardware | Google Colab, Tesla T4 (16 GB), checkpoints saved to Google Drive between sessions |

<p align="center">
  <img src="assets/loss_curve.png" width="620" alt="Training loss over about 70,000 iterations"><br>
  <sub>Total training loss: a fast drop during the first few thousand iterations, then a slow, noisy decrease (batch size 2).</sub>
</p>

## Results and lessons learned

<table>
  <tr>
    <td width="50%" align="center"><img src="assets/ground_truth.png" alt="Ground truth: one train"></td>
    <td width="50%" align="center"><img src="assets/prediction_low_threshold.png" alt="Predictions with a very low confidence threshold: many overlapping person boxes"></td>
  </tr>
  <tr>
    <td align="center"><sub>Ground truth</sub></td>
    <td align="center"><sub>Raw predictions with a confidence threshold of 0.01</sub></td>
  </tr>
</table>

The pipeline runs end to end: training, inference on the VOC2007 test set, mAP evaluation and generation of the Kaggle submission file.
The detection quality, however, stayed low: the test mAP recorded in the notebook is **0.004**.

The example above shows the main symptom. DETR always outputs 100 predictions, and with a confidence threshold of 0.01 almost all of them are drawn, as overlapping low-confidence "person" boxes instead of the single train.
Main takeaways:

- **Thresholding matters**: DETR has no NMS, so the confidence threshold alone decides which of the 100 queries become detections. Too high a threshold gives no detections (mAP = 0); too low gives clutter like above.
- **Memory**: attention over the image features scales as O(S²) with the number of feature-map positions S, so the 800 × 1333 resolution of the paper does not fit on a T4; inputs had to be reduced to 320 × 512.
- **Training budget**: DETR is known to converge slowly (the paper trains for 300 to 500 epochs on COCO). 20 epochs with batch size 2 at reduced resolution is a very small budget.
- **Possible next steps**: the options studied in the report are data augmentation (scale jitter, flips), auxiliary decoding losses at every decoder layer, a lower learning rate for the backbone than for the Transformer, a warm-up and cosine learning-rate schedule, and mixed precision.

## Repository structure

| File | Content |
|---|---|
| [`assignment2_DETR.ipynb`](assignment2_DETR.ipynb) | Main notebook: data pipeline, model, losses, training, evaluation, Kaggle submission |
| [`assignment2_detr.py`](assignment2_detr.py) | Python export of the notebook |
| [`Project_AI_DETR.pdf`](Project_AI_DETR.pdf) | Report: derivations, implementation and verification of each module |
| [`assets/`](assets) | Figures used in this README |

## Running the notebook

1. Open `assignment2_DETR.ipynb` in Google Colab with a **T4 GPU** runtime.
2. Mount Google Drive: checkpoints are saved there after every epoch so training can resume across sessions.
3. Run the cells in order. The notebook fetches VOC2007 and the `facebook/detr-resnet-50` weights.
4. Main settings: `NUM_QUERIES`, `D_MODEL`, `SHORTEST_EDGE` / `LONGEST_EDGE`, `CONF_THRESHOLD`, `IOU_THRESHOLD`.
5. Checkpoints are dictionaries: load the weights with `model.load_state_dict(checkpoint['model_state_dict'])`.
6. After an out-of-memory error, restart the Colab runtime to free GPU memory.

## Reference

Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., Zagoruyko, S. (2020).
*End-to-End Object Detection with Transformers.* ECCV 2020. [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)

---

<div align="center">
<sub>Alexandre Folleas · CSE4007 Artificial Intelligence · Hanyang University · 2026</sub>
</div>
