# BiCS-MVC

**Bidirectional Contrastive Learning with Semantic Consistency for Multi-View Clustering**

Official PyTorch implementation. This repository contains the complete training code, evaluation pipeline, and experiment scripts for the BiCS-MVC paper.

---

## Overview

Multi-view clustering partitions instances by integrating heterogeneous features from multiple views without label supervision. BiCS-MVC combines two complementary objectives:

| Component    | Role                                                                                    | Level                                  |
| ------------ | --------------------------------------------------------------------------------------- | -------------------------------------- |
| `L_bi-con` | Bidirectional contrastive loss — pulls positive pairs together, pushes negatives apart | Distribution-level (relative ordering) |
| `L_sem`    | Semantic consistency regularization — directly penalizes cross-view angular deviation  | Instance-level (absolute deviation)    |

**Key features:**

- **Simple architecture**: single-layer encoders + projectors (`Linear → BN → ReLU → L2-norm`)
- **Fixed hyperparameters** across all datasets
- **No autoencoder, no pseudo-labeling, no graph modules**
- **State-of-the-art** on 5 benchmark datasets

---

## Installation

```bash
git clone https://github.com/shen602/BiCS_MVC.git
cd BiCS_MVC

pip install torch numpy scipy scikit-learn
```

---

## Project Structure

```
BiCS_MVC/
├── README.md
├── __init__.py          # Module entry; exports all public APIs
├── config.py            # Hyperparameters, paths, device selection
├── dataset.py           # MultiViewDataset — loads .mat files
├── losses.py            # L_bi-con + L_sem
├── model.py             # BiCSMVC model
├── metrics.py           # ACC (Hungarian), NMI, ARI, F-score
├── trainer.py           # Training loop + K-Means evaluation
└── main.py              # CLI entry point
```

---

## Quick Start

```bash
# Train on all datasets
python -m BiCS_MVC.main

# Train on specific datasets
python -m BiCS_MVC.main NUSWIDE MNIST-USPS
```

Results are saved to `final_results/BiCS-MVC_results.json` with automatic resume support (completed datasets are skipped on re-run).

---

## Usage in Code

```python
from BiCS_MVC.dataset import MultiViewDataset
from BiCS_MVC.model import BiCSMVC
from BiCS_MVC.trainer import run_one

# Load data
ds = MultiViewDataset('NUSWIDE')   # 5 views, 5000 samples, 5 classes

# Train
result = run_one(ds)
print(f"ACC: {result['ACC']*100:.1f}%")
print(f"NMI: {result['NMI']*100:.1f}%")
```

---

## Datasets

Place `.mat` files in `data/` or `datasets/`:

| Dataset       | Samples | Views | Classes | Dims                  |
| ------------- | ------- | ----- | ------- | --------------------- |
| NUSWIDE       | 5,000   | 5     | 5       | 65, 226, 145, 74, 129 |
| MNIST-USPS    | 5,000   | 2     | 10      | 784, 784              |
| Fashion-MV    | 10,000  | 3     | 10      | 784 × 3              |
| HDIGIT        | 10,000  | 2     | 10      | 784, 256              |
| Digit-Product | 30,000  | 2     | 10      | 1024, 1024            |

Supports two `.mat` formats:

- `X1, X2, ..., Xn + Y` (flat arrays)
- `X` cell array + `gt` / `Y` (cell format)

---

## Results

Clustering ACC (%) on 5 benchmarks:

| Method             | NUSWIDE        | MNIST-USPS     | Fashion-MV     | HDIGIT         | Digit-Product  |
| ------------------ | -------------- | -------------- | -------------- | -------------- | -------------- |
| K-means            | 39.4           | 83.3           | 71.2           | 52.8           | 50.1           |
| CoMVC (2021)       | 41.7           | 98.7           | 85.7           | 98.7           | 71.8           |
| DSMVC (2022)       | 46.9           | 97.1           | 86.7           | 99.1           | 76.6           |
| GCFAgg (2023)      | 59.6           | 99.5           | 98.2           | 97.4           | 95.1           |
| SEM (2023)         | 60.4           | 90.3           | 99.0           | 98.6           | 98.8           |
| SCM (2024)         | 60.4           | 99.0           | 98.0           | 98.1           | 90.8           |
| DCMVC (2024)       | 52.2           | 98.9           | 97.2           | 99.3           | 98.7           |
| RMCNC (2024)       | 55.4           | 80.0           | 81.4           | 99.4           | 99.0           |
| COPER (2025)       | 36.7           | 73.0           | 57.8           | 74.1           | 56.5           |
| DMVC-CSG (2026)    | 49.4           | 94.4           | 83.6           | 90.7           | 94.7           |
| BMvC (2026)        | 55.5           | 86.5           | 74.7           | 98.8           | 97.8           |
| **BiCS-MVC** | **64.8** | **99.6** | **99.1** | **99.7** | **99.0** |

---

## Ablation Study

| Variant                      | NUSWIDE        | MNIST-USPS     | Fashion-MV     | HDIGIT         | Digit-Product  |
| ---------------------------- | -------------- | -------------- | -------------- | -------------- | -------------- |
| w/o both (MSE only)          | 52.5           | 84.7           | 49.4           | 86.4           | 44.4           |
| w/o L_sem (contrastive only) | 64.4           | 99.6           | 99.1           | 99.7           | 99.0           |
| w/o L_bi-con (semantic only) | 50.5           | 98.7           | 65.6           | 99.5           | 72.2           |
| **Full BiCS-MVC**      | **64.8** | **99.6** | **99.1** | **99.7** | **99.0** |

---

## Hyperparameters

| Parameter       | Value | Description                     |
| --------------- | ----- | ------------------------------- |
| `feature_dim` | 512   | Encoder output dimension        |
| `high_dim`    | 128   | Projector output dimension      |
| `τ`          | 0.5   | Contrastive temperature         |
| `λ_bi`       | 1.0   | Contrastive loss weight         |
| `λ_sem`      | 0.3   | Semantic consistency weight     |
| `lr`          | 1e-4  | AdamW learning rate             |
| `epochs`      | 50    | Training epochs                 |
| `batch_size`  | 64    | Mini-batch size                 |
| `n_runs`      | 10    | Independent runs (seeds 42–51) |

All hyperparameters are fixed across all datasets.

---
