# Credit Card Fraud Detection Project

## Final Year Major Project
Department: Artificial Intelligence and Data Science

## Architecture
- Stage 1: Autoencoder (unsupervised anomaly detection)
- Stage 2: Feature Fusion (30 original + 14 encoded + 1 error = 45 features)
- Stage 3: XGBoost Classifier
- Stage 4: SHAP Explainability

## Main Test Set Results (Held-Out 20% Test Set)
| Metric | Value |
|--------|-------|
| ROC-AUC | 0.9809 |
| PR-AUC | 0.8682 |
| Recall @ 1% FPR | 0.9082 (90.82%) |
| F1 (Fraud class) | 0.86 |
| Fraud Detection Rate | 86.7% (85/98 caught) |
| False Alarm Rate | 0.095% (54/56,864) |

## Autoencoder Performance
- Legitimate reconstruction error: 0.75
- Fraud reconstruction error: 26.08
- Separation factor: 35x

## Ablation Study
| Variant | ROC-AUC | PR-AUC | F1 |
|---------|---------|--------|-----|
| XGBoost Only (Raw Features) | 0.9798 | 0.8616 | 0.7288 |
| Autoencoder + XGBoost (Proposed) | 0.9799 | 0.8549 | 0.7034 |
| Autoencoder Features Only | 0.9752 | 0.8192 | 0.4350 |

## 5-Fold Cross-Validation (Leak-Free, SMOTE inside each fold)
| Fold | ROC-AUC | PR-AUC |
|------|---------|--------|
| 1 | 0.9936 | 0.8443 |
| 2 | 0.9702 | 0.8311 |
| 3 | 0.9736 | 0.8204 |
| 4 | 0.9873 | 0.8689 |
| 5 | 0.9833 | 0.8531 |
| **Mean ± Std** | **0.9816 ± 0.0087** | **0.8436 ± 0.0169** |

## SHAP Explainability
- Top predictors: V4, V14, AE_enc_12, V18, AE_enc_9
- Three autoencoder-derived features appear in the top 10: AE_enc_12 (rank 3), AE_enc_9 (rank 5), AE_reconstruction_error (rank 9)

## Files
- `Fraud_Detection_Project.ipynb` — Main notebook
- `Fraud_Detection_Project.html` — Frozen HTML snapshot
- `models/` — Evaluation plots and results
- `data/creditcard.csv` — Kaggle dataset (not included in repo due to size)

## How to Reproduce
1. Activate environment: `conda activate fraud_env`
2. Launch Jupyter: `jupyter notebook`
3. Open `Fraud_Detection_Project.ipynb`
4. Run all cells in order

## Environment
- Python 3.11
- TensorFlow 2.21
- XGBoost 3.2
- SHAP 0.51
