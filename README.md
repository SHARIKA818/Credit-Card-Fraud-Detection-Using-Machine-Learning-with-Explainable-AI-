# Credit Card Fraud Detection Project

## Final Year Major Project
Department: Artificial Intelligence and Data Science

## Architecture
- Stage 1: Autoencoder (unsupervised anomaly detection)
- Stage 2: Feature Fusion (30 original + 14 encoded + 1 error = 45 features)
- Stage 3: XGBoost Classifier
- Stage 4: SHAP Explainability

## Results
| Metric | Value |
|--------|-------|
| ROC-AUC | 0.9809 |
| PR-AUC | 0.8684 |
| Recall @ 1% FPR | 90.82% |
| Fraud Detection Rate | 86.7% (85/98 caught) |
| False Alarm Rate | 0.095% (54/56864) |

## Autoencoder Performance
- Legitimate reconstruction error: 0.7536
- Fraud reconstruction error: 26.0763
- Separation factor: 35x

## Ablation Study
| Variant | ROC-AUC | PR-AUC |
|---------|---------|--------|
| V1: Baseline | 0.9798 | 0.8616 |
| V2: Full Pipeline | 0.9809 | 0.8684 |
| V3: Error Only | 0.9785 | 0.8624 |

## Files
- `Fraud_Detection_Project.ipynb` — Main notebook
- `Fraud_Detection_Project.html` — Frozen HTML snapshot
- `app.py` — Streamlit dashboard (to be created)
- `models/` — All trained models and plots
- `data/creditcard.csv` — Kaggle dataset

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
- Streamlit (for dashboard)
