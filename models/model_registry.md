# Model Registry

| File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---:|---:|---|
| `models/model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression (untuned baseline) | default / n_estimators=200 | 0.7842 | 0.3585 | 2026-12-22 |
| `models/model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost (tuned champion) | {'subsample': 0.9, 'scale_pos_weight': 1, 'n_estimators': 300, 'max_depth': 6, 'learning_rate': 0.01, 'colsample_bytree': 0.8} | 0.7603 | 0.4088 | 2026-12-22 |
