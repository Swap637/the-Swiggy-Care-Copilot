import os
import joblib
from datetime import date
from sklearn.inspection import permutation_importance
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# 1. Load processed orders dataset
orders_df = pd.read_csv("data/processed/orders_model.csv")

# 2. Prepare features (X) and target (y)
drop_cols = ["order_id", "customer_id", "refund_requested", "order_date"]
X_raw = orders_df.drop(columns=[c for c in drop_cols if c in orders_df.columns])
y = orders_df["refund_requested"]

# Drop raw text columns that are ALREADY one-hot encoded in Part A
already_encoded = ["city_tier", "cuisine_category", "payment_mode", "weather"]
X_raw = X_raw.drop(columns=[c for c in already_encoded if c in X_raw.columns])

# One-hot encode 'segment' and any remaining text columns (e.g., city)
cat_cols = X_raw.select_dtypes(include=["object", "string", "category"]).columns.tolist()
if "segment" not in cat_cols and "segment" in X_raw.columns:
    cat_cols.append("segment")

X = pd.get_dummies(X_raw, columns=cat_cols, dtype=int)

# TASK 2: Stratified 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("=== TASK 2: Train / Test Split ===")
train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()
print(f"Train set ({len(y_train)} rows): No Refund (0) = {train_counts[0]}, Refund (1) = {train_counts[1]} ({y_train.mean()*100:.3f}%)")
print(f"Test set  ({len(y_test)} rows): No Refund (0) = {test_counts[0]}, Refund (1) = {test_counts[1]} ({y_test.mean()*100:.3f}%)")

# TASK 3A: Always "No Refund" Baseline
y_pred_dummy = [0] * len(y_test)
dummy_acc = accuracy_score(y_test, y_pred_dummy)
print(f"\n=== TASK 3A: Always 'No Refund' Baseline ===")
print(f"Test Accuracy: {dummy_acc:.4f} ({dummy_acc*100:.2f}%)")

# TASK 3B & TASK 4: Models & 5-Fold Stratified CV
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(random_state=42, max_iter=1000))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, oob_score=True, random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200, random_state=42, eval_metric="logloss", n_jobs=-1
    ),
}

results = []

for name, model in models.items():
    # 5-fold CV ROC AUC on training set only
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    # Fit on full training set
    model.fit(X_train, y_train)

    # Train ROC AUC (to measure overfitting gap)
    y_train_prob = model.predict_proba(X_train)[:, 1]
    train_auc = roc_auc_score(y_train, y_train_prob)
    gap = train_auc - cv_mean

    # Test predictions & metrics
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test)[:, 1]

    prec = precision_score(y_test, y_test_pred, zero_division=0)
    rec = recall_score(y_test, y_test_pred, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    test_auc = roc_auc_score(y_test, y_test_prob)

    # Print Task 3B Confusion Matrix for Logistic Regression
    if name == "Logistic Regression":
        cm = confusion_matrix(y_test, y_test_pred)
        print("\n=== TASK 3B: Logistic Regression Test Results ===")
        print("Confusion Matrix (Markdown Table):")
        print("| | Predicted: 0 (No Refund) | Predicted: 1 (Refund) |")
        print("|---|---|---|")
        print(f"| **Actual: 0 (No Refund)** | {cm[0, 0]} | {cm[0, 1]} |")
        print(f"| **Actual: 1 (Refund)** | {cm[1, 0]} | {cm[1, 1]} |")
        print(f"\nPrecision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC AUC: {test_auc:.4f}")

    # Print Random Forest OOB Score
    if name == "Random Forest":
        print(f"\nRandom Forest OOB Score (Accuracy): {model.oob_score_:.4f}")

    results.append({
        "Model": name,
        "Test Precision": round(prec, 4),
        "Test Recall": round(rec, 4),
        "Test F1": round(f1, 4),
        "Test ROC AUC": round(test_auc, 4),
        "Train ROC AUC": round(train_auc, 4),
        "CV ROC AUC (Mean ± Std)": f"{cv_mean:.4f} ± {cv_std:.4f}",
        "Train - CV Gap": round(gap, 4),
    })

print("\n=== TASK 4: Model Comparison Table ===")
results_df = pd.DataFrame(results)
print(results_df.to_markdown(index=False))

# === TASK 5: Hyperparameter Tuning ===
SCORING_METRIC = "average_precision"  # PR AUC: focuses on minority 'refund' class
print(f"\n=== TASK 5: Hyperparameter Tuning (Scoring: {SCORING_METRIC}) ===")

# 1. Random Forest with GridSearchCV (3 x 3 x 2 = 18 combinations)
rf_param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 8, 15],
    "min_samples_split": [2, 5, 10],
}
rf_n_combos = (
    len(rf_param_grid["n_estimators"])
    * len(rf_param_grid["max_depth"])
    * len(rf_param_grid["min_samples_split"])
)

rf_grid = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, class_weight="balanced", n_jobs=-1),
    param_grid=rf_param_grid,
    cv=cv,
    scoring=SCORING_METRIC,
    n_jobs=-1,
)
rf_grid.fit(X_train, y_train)

# 2. XGBoost with RandomizedSearchCV (fixed n_iter = 15)
xgb_n_iter = 15
xgb_param_dist = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
    "scale_pos_weight": [1, 5, 8.35],  # ~2858/342 for class imbalance
}

xgb_random = RandomizedSearchCV(
    estimator=XGBClassifier(random_state=42, eval_metric="logloss", n_jobs=-1),
    param_distributions=xgb_param_dist,
    n_iter=xgb_n_iter,
    cv=cv,
    scoring=SCORING_METRIC,
    random_state=42,
    n_jobs=-1,
)
xgb_random.fit(X_train, y_train)

# 3. Compare combinations, best_params_, CV score, and test-set metrics
print(f"GridSearchCV combinations evaluated (RF): {rf_n_combos} ({rf_n_combos * 5} fits)")
print(f"RandomizedSearchCV combinations evaluated (XGB): {xgb_n_iter} ({xgb_n_iter * 5} fits)")

tuned_models = {
    "Tuned Random Forest": rf_grid,
    "Tuned XGBoost": xgb_random,
}

tuned_results = []
for name, search in tuned_models.items():
    best_model = search.best_estimator_
    y_test_pred = best_model.predict(X_test)
    y_test_prob = best_model.predict_proba(X_test)[:, 1]

    print(f"\n--- {name} ---")
    print(f"Best Params: {search.best_params_}")
    print(f"Best 5-Fold CV ({SCORING_METRIC}): {search.best_score_:.4f}")

    tuned_results.append({
        "Model": name,
        "Combos Evaluated": rf_n_combos if "Random Forest" in name else xgb_n_iter,
        f"Best CV ({SCORING_METRIC})": round(search.best_score_, 4),
        "Test Precision": round(precision_score(y_test, y_test_pred, zero_division=0), 4),
        "Test Recall": round(recall_score(y_test, y_test_pred, zero_division=0), 4),
        "Test F1": round(f1_score(y_test, y_test_pred, zero_division=0), 4),
        "Test ROC AUC": round(roc_auc_score(y_test, y_test_prob), 4),
    })

tuned_df = pd.DataFrame(tuned_results)
print("\n=== TASK 5: Tuned Model Comparison Table ===")
print(tuned_df.to_markdown(index=False))

# 4. Select champion model strictly by CV score (NOT test score)
if rf_grid.best_score_ >= xgb_random.best_score_:
    champion_name = "Tuned Random Forest"
    champion_model = rf_grid.best_estimator_
    champion_cv = rf_grid.best_score_
else:
    champion_name = "Tuned XGBoost"
    champion_model = xgb_random.best_estimator_
    champion_cv = xgb_random.best_score_

print(f"\nChampion Model (selected by 5-fold CV {SCORING_METRIC}): {champion_name} (CV Score = {champion_cv:.4f})")

# === TASK 6: Decision Threshold with Cost Model ===
print("\n=== TASK 6: Decision Threshold & Cost Analysis ===")
champ_probs = champion_model.predict_proba(X_test)[:, 1]
thresholds = [0.2, 0.3, 0.4, 0.5]
COST_FP = 15   # INR per false positive (proactive check)
COST_FN = 120  # INR per false negative (missed refund)

thresh_rows = []
best_thresh = 0.5
lowest_cost = float("inf")

for t in thresholds:
    preds_t = (champ_probs >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_t).ravel()
    total_cost = (fp * COST_FP) + (fn * COST_FN)
    if total_cost < lowest_cost:
        lowest_cost = total_cost
        best_thresh = t

    thresh_rows.append({
        "Threshold": t,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Precision": round(precision_score(y_test, preds_t, zero_division=0), 4),
        "Recall": round(recall_score(y_test, preds_t, zero_division=0), 4),
        "F1": round(f1_score(y_test, preds_t, zero_division=0), 4),
        "Total Cost (INR)": total_cost,
    })

thresh_df = pd.DataFrame(thresh_rows)
print(thresh_df.to_markdown(index=False))
print(f"\nChosen RISK_THRESHOLD (lowest cost): {best_thresh} (Total Test Cost: INR {lowest_cost})")

# === TASK 7: Regularization & Interpretation ===
print("\n=== TASK 7: Regularization (L2 vs L1) & Feature Importance ===")
scaler_t7 = StandardScaler()
X_train_sc = scaler_t7.fit_transform(X_train)

lr_l2 = LogisticRegression(l1_ratio=0, C=1.0, solver="lbfgs", random_state=42, max_iter=1000)
lr_l2.fit(X_train_sc, y_train)
zero_l2 = (lr_l2.coef_[0] == 0).sum()

lr_l1 = LogisticRegression(l1_ratio=1, C=1.0, solver="liblinear", random_state=42, max_iter=1000)
lr_l1.fit(X_train_sc, y_train)
zero_l1 = (lr_l1.coef_[0] == 0).sum()
removed_features = X_train.columns[lr_l1.coef_[0] == 0].tolist()

print(f"L2 Logistic Regression (solver='lbfgs', C=1.0) -> Zero coefficients: {zero_l2}")
print(f"L1 Logistic Regression (solver='liblinear', C=1.0) -> Zero coefficients: {zero_l1}")
print(f"Features removed by L1 ({len(removed_features)}): {removed_features}")

# Random Forest OOB Score & Top 10 Impurity Importances
rf_model = models["Random Forest"]
print(f"\nRandom Forest OOB Score: {rf_model.oob_score_:.4f}")

imp_series = pd.Series(rf_model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
top10_features = imp_series.head(10).index.tolist()

# Permutation importance on the test set with scoring="roc_auc"
perm = permutation_importance(
    rf_model, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=42, n_jobs=-1
)
perm_means = pd.Series(perm.importances_mean, index=X_test.columns)
perm_stds = pd.Series(perm.importances_std, index=X_test.columns)

imp_df = pd.DataFrame({
    "Feature": top10_features,
    "Impurity Importance": [round(imp_series[f], 4) for f in top10_features],
    "Perm Importance (Mean)": [round(perm_means[f], 4) for f in top10_features],
    "Perm Importance (Std)": [round(perm_stds[f], 4) for f in top10_features],
})
print("\nTop 10 Random Forest Features (Impurity vs. Test Permutation ROC AUC):")
print(imp_df.to_markdown(index=False))

# === TASK 8: Fairness Check (Metro vs Tier-2) ===
print(f"\n=== TASK 8: Fairness Check at RISK_THRESHOLD={best_thresh} ===")
test_eval = orders_df.loc[y_test.index, ["city_tier"]].copy()
test_eval["y_true"] = y_test.values
test_eval["y_pred"] = (champ_probs >= best_thresh).astype(int)

fair_rows = []
for grp in ["Metro", "Tier-2"]:
    sub = test_eval[test_eval["city_tier"] == grp]
    n_samples = len(sub)
    n_pos = int(sub["y_true"].sum())
    dp_rate = sub["y_pred"].mean() if n_samples > 0 else 0.0
    rec_g = recall_score(sub["y_true"], sub["y_pred"], zero_division=0)
    prec_g = precision_score(sub["y_true"], sub["y_pred"], zero_division=0)
    fair_rows.append({
        "Group": grp,
        "Sample Size": n_samples,
        "Positive Count": n_pos,
        "Demographic Parity (Pred Risky Rate)": round(dp_rate, 4),
        "Recall": round(rec_g, 4),
        "Precision": round(prec_g, 4),
    })

fair_df = pd.DataFrame(fair_rows)
print(fair_df.to_markdown(index=False))

dp_gap = abs(fair_rows[0]["Demographic Parity (Pred Risky Rate)"] - fair_rows[1]["Demographic Parity (Pred Risky Rate)"])
rec_gap = abs(fair_rows[0]["Recall"] - fair_rows[1]["Recall"])
prec_gap = abs(fair_rows[0]["Precision"] - fair_rows[1]["Precision"])
print(f"Absolute Gaps -> Demographic Parity: {dp_gap:.4f} | Recall: {rec_gap:.4f} | Precision: {prec_gap:.4f}")

# === TASK 9: Versioning & Model Registry ===
os.makedirs("models", exist_ok=True)

# Pick best untuned baseline by Test ROC AUC (from Task 4)
best_v1_row = results_df.sort_values("Test ROC AUC", ascending=False).iloc[0]
best_v1_name = best_v1_row["Model"]
best_v1_model = models[best_v1_name]

joblib.dump({"model": best_v1_model, "features": X_train.columns.tolist()}, "models/model_v1.pkl")
joblib.dump({"model": champion_model, "features": X_train.columns.tolist(), "threshold": best_thresh}, "models/model_v2.pkl")

champ_preds_final = (champ_probs >= best_thresh).astype(int)
champ_test_auc = roc_auc_score(y_test, champ_probs)
champ_test_f1 = f1_score(y_test, champ_preds_final, zero_division=0)
today_str = date.today().isoformat()

registry_md = f"""# Model Registry

| File Name | Training Data File | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---:|---:|---|
| `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_v1_name} (untuned baseline) | default / n_estimators=200 | {best_v1_row['Test ROC AUC']:.4f} | {best_v1_row['Test F1']:.4f} | {today_str} |
| `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} (tuned champion) | {rf_grid.best_params_ if 'Random Forest' in champion_name else xgb_random.best_params_} | {champ_test_auc:.4f} | {champ_test_f1:.4f} | {today_str} |
"""

with open("models/model_registry.md", "w", encoding="utf-8") as f:
    f.write(registry_md)

print("\n=== TASK 9: Saved models/model_v1.pkl, models/model_v2.pkl, and models/model_registry.md ===")