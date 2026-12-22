import pandas as pd
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Clean data from the processed orders dataset
orders_df = pd.read_csv("data/processed/orders_model.csv")
print(orders_df.head())

#2. Prepare features (X) and target (y) ---
# One-hot encode 'segment'
cols_to_encode = ["segment"]
if "distance_band" in orders_df.columns and orders_df["distance_band"].dtype == "object":
    cols_to_encode.append("distance_band")

df_encoded = pd.get_dummies(orders_df, columns=cols_to_encode, dtype=int)

# Drop ID columns and target column from features
drop_cols = ["order_id", "customer_id", "refund_requested"]
if "order_date" in df_encoded.columns:
    drop_cols.append("order_date")

X = df_encoded.drop(columns=drop_cols)
y = df_encoded["refund_requested"]

#TASK 2: Stratified 80/20 Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("=== TASK 2: Train / Test Split Class Counts ===")
train_counts = y_train.value_counts().sort_index()
test_counts = y_test.value_counts().sort_index()

print(f"Train set ({len(y_train)} rows): No Refund (0) = {train_counts[0]}, Refund (1) = {train_counts[1]} ({y_train.mean()*100:.3f}%)")
print(f"Test set  ({len(y_test)} rows): No Refund (0) = {test_counts[0]}, Refund (1) = {test_counts[1]} ({y_test.mean()*100:.3f}%)")

# --- TASK 3A: Always "No Refund" Baseline ---
y_pred_dummy = [0] * len(y_test)
dummy_acc = accuracy_score(y_test, y_pred_dummy)
print(f"\n=== TASK 3A: Always 'No Refund' Baseline ===")
print(f"Test Accuracy: {dummy_acc:.4f} ({dummy_acc*100:.2f}%)")

# --- TASK 3B: Logistic Regression Baseline ---
# Fit StandardScaler ONLY on training data to prevent data leakage
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(random_state=42, max_iter=1000)
log_reg.fit(X_train_scaled, y_train)

# Predict classes and probabilities on the test set
y_pred_lr = log_reg.predict(X_test_scaled)
y_prob_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics
cm = confusion_matrix(y_test, y_pred_lr)
prec = precision_score(y_test, y_pred_lr)
rec = recall_score(y_test, y_pred_lr)
f1 = f1_score(y_test, y_pred_lr)
auc = roc_auc_score(y_test, y_prob_lr)

print("\n=== TASK 3B: Logistic Regression Test Results ===")
print("Confusion Matrix (Markdown Table):")
print("| | Predicted: 0 (No Refund) | Predicted: 1 (Refund) |")
print("|---|---|---|")
print(f"| **Actual: 0 (No Refund)** | {cm[0, 0]} | {cm[0, 1]} |")
print(f"| **Actual: 1 (Refund)** | {cm[1, 0]} | {cm[1, 1]} |")

print(f"\nPrecision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")


