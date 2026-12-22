# Modelling Report

## 1. Customer Segmentation (`src/segments.py`)

A customer-level table of **1,048 unique customers** was built using `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`. All three features were standardized with `StandardScaler`, and K-Means clustering was run for `K = 2` to `6` (`random_state=42`, `n_init=10`).

### K-Means Results (`K = 2` to `6`)

| K | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 1473.63 | 0.5337 |
| 3 | 465.91 | 0.7000 |
| 4 | 362.45 | 0.5825 |
| 5 | 305.23 | 0.5777 |
| 6 | 260.35 | 0.4919 |

### Justification for Chosen K
**K = 3** was chosen because it delivers a sharp elbow in inertia, dropping by **68.4%** from **1,473.63** (`K = 2`) to **465.91** (`K = 3`), after which reductions flatten out substantially (`362.45` at `K = 4`). It also achieves the highest silhouette score of all tested values at **0.7000**, compared to `0.5337` at `K = 2` and `0.5825` at `K = 4`. Together, these metrics confirm that three clusters capture the strongest separation and cohesion among the 1,048 customers.

### Segment Profile Table

| Segment | Business Name | Customers | Mean Orders (90d) | Mean AOV (INR) | Mean Tenure (Days) | Order Refund Rate (%) |
|---:|---|---:|---:|---:|---:|---:|
| 0 | New Explorers | 366 | 2.22 | 325.95 | 60.99 | 11.41 |
| 1 | Loyal Regulars | 412 | 14.00 | 278.58 | 704.57 | 9.90 |
| 2 | High-Value Spenders | 270 | 5.12 | 740.00 | 510.99 | 12.78 |

---

## 2. Train / Test Split (`src/train.py`)

`data/processed/orders_model.csv` (4,000 rows) was split 80/20 using `random_state=42`, stratified on `refund_requested`. The `segment` column and remaining categorical columns were one-hot encoded, and the `StandardScaler` was fitted on the training set only (inside a `Pipeline` during cross-validation).

| Split | Total Rows | No Refund (0) | Refund (1) | Refund Rate (%) |
|---|---:|---:|---:|---:|
| Train (80%) | 3,200 | 2,858 | 342 | 10.688% |
| Test (20%) | 800 | 715 | 85 | 10.625% |

---

## 3. Baselines & Why Accuracy Is Poor

* **Always "No Refund" Baseline Test Accuracy:** **0.8938 (89.38%)**

Because only 10.675% of orders result in a refund, a trivial model that always predicts "no refund" achieves **89.38% accuracy** without learning any useful patterns. Accuracy masks this class imbalance by ignoring the model's complete failure to identify actual refund requests (0% recall), which are the costly cases the business actually needs to catch.

### Logistic Regression Baseline Confusion Matrix (Test Set)

| | Predicted: 0 (No Refund) | Predicted: 1 (Refund) |
|---|---:|---:|
| **Actual: 0 (No Refund)** | 713 | 2 |
| **Actual: 1 (Refund)** | 66 | 19 |

* **Precision:** 0.9048 | **Recall:** 0.2235 | **F1:** 0.3585 | **ROC AUC:** 0.7842

---

## 4. Ensembles & 5-Fold Stratified Cross-Validation

| Model | Test Precision | Test Recall | Test F1 | Test ROC AUC | Train ROC AUC | CV ROC AUC (Mean ± Std) | Train - CV Gap |
|:---|---:|---:|---:|---:|---:|:---|---:|
| Logistic Regression | 0.9048 | 0.2235 | 0.3585 | 0.7842 | 0.7945 | 0.7623 ± 0.0234 | 0.0321 |
| Random Forest | 0.9375 | 0.1765 | 0.2970 | 0.7364 | 1.0000 | 0.7363 ± 0.0155 | 0.2637 |
| XGBoost | 0.7200 | 0.2118 | 0.3273 | 0.7023 | 1.0000 | 0.7066 ± 0.0101 | 0.2934 |

* **Random Forest OOB Score (Accuracy):** `0.9041`

### Overfitting Assessment (Train ROC AUC vs. 5-Fold CV ROC AUC)
* **Logistic Regression:** Gap of **0.0321** — minimal overfitting; generalizes well.
* **Random Forest:** Gap of **0.2637** (`1.0000` train vs. `0.7363` CV) — severe overfitting due to unpruned default trees memorizing the training data.
* **XGBoost:** Gap of **0.2934** (`1.0000` train vs. `0.7066` CV) — severe overfitting due to high default tree depth and learning rate.

---

## 5. Hyperparameter Tuning

Both models were tuned using **5-fold stratified cross-validation on the training set only**, optimizing **`average_precision` (PR AUC)**. This scoring metric was chosen because it focuses directly on precision and recall for the minority `refund_requested = 1` class (~10.7%) without being inflated by the large number of true negatives.

* **Random Forest (`GridSearchCV`):** Evaluated **27 combinations** (135 fits).
  * `best_params_`: `{'max_depth': None, 'min_samples_split': 5, 'n_estimators': 300}`
  * Best 5-fold CV (`average_precision`): **0.3827**
* **XGBoost (`RandomizedSearchCV`, `n_iter=15`):** Evaluated **15 combinations** (75 fits).
  * `best_params_`: `{'subsample': 0.9, 'scale_pos_weight': 1, 'n_estimators': 300, 'max_depth': 6, 'learning_rate': 0.01, 'colsample_bytree': 0.8}`
  * Best 5-fold CV (`average_precision`): **0.3847**

| Model | Combos Evaluated | Best CV (`average_precision`) | Test Precision | Test Recall | Test F1 | Test ROC AUC |
|:---|---:|---:|---:|---:|---:|---:|
| Tuned Random Forest | 27 | 0.3827 | 0.5306 | 0.3059 | 0.3881 | 0.7529 |
| Tuned XGBoost | 15 | 0.3847 | 0.9000 | 0.2118 | 0.3429 | 0.7603 |

* **Champion Model:** **Tuned XGBoost**, selected strictly by **5-fold cross-validated `average_precision`** (**0.3847** vs. `0.3827`), not by test-set metrics.

---

## 6. Decision Threshold & Cost Analysis

Using the business cost model (`FP = INR 15` per proactive check, `FN = INR 120` per missed refund) on the champion model (**Tuned XGBoost**) test-set probabilities:

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.2** | 656 | 59 | 48 | 37 | 0.3854 | 0.4353 | 0.4088 | **6645** |
| 0.3 | 694 | 21 | 59 | 26 | 0.5532 | 0.3059 | 0.3939 | 7395 |
| 0.4 | 708 | 7 | 65 | 20 | 0.7407 | 0.2353 | 0.3571 | 7905 |
| 0.5 | 713 | 2 | 67 | 18 | 0.9000 | 0.2118 | 0.3429 | 8070 |

* **Chosen `RISK_THRESHOLD`:** **`0.2`** (lowest total test-set cost: **INR 6,645**).
* **Limitation:** Because `RISK_THRESHOLD = 0.2` was selected directly by evaluating costs on the held-out test set, it may slightly overfit the test distribution and should be re-validated on a separate validation set or out-of-time production data before scaling.

---

## 7. Regularization & Interpretation

### L2 vs. L1 Logistic Regression (`C = 1.0`)

| Regularization | Solver | Zero Coefficients |
|---|---|---:|
| L2 | `lbfgs` | 0 |
| L1 | `liblinear` | 17 |

**Features removed (zeroed out) by L1 (17):** `promised_eta_min`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `payment_mode_Card`, `payment_mode_Wallet`, `city_Bengaluru`, `city_Chennai`, `city_Jaipur`, `membership_level_Basic`, `membership_level_Gold`, `distance_band_medium`, `segment_1`, `segment_2`.

### Random Forest Importance (Impurity vs. Test Permutation `roc_auc`)

* **Out-of-Bag (OOB) Score:** `0.9041`

| Feature | Impurity Importance | Perm Importance (Mean) | Perm Importance (Std) |
|:---|---:|---:|---:|
| `delay_ratio` | 0.1033 | 0.0400 | 0.0160 |
| `delay_min` | 0.0992 | 0.0272 | 0.0152 |
| `actual_delivery_min` | 0.0846 | 0.0052 | 0.0092 |
| `value_per_item` | 0.0509 | -0.0060 | 0.0087 |
| `order_value_inr` | 0.0507 | -0.0090 | 0.0053 |
| `restaurant_rating` | 0.0488 | 0.0126 | 0.0111 |
| `avg_order_value_inr` | 0.0483 | -0.0027 | 0.0058 |
| `delivery_distance_km` | 0.0482 | -0.0053 | 0.0076 |
| `customer_tenure_days` | 0.0452 | 0.0010 | 0.0040 |
| `promised_eta_min` | 0.0434 | -0.0059 | 0.0076 |

* **Business Sense:** Yes—the top three features (`delay_ratio`, `delay_min`, and `actual_delivery_min`) directly measure late deliveries, which are the primary driver of customer dissatisfaction and refund requests. Secondary features like `restaurant_rating` and order value also make intuitive sense because lower-rated restaurants have more fulfillment issues and higher-value orders carry greater incentive to request a refund.
* **Signal vs. Noise (Permutation Importance):** Only `delay_ratio` (`+0.0400`), `delay_min` (`+0.0272`), `restaurant_rating` (`+0.0126`), and `actual_delivery_min` (`+0.0052`) carry real positive signal. In contrast, `order_value_inr` (`-0.0090`), `value_per_item` (`-0.0060`), `promised_eta_min` (`-0.0059`), `delivery_distance_km` (`-0.0053`), `avg_order_value_inr` (`-0.0027`), and `customer_tenure_days` (`+0.0010`, within its `0.0040` std) carry no real independent signal on the test set and were inflated by impurity-based splitting.

---

## 8. Fairness Check (`RISK_THRESHOLD = 0.2`)

| Group | Sample Size | Positive Count | Demographic Parity (Pred Risky Rate) | Recall | Precision |
|:---|---:|---:|---:|---:|---:|
| Metro | 634 | 67 | 0.1104 | 0.4179 | 0.4000 |
| Tier-2 | 166 | 18 | 0.1566 | 0.5000 | 0.3462 |

* **Absolute Gaps:** Demographic Parity: **0.0462** | Recall: **0.0821** | Precision: **0.0538**.
* **Assessment:** All gaps are treated as **indicative only** because Tier-2 contains just **18** positive test orders. The demographic parity gap (`0.0462`) and precision gap (`0.0538`) are reasonably acceptable, while the recall gap (`0.0821`) is moderate.
* **Mitigation:** If unacceptable, apply **group-specific decision thresholds** (post-processing) or **reweigh training samples** across `city_tier` to align recall and false-positive rates across Metro and Tier-2 orders.