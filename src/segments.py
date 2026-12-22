import os
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Clean data from the processed orders dataset
orders_df = pd.read_csv("data/processed/orders_features.csv")

# 2. Create a customer-level table (1 row per customer_id)
features_to_cluster = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]

# removing the duplicate row by customer_id filter
cust_df = orders_df[["customer_id"] + features_to_cluster].drop_duplicates(subset=["customer_id"])
cust_df = cust_df.sort_values("customer_id").reset_index(drop=True)

print(f"Total unique customers: {len(cust_df)}")

scaler = StandardScaler()
# Fit and transform the features to cluster
scaled_features = scaler.fit_transform(cust_df[features_to_cluster])

#4. Run K-Means for K = 2 to 6 and checking score
print("\n--- K-Means Results (K = 2 to 6) ---")
print("| K | Inertia | Silhouette Score |")
print("|---|---|---|")

for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_features)
    
    inertia = kmeans.inertia_
    
    #Inertia: Measures how tightly packed the customers are inside each group. Lower is better, and you look for the "elbow" (where adding more clusters stops giving a big drop).
    sil_score = silhouette_score(scaled_features, labels)
    print(f"| {k} | {inertia:.2f} | {sil_score:.4f} |")
    
# 5. Fit the final model with chosen K (K = 3) ---
CHOSEN_K = 3
final_kmeans = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10)
cust_df["segment"] = final_kmeans.fit_predict(scaled_features)

#6. Save customer mapping & trained model
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save (customer_id, segment) mapping
customer_segments = cust_df[["customer_id", "segment"]]
customer_segments.to_csv("data/processed/customer_segments.csv", index=False)

# Save both scaler and kmeans together in one file
model_bundle = {
    "scaler": scaler,
    "kmeans": final_kmeans,
    "features": features_to_cluster
}
joblib.dump(model_bundle, "models/segmenter.pkl")

# --- 7. Attach segment back to the 4,000 orders and save ---
orders_model = orders_df.merge(customer_segments, on="customer_id", how="left")
orders_model.to_csv("data/processed/orders_model.csv", index=False)

# --- 8. Build the Segment Profile Table ---
# Calculate customer counts and average features per segment
profile = cust_df.groupby("segment").agg(
    num_customers=("customer_id", "count"),
    mean_orders_90d=("orders_last_90d", "mean"),
    mean_aov_inr=("avg_order_value_inr", "mean"),
    mean_tenure_days=("customer_tenure_days", "mean")
).reset_index()

# Calculate order-level refund rate (%) per segment
refund_rates = (
    orders_model.groupby("segment")["refund_requested"]
    .mean()
    .mul(100)
    .reset_index()
    .rename(columns={"refund_requested": "order_refund_rate_pct"})
)

# Combine both into one final table
final_profile = profile.merge(refund_rates, on="segment")

print("\n--- Segment Profile Table ---")
print(final_profile.round(2).to_markdown(index=False))

# Collect metrics in a list during the loop
k_results = []
for k in range(2, 7):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_features)
    k_results.append({
        "K": k,
        "Inertia": round(kmeans.inertia_, 2),
        "Silhouette Score": round(silhouette_score(scaled_features, labels), 4)
    })

k_df = pd.DataFrame(k_results)

# K = 3 was chosen because it delivers a sharp elbow in inertia, 
# dropping by 68.4% from 1,473.63 (K = 2) to 465.91 (K = 3), 
# after which reductions flatten out substantially (362.45 at K = 4).

# t also achieves the highest silhouette score of all tested values at 0.7000, 
# compared to 0.5337 at K = 2 and 0.5825 at K = 4

# Write to docs/modelling_report.md
os.makedirs("docs", exist_ok=True)
with open("docs/modelling_report.md", "w", encoding="utf-8") as f:
    f.write("# Modelling Report\n\n")
    f.write("## 1. Customer Segmentation (K-Means)\n\n")
    f.write("### K Selection Metrics\n\n")
    f.write(k_df.to_markdown(index=False) + "\n\n")
    f.write("### Justification for Chosen K\n\n")
    f.write("TODO: Write 2–4 sentences justifying K=3 using both inertia (elbow) and silhouette score.\n\n")
    f.write("### Segment Profile Table\n\n")
    f.write(final_profile.round(2).to_markdown(index=False) + "\n")