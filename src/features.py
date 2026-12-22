import os
import pandas as pd

from src.data import clean_orders

# part of Feature engineering for Swiggy Care Dataset
def  build_features(df):
    
    #Keeping the copy of the dataset
    Cleaned_df = df.copy()
    
    # Date-time features from order_date: order_month, order_dayofweek, is_weekend. 
    Cleaned_df['order_date'] = pd.to_datetime(Cleaned_df['order_date'])
    Cleaned_df['order_month'] = Cleaned_df['order_date'].dt.month
    Cleaned_df['order_dayofweek'] = Cleaned_df['order_date'].dt.day_of_week
    Cleaned_df['is_weekend'] = Cleaned_df['order_dayofweek'].isin([5, 6])
    
    # Derived features: delay_min (actual_delivery_min - promised_eta_min),
    # delay_ratio (delay_min / promised_eta_min), 
    # value_per_item (order_value_inr / items_count).
    
    Cleaned_df["delay_min"] = Cleaned_df["actual_delivery_min"] - Cleaned_df["promised_eta_min"]
    Cleaned_df["delay_ratio"] = Cleaned_df["delay_min"] / Cleaned_df["promised_eta_min"]
    Cleaned_df["value_per_item"] = Cleaned_df["order_value_inr"] / Cleaned_df["items_count"]
    
    # A binned feature distance_band made with manually chosen bin edges and 
    # labels covering the full range of delivery_distance_km (state the edges in 
    # the audit; every row must land in a band). 
    
    bins = [0.0, 2.5, 5.0, 8.0, 15.0]
    labels = ["short", "medium", "long", "very_long"]
    Cleaned_df["distance_band"] = pd.cut(Cleaned_df["delivery_distance_km"], bins=bins, labels=labels, include_lowest=True, right=True)
    
    # An ordinal encoding membership_level_code that preserves the order 
    # Basic < Silver < Gold (an explicit mapping you define; in docs/data_audit.md 
    # explain in two sentences why an alphabetical integer encoding would be wrong 
    # for this column). 
     
    ## Answer :- here the aplhabetical integer encoding would be wrong because 
    # it based on their alphabetical order like for this (Basic, Gold, Silver) the alphabetical order would be Basic < Gold < Silver, 
    # which does not reflect their actual hierarchy or value. 
    # For example, "Gold" would be assigned a lower value than "Silver" 
    # if sorted alphabetically, which contradicts the intended ranking of membership levels.
    
    membership_map = {"Basic": 0, "Silver": 1, "Gold": 2}
    Cleaned_df["membership_level_code"] = Cleaned_df["membership_level"].map(membership_map)
    
   # One-hot columns for the nominal columns city_tier, cuisine_category, 
   # payment_mode and weather. 
    nominal_columns = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    for col in nominal_columns:
        dummies = pd.get_dummies(Cleaned_df[col], prefix=col,columns=nominal_columns,
        drop_first=False,
        dtype=int,)
        Cleaned_df = pd.concat([Cleaned_df, dummies], axis=1)

    return Cleaned_df

if __name__ == "__main__":
    raw_clean_path = os.path.join("data", "processed", "orders_clean.csv")
    out_path = os.path.join("data", "processed", "orders_features.csv")

    df_clean = pd.read_csv(raw_clean_path)
    df_features = build_features(df_clean)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_features.to_csv(out_path, index=False)
    print(f"Saved {df_features.shape} to {out_path}")