import os
import numpy as np
import pandas as pd


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build engineered features for the Swiggy Care orders dataset."""
    cleaned_df = df.copy()

    # Date-time features from order_date
    order_dt = pd.to_datetime(cleaned_df["order_date"], errors="coerce")
    cleaned_df["order_date"] = order_dt
    cleaned_df["order_month"] = order_dt.dt.month
    cleaned_df["order_dayofweek"] = order_dt.dt.dayofweek
    cleaned_df["is_weekend"] = cleaned_df["order_dayofweek"].isin([5, 6]).astype(int)

    # Derived delivery & basket features
    promised_eta = cleaned_df["promised_eta_min"].replace(0, np.nan)
    items_count = cleaned_df["items_count"].replace(0, np.nan)

    cleaned_df["delay_min"] = cleaned_df["actual_delivery_min"] - cleaned_df["promised_eta_min"]
    cleaned_df["delay_ratio"] = cleaned_df["delay_min"] / promised_eta
    cleaned_df["value_per_item"] = cleaned_df["order_value_inr"] / items_count

    # Binned distance feature covering full range (no NaNs above 15 km)
    bins = [0.0, 2.5, 5.0, 8.0, 15.0, np.inf]
    labels = ["short", "medium", "long", "very_long", "extreme"]
    cleaned_df["distance_band"] = pd.cut(
        cleaned_df["delivery_distance_km"],
        bins=bins,
        labels=labels,
        include_lowest=True,
        right=True,
    )

    # Ordinal encoding: Basic < Silver < Gold (avoids alphabetical Gold < Silver bug)
    membership_map = {"Basic": 0, "Silver": 1, "Gold": 2}
    cleaned_df["membership_level_code"] = (
        cleaned_df["membership_level"].astype(str).str.strip().map(membership_map)
    )

    # One-hot encode nominal columns once on the DataFrame
    nominal_columns = ["city_tier", "cuisine_category", "payment_mode", "weather"]
    present_nominal = [c for c in nominal_columns if c in cleaned_df.columns]
    if present_nominal:
        dummies = pd.get_dummies(
            cleaned_df[present_nominal],
            prefix=present_nominal,
            drop_first=False,
            dtype=int,
        )
        cleaned_df = pd.concat([cleaned_df, dummies], axis=1)

    return cleaned_df


if __name__ == "__main__":
    raw_clean_path = os.path.join("data", "processed", "orders_clean.csv")
    out_path = os.path.join("data", "processed", "orders_features.csv")

    df_clean = pd.read_csv(raw_clean_path)
    df_features = build_features(df_clean)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df_features.to_csv(out_path, index=False)
    print(f"Saved {df_features.shape} to {out_path}")