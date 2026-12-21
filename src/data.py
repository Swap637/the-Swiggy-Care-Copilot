import os
import pandas as pd
import numpy as np

def read_orders(path: str = "data/raw/orders.csv"):
    #read orders csv and return it as a pandas dataframe
    return pd.read_csv(path)

def read_tickets(path="data/raw/tickets.csv"):
    #read tickets csv and return it as a pandas dataframe
    return pd.read_csv(path)

def audit_orders(df: pd.DataFrame):
  # return shape , type missing , duplicate,describe
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }

# task 3 done with creation of this fucntion to read and return shape and missing , 

def generate_audit_report(raw_df: pd.DataFrame, clean_df: pd.DataFrame, out_path: str = "docs/data_audit.md"):
    audit = audit_orders(raw_df)

    col_summary = pd.DataFrame({
        "Column": raw_df.columns,
        "Data Type": audit["dtypes"].values,
        "Missing Values": audit["missing"].values,
    })

    n_high_val = int(clean_df["is_high_value_order"].sum())

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Orders Data Audit\n\n")
        f.write("## 1. Summary\n\n")
        f.write(f"- **Raw Shape:** {audit['shape'][0]} rows, {audit['shape'][1]} columns\n")
        f.write(f"- **Duplicate Rows:** {audit['duplicates']}\n")
        f.write(f"- **Clean Shape:** {clean_df.shape[0]} rows, {clean_df.shape[1]} columns\n")
        f.write(f"- **High-Value Orders Flagged:** {n_high_val}\n\n")
        f.write("## 2. Columns, Types, and Missing Values\n\n")
        f.write(col_summary.to_markdown(index=False) + "\n\n")
        f.write("## 3. Numeric Summary (`df.describe()`)\n\n")
        f.write(audit["describe"].round(2).to_markdown() + "\n")

def Explor_Data_Finding(raw_df: pd.DataFrame,out_path: str = "docs/eda_findings.md"):
    summary_rows = []
    skew_vals = {}
    cols = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
    df = raw_df.drop_duplicates(keep="first").copy()
    
    # Five number Skewness by MASAI Support
    for c in cols:
        s = df[c].dropna()
        skew_vals[c] = float(s.skew())
        summary_rows.append({
            "Column": c,
            "Minimum": round(float(s.min()), 2),
            "Q1 (25%)": round(float(s.quantile(0.25)), 2),
            "Median (50%)": round(float(s.median()), 2),
            "Q3 (75%)": round(float(s.quantile(0.75)), 2),
            "Maximum": round(float(s.max()), 2),
            "Skewness": round(skew_vals[c], 3),
        })
        
        summary_df = pd.DataFrame(summary_rows)
        most_skewed = max(skew_vals, key=lambda k: abs(skew_vals[k]))
        
    # (b) Outlier counts by 1.5 x IQR rule
    outlier_rows = []
    for c in cols:
        s = df[c].dropna()
        iqr = s.quantile(0.75) - s.quantile(0.25)
        lf, uf = s.quantile(0.25) - 1.5 * iqr, s.quantile(0.75) + 1.5 * iqr
        n_out = int(((s < lf) | (s > uf)).sum())
        outlier_rows.append({
            "Column": c,
            "Lower limit": round(float(lf), 2),
            "Upper limit": round(float(uf), 2),
            "Outlier Count": n_out,
        })
    outlier_df = pd.DataFrame(outlier_rows)
    
    # (c) Correlation with refund_requested sorted by absolute value
    corr_series = df.corr(numeric_only=True)["refund_requested"].drop("refund_requested")
    corr_df = pd.DataFrame({
        "Feature": corr_series.index,
        "Correlation": corr_series.values,
        "Abs Correlation": corr_series.abs().values,
    }).sort_values(by="Abs Correlation", ascending=False).round(4)
    
    # (d) Refund rate (%) by city_tier, payment_mode, and weather
    grp_tier = (
        df.groupby("city_tier")["refund_requested"]
        .agg(Orders="count", Refunds="sum", Refund_Rate_Pct=lambda x: round(x.mean() * 100, 2))
        .reset_index()
    )
    
    grp_pay = (
        df.groupby("payment_mode")["refund_requested"]
        .agg(Orders="count", Refunds="sum", Refund_Rate_Pct=lambda x: round(x.mean() * 100, 2))
        .reset_index()
    )
    
    #refunded by weather 
    grp_weather = (
        df.groupby("weather")["refund_requested"]
        .agg(Orders="count", Refunds="sum", Refund_Rate_Pct=lambda x: round(x.mean() * 100, 2))
        .reset_index()
    )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Exploratory Data Analysis (EDA) Findings\n\n")
        f.write("## (a) Five-Number Summary & Skewness\n\n")
        f.write(summary_df.to_markdown(index=False) + "\n\n")
        f.write(
            f"**Most skewed column:** `{most_skewed}` (skewness = {skew_vals[most_skewed]:.3f}) "
            "is the most skewed because its upper tail extends sharply due to large corporate/group orders and injected extreme order values.\n\n"
        )
        f.write("## (b) Outlier Counts (1.5 × IQR Rule)\n\n")
        f.write(outlier_df.to_markdown(index=False) + "\n\n")
        f.write("## (c) Correlation with `refund_requested` (Sorted by Absolute Value)\n\n")
        f.write(corr_df.to_markdown(index=False) + "\n\n")
        f.write("## (d) Refund Rate (%) by Group\n\n")
        f.write("### By `city_tier`\n" + grp_tier.to_markdown(index=False) + "\n\n")
        f.write("### By `payment_mode`\n" + grp_pay.to_markdown(index=False) + "\n\n")
        f.write("### By `weather`\n" + grp_weather.to_markdown(index=False) + "\n")
    
# duplicate the dataframes for orders and customers

def clean_orders(df: pd.DataFrame):
    
    #first i am droping duplicates keeping the first one and creating a copy of the dataframe
    cleaned = df.drop_duplicates(keep="first").copy()
    
    
    # 2nd i am converting the order_date column to datetime format    
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    # fill missing values for restaurant_rating and customer_age with median values best fit for the missing value
    # median is a better measure of central tendency for skewed data, which is often the case with ratings and ages. 
    # It helps to reduce the impact of outliers on the imputation process.
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
    cleaned["restaurant_rating"].median())
    
    #fill missing vlaue for customer ag
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )
    
    # for flagging out the outlier we need the lower and upper range which form a decision boundary for the outlier detection. 
    #iqr = cleaned["order_value_inr"].quantile(0.25) -  cleaned["order_value_inr"].quantile(0.75)
    iqr = cleaned["order_value_inr"].quantile(0.75) - cleaned["order_value_inr"].quantile(0.25)
    
    lower_fence = cleaned["order_value_inr"].quantile(0.25) - 1.5 * iqr
    upper_fence = cleaned["order_value_inr"].quantile(0.75) + 1.5 * iqr

    # checking the order value if the value id bigger or out of the range then flagg thaat high value order
    cleaned["is_high_value_order"] = (cleaned["order_value_inr"] < lower_fence) | (
        cleaned["order_value_inr"] > upper_fence
    )

    return cleaned
    #return cleaned
    
    
if __name__ == "__main__":
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("docs", exist_ok=True)

    raw_orders = read_orders("data/raw/orders.csv")
    cleaned_orders = clean_orders(raw_orders)
    cleaned_orders.to_csv("data/processed/orders_clean.csv", index=False)

    generate_audit_report(raw_orders, cleaned_orders, "docs/data_audit.md")
    Explor_Data_Finding(raw_orders, "docs/eda_findings.md")

    print("orders_clean.csv, docs/data_audit.md, and docs/eda_findings.md generated successfully.")
    print("Clean data shape:", cleaned_orders.shape)
    print("Missing values:\n", cleaned_orders.isna().sum())
    print("Duplicate order_id count:", cleaned_orders["order_id"].duplicated().sum())