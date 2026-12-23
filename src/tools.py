## Tool created by swap for capstone
## Tool created by swap for capstone
import re
import joblib
import pandas as pd
from src.features import build_features
from src.rag import retrieve

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")

_ORDERS_DF = None
_MODEL_BUNDLE = None


def _load_orders() -> pd.DataFrame:
    global _ORDERS_DF
    if _ORDERS_DF is None:
        _ORDERS_DF = pd.read_csv("data/processed/orders_clean.csv")
    return _ORDERS_DF


def _load_model_bundle() -> dict:
    global _MODEL_BUNDLE
    if _MODEL_BUNDLE is None:
        _MODEL_BUNDLE = joblib.load("models/model_v2.pkl")
    return _MODEL_BUNDLE


def get_order_details(order_id: str) -> dict:
    """Look up an order in orders_clean.csv and return key delivery/account fields."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id.strip()):
        return {"error": f"Malformed order_id '{order_id}'. Expected ORD followed by 6 digits."}

    oid = order_id.strip()
    df = _load_orders()
    matches = df[df["order_id"] == oid]
    if matches.empty:
        return {"error": f"Order {oid} not found."}

    row = matches.iloc[0]
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    delay_min = int(row["delay_min"]) if "delay_min" in row else (actual - promised)

    return {
        "order_id": oid,
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": delay_min,
        "order_value_inr": float(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 exactly based on order delay_min."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay = int(details["delay_min"])
    if delay >= 60:
        amount = 100
    elif delay >= 30:
        amount = 50
    else:
        amount = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay,
        "compensation_inr": amount,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict:
    """Build Part A features for an order and score refund risk with models/model_v2.pkl."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    df = _load_orders()
    row_df = df[df["order_id"] == details["order_id"]].copy()
    if "order_date" in row_df.columns:
        row_df["order_date"] = pd.to_datetime(row_df["order_date"], format="mixed")
    feat_df = build_features(row_df)

    # Attach segment if customer_segments.csv exists
    try:
        seg_df = pd.read_csv("data/processed/customer_segments.csv")
        feat_df = feat_df.merge(seg_df, on="customer_id", how="left")
    except Exception:
        pass

    bundle = _load_model_bundle()
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    threshold = (
        float(bundle.get("threshold", 0.5))
        if isinstance(bundle, dict)
        else 0.5
    )
    feature_cols = (
        bundle.get("features")
        if isinstance(bundle, dict) and "features" in bundle
        else None
    )

    if feature_cols is not None:
        # Match train.py preprocessing: drop IDs/target/date and already-encoded raw columns
        drop_cols = [
            c
            for c in ["order_id", "customer_id", "refund_requested", "order_date"]
            if c in feat_df.columns
        ]
        X_raw = feat_df.drop(columns=drop_cols)

        already_encoded = ["city_tier", "cuisine_category", "payment_mode", "weather"]
        X_raw = X_raw.drop(columns=[c for c in already_encoded if c in X_raw.columns])

        cat_cols = X_raw.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        if "segment" not in cat_cols and "segment" in X_raw.columns:
            cat_cols.append("segment")

        X = pd.get_dummies(X_raw, columns=cat_cols, dtype=int)
        X = X.reindex(columns=feature_cols, fill_value=0)
    else:
        drop_cols = [
            c
            for c in ["order_id", "customer_id", "refund_requested", "order_date"]
            if c in feat_df.columns
        ]
        X = feat_df.drop(columns=drop_cols).select_dtypes(include=["number", "bool"])

    prob = float(model.predict_proba(X)[0, 1])
    return {
        "order_id": details["order_id"],
        "risk_probability": round(prob, 4),
        "threshold": threshold,
        "is_high_risk": bool(prob >= threshold),
    }


def search_policy(query: str) -> list[dict]:
    """Retrieve top-3 policy chunks using Part D retrieval."""
    return retrieve(query, k=3)