"""Parts B and F: refund-risk model loading, real-time and batch prediction."""
import joblib
import pandas as pd
from src.features import build_features

RISK_THRESHOLD = 0.2  # Set to match your Part B cost-optimal threshold / model_v2.pkl

_MODEL_PATHS = {
    "v1": "models/model_v1.pkl",
    "v2": "models/model_v2.pkl",
}
_SEGMENTS_PATH = "data/processed/customer_segments.csv"
_MODEL_CACHE: dict[str, object] = {}


def load_model(version: str = "v2"):
    """Load and cache models/model_v1.pkl or models/model_v2.pkl."""
    if version not in _MODEL_PATHS:
        raise ValueError(f"Unknown model version '{version}'. Expected one of {list(_MODEL_PATHS)}.")
    if version not in _MODEL_CACHE:
        _MODEL_CACHE[version] = joblib.load(_MODEL_PATHS[version])
    return _MODEL_CACHE[version]


def _prepare_matrix(df: pd.DataFrame, bundle):
    """Build Part A features, attach customer segments, and align columns to the model."""
    work = df.copy()
    if "order_date" in work.columns:
        work["order_date"] = pd.to_datetime(work["order_date"], format="mixed", dayfirst=True)

    feat_df = build_features(work)

    seg_df = pd.read_csv(_SEGMENTS_PATH).drop_duplicates(subset=["customer_id"])
    feat_df = feat_df.merge(seg_df, on="customer_id", how="left")

    if "segment" in feat_df.columns:
        feat_df = pd.get_dummies(feat_df, columns=["segment"], drop_first=False)

    feature_cols = bundle.get("features") if isinstance(bundle, dict) else None
    if feature_cols is not None:
        for col in feature_cols:
            if col not in feat_df.columns:
                feat_df[col] = 0
        return feat_df[feature_cols]

    drop_cols = [
        c for c in ["order_id", "customer_id", "refund_requested", "order_date"]
        if c in feat_df.columns
    ]
    return feat_df.drop(columns=drop_cols).select_dtypes(include=["number", "bool"])


def get_threshold(version: str = "v2") -> float:
    bundle = load_model(version)
    if isinstance(bundle, dict) and "threshold" in bundle:
        return float(bundle["threshold"])
    return RISK_THRESHOLD


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Predict refund probability for a single cleaned order dictionary."""
    bundle = load_model(version)
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    X = _prepare_matrix(pd.DataFrame([order_dict]), bundle)
    return float(model.predict_proba(X)[0, 1])


def predict_batch(input_csv: str, output_csv: str, version: str = "v2") -> pd.DataFrame:
    """Predict refund probabilities and high-risk flags for a CSV of cleaned orders."""
    bundle = load_model(version)
    model = bundle["model"] if isinstance(bundle, dict) and "model" in bundle else bundle
    threshold = get_threshold(version)
    df = pd.read_csv(input_csv)
    X = _prepare_matrix(df, bundle)
    probs = model.predict_proba(X)[:, 1]

    out = pd.DataFrame({
        "order_id": df["order_id"],
        "risk_probability": probs,
        "is_high_risk": probs >= threshold,
    })
    out.to_csv(output_csv, index=False)
    return out