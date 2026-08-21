"""
Part 3 tools -- both load and call the REAL saved Part 1 / Part 2 artifacts.
No hard-coded predictions anywhere.
"""
import json
import sys

import joblib
import pandas as pd

sys.path.insert(0, ".")

_rf_pipeline = None
_threshold_cfg = None


def _load_return_risk_model():
    global _rf_pipeline, _threshold_cfg
    if _rf_pipeline is None:
        _rf_pipeline = joblib.load("models/return_risk_model.pkl")
        with open("models/risk_threshold.json") as f:
            _threshold_cfg = json.load(f)
    return _rf_pipeline, _threshold_cfg


def check_return_risk(order_features: dict) -> dict:
    """Loads models/return_risk_model.pkl (the tuned Random Forest pipeline
    from Part 1), calls its real predict_proba(), and buckets the result
    using the model's own F1-maximizing t*_rf (also from Part 1)."""
    pipeline, cfg = _load_return_risk_model()
    row = pd.DataFrame([order_features])[cfg["feature_columns"]]
    proba = float(pipeline.predict_proba(row)[0, 1])

    t_star = cfg["t_star_rf"]
    medium_upper = cfg["medium_upper"]
    if proba < t_star:
        bucket = "Low"
    elif proba < medium_upper:
        bucket = "Medium"
    else:
        bucket = "High"

    return {
        "predicted_probability": round(proba, 4),
        "t_star_rf": t_star,
        "medium_upper_cutpoint": medium_upper,
        "risk_bucket": bucket,
        "explanation": (
            f"Bucket boundaries are anchored to the Random Forest's own F1-maximizing "
            f"threshold t*_rf={t_star}: Low < {t_star}, Medium in [{t_star}, {medium_upper}), "
            f"High >= {medium_upper}."
        ),
    }


def classify_product_image(image_path: str) -> dict:
    """Loads models/product_classifier.pt (Part 2's trained classifier) via
    part2/infer.py and runs real inference on the given committed PNG."""
    from part2.infer import predict
    result = predict(image_path)
    return {
        "image_path": image_path,
        "predicted_category": result["predicted_category"],
        "confidence": result["confidence"],
    }


if __name__ == "__main__":
    # Verification checks required before declaring completion (spec: compare
    # direct pipeline inference to the tool output for the same input).
    sample_order = {
        "product_category": "Apparel", "price_inr": 1200, "discount_pct": 20.0,
        "payment_method": "COD", "customer_tenure_days": 300, "num_previous_orders": 5,
        "num_previous_returns": 1, "delivery_distance_km": 50.0, "delivery_days": 4,
        "is_weekend_order": 0, "rating_given": 4.0,
    }
    pipeline, cfg = _load_return_risk_model()
    direct_proba = float(pipeline.predict_proba(
        pd.DataFrame([sample_order])[cfg["feature_columns"]])[0, 1])
    tool_result = check_return_risk(sample_order)
    print("Direct pipeline proba:", direct_proba)
    print("Tool result:", tool_result)
    assert abs(direct_proba - tool_result["predicted_probability"]) < 1e-3, \
        "MISMATCH between direct inference and tool output!"
    print("VERIFIED: check_return_risk matches direct pipeline inference.")
