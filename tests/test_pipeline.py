import pandas as pd
import numpy as np

from globalcommerceiq.pipeline import add_time_features, chronological_boundaries, safe_divide, build_recommendations


def test_time_features_are_derived_from_order_date():
    frame = pd.DataFrame({"order_date": ["2025-01-06", "2025-07-12"]})
    result = add_time_features(frame)
    assert result.loc[0, "quarter"] == 1
    assert result.loc[1, "quarter"] == 3
    assert result.loc[0, "weekday"] == 0
    assert result["order_week"].notna().all()


def test_chronological_boundaries_are_ordered():
    dates = pd.date_range("2024-01-01", periods=100, freq="D")
    train, valid = chronological_boundaries(pd.Series(dates))
    assert dates.min() < train < valid < dates.max()


def test_safe_divide_handles_zero_series():
    result = safe_divide(pd.Series([2.0, 5.0]), pd.Series([2.0, 0.0]))
    assert result.tolist() == [1.0, 0.0]


def test_week_buckets_start_on_monday():
    frame = pd.DataFrame({"order_date": ["2025-01-12"]})
    result = add_time_features(frame)
    assert result.loc[0, "order_week"].day_name() == "Monday"


def test_recommendations_have_traceable_fields():
    group = [{"country": "A", "category": "Home", "orders": 100, "revenue": 10000, "profit": 1000, "avg_discount": 20, "return_rate": .1, "support_rate": .2, "avg_delivery_days": 5, "avg_rating": 3, "high_fraud_signal_rate": .1, "margin_pct": 10}]
    summary = {
        "country_category": group,
        "products": [{"product_name": "Widget", **{k: v for k, v in group[0].items() if k not in ("country", "category")}}],
        "fulfillment": [{"warehouse_location": "EU", "shipping_method": "Economy", **{k: v for k, v in group[0].items() if k not in ("country", "category")}}],
        "payment_device": [{"payment_method": "Card", "device_type": "Mobile", **{k: v for k, v in group[0].items() if k not in ("country", "category")}}],
    }
    demand = {"next_week_forecasts": [{"country": "A", "category": "Home", "demand": 100, "forecast": 120, "change_pct": 20}]}
    recs = build_recommendations(summary, demand)
    assert recs
    assert {"priority", "segment", "evidence", "impact", "action", "confidence"}.issubset(recs[0])
