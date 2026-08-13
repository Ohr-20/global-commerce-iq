from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import json
import math
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


MODEL_COLUMNS = [
    "order_id", "order_date", "order_status", "return_reason", "customer_id",
    "gender", "age", "customer_segment", "country", "city",
    "customer_loyalty_score", "total_orders_by_customer", "account_creation_date",
    "product_id", "product_name", "category", "sub_category", "brand",
    "product_rating_avg", "product_reviews_count", "stock_quantity", "unit_price_usd",
    "quantity", "discount_percent", "discount_amount_usd", "total_price_usd",
    "cost_usd", "profit_usd", "tax_usd", "payment_method", "payment_status",
    "installment_plan", "shipping_method", "shipping_cost_usd", "delivery_days",
    "shipping_country", "warehouse_location", "delivery_status", "rating",
    "review_sentiment", "campaign_source", "device_type", "traffic_source",
    "session_duration_minutes", "pages_visited", "abandoned_cart_before",
    "fraud_risk_score", "profit_margin_percent", "order_priority",
    "support_ticket_created",
]

NUMERIC_CUSTOMER_FEATURES = [
    "age", "customer_loyalty_score", "account_age_days", "total_price_usd",
    "discount_percent", "quantity", "session_duration_minutes", "pages_visited",
    "fraud_risk_score", "product_rating_avg", "delivery_days", "profit_margin_percent",
]
CAT_CUSTOMER_FEATURES = [
    "gender", "customer_segment", "country", "category", "payment_method",
    "shipping_method", "device_type", "traffic_source", "campaign_source",
    "order_priority", "abandoned_cart_before", "support_ticket_created",
]


def _native(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    raise TypeError(type(value).__name__)


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_native), encoding="utf-8")


def safe_divide(numerator, denominator):
    if isinstance(denominator, pd.Series):
        return numerator.div(denominator.replace(0, np.nan)).fillna(0)
    return 0.0 if denominator == 0 else numerator / denominator


def chronological_boundaries(dates: pd.Series, train_q: float = 0.70, valid_q: float = 0.85):
    ordered = pd.Series(dates).dropna().sort_values()
    return ordered.quantile(train_q), ordered.quantile(valid_q)


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    dt = pd.to_datetime(result["order_date"], errors="coerce")
    result["order_week"] = dt.dt.to_period("W").dt.start_time
    result["order_month_key"] = dt.dt.to_period("M").astype(str)
    result["quarter"] = dt.dt.quarter
    result["weekday"] = dt.dt.dayofweek
    result["week_of_year"] = dt.dt.isocalendar().week.astype("int16")
    result["month_sin"] = np.sin(2 * np.pi * dt.dt.month / 12)
    result["month_cos"] = np.cos(2 * np.pi * dt.dt.month / 12)
    return result


def audit_csv(path: Path, chunk_size: int = 100_000) -> dict:
    header = pd.read_csv(path, nrows=0).columns.tolist()
    missing = pd.Series(0, index=header, dtype="int64")
    dtype_examples: dict[str, str] = {}
    cardinality_sets: dict[str, set] = {c: set() for c in header}
    cardinality_capped: set[str] = set()
    total = 0
    duplicate_hashes: set[int] = set()
    duplicate_count = 0
    for chunk in pd.read_csv(path, chunksize=chunk_size, low_memory=False):
        total += len(chunk)
        missing += chunk.isna().sum()
        for col in header:
            dtype_examples.setdefault(col, str(chunk[col].dtype))
            if col not in cardinality_capped:
                vals = chunk[col].dropna().unique()
                remaining = 10_001 - len(cardinality_sets[col])
                if remaining > 0:
                    cardinality_sets[col].update(vals[:remaining].tolist())
                if len(cardinality_sets[col]) >= 10_001 or len(vals) > remaining:
                    cardinality_capped.add(col)
                    cardinality_sets[col].clear()
        hashes = pd.util.hash_pandas_object(chunk, index=False).astype("uint64")
        for item in hashes:
            value = int(item)
            if value in duplicate_hashes:
                duplicate_count += 1
            else:
                duplicate_hashes.add(value)
    columns = []
    for col in header:
        card = ">10,000" if col in cardinality_capped else len(cardinality_sets[col])
        columns.append({
            "name": col,
            "dtype_observed": dtype_examples[col],
            "missing_count": int(missing[col]),
            "missing_pct": round(float(missing[col] / total * 100), 3),
            "cardinality": card,
        })
    return {
        "source_file": path.name,
        "rows": total,
        "columns_count": len(header),
        "duplicate_rows": duplicate_count,
        "cardinality_note": "Exact up to 10,000 distinct values; higher cardinality is capped.",
        "columns": columns,
    }


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, usecols=MODEL_COLUMNS, low_memory=False)
    data["order_date"] = pd.to_datetime(data["order_date"], errors="coerce")
    data["account_creation_date"] = pd.to_datetime(data["account_creation_date"], errors="coerce")
    data = add_time_features(data)
    data["account_age_days"] = (data["order_date"] - data["account_creation_date"]).dt.days.clip(lower=0)
    data["is_returned"] = data["order_status"].eq("Returned").astype("int8")
    data["has_support_ticket"] = data["support_ticket_created"].eq("Yes").astype("int8")
    data["is_delivered"] = data["delivery_status"].eq("Delivered").astype("int8")
    data["high_fraud_signal"] = data["fraud_risk_score"].ge(80).astype("int8")
    return data


def quality_checks(data: pd.DataFrame) -> dict:
    numeric = data.select_dtypes(include="number")
    outliers = {}
    for col in numeric.columns:
        q1, q3 = numeric[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if not np.isfinite(iqr) or iqr == 0:
            count = 0
        else:
            count = int(((numeric[col] < q1 - 1.5 * iqr) | (numeric[col] > q3 + 1.5 * iqr)).sum())
        outliers[col] = {"count": count, "pct": round(count / len(data) * 100, 3)}
    expected_profit = data["total_price_usd"] - data["cost_usd"]
    expected_discount = data["unit_price_usd"] * data["quantity"] * data["discount_percent"] / 100
    invalid = {
        "order_date_missing": int(data["order_date"].isna().sum()),
        "negative_total_price": int(data["total_price_usd"].lt(0).sum()),
        "negative_quantity": int(data["quantity"].lt(0).sum()),
        "discount_outside_0_100": int((~data["discount_percent"].between(0, 100)).sum()),
        "delivery_days_negative": int(data["delivery_days"].lt(0).sum()),
        "profit_formula_mismatch_gt_1_cent": int((expected_profit.sub(data["profit_usd"]).abs() > 0.011).sum()),
        "discount_formula_mismatch_gt_2_cents": int((expected_discount.sub(data["discount_amount_usd"]).abs() > 0.021).sum()),
        "shipping_country_mismatch": int(data["country"].ne(data["shipping_country"]).sum()),
    }
    leakage = {
        "excluded_from_inactivity_model": [
            "total_orders_by_customer (directly signals repeat behavior)",
            "customer_id and order_id (identifiers)",
            "profit_usd, cost_usd, discount_amount_usd (post-outcome arithmetic)",
            "order_status and return_reason (post-order outcomes)",
        ],
        "fraud_risk_score_use": "Used only as an operational signal, never presented as observed fraud ground truth.",
        "dataset_warning": "Customer and product identifiers are nearly unique; retention estimates are demonstrative and not production-valid.",
    }
    return {"invalid_records": invalid, "iqr_outliers": outliers, "leakage_review": leakage}


def business_summary(data: pd.DataFrame) -> dict:
    monthly = data.groupby("order_month_key", observed=True).agg(
        orders=("order_id", "nunique"), revenue=("total_price_usd", "sum"),
        profit=("profit_usd", "sum"), returns=("is_returned", "mean"),
    ).reset_index()
    monthly["margin_pct"] = safe_divide(monthly["profit"], monthly["revenue"]) * 100

    def grouped(keys):
        result = data.groupby(keys, observed=True).agg(
            orders=("order_id", "nunique"), revenue=("total_price_usd", "sum"),
            profit=("profit_usd", "sum"), avg_discount=("discount_percent", "mean"),
            return_rate=("is_returned", "mean"), support_rate=("has_support_ticket", "mean"),
            avg_delivery_days=("delivery_days", "mean"), avg_rating=("rating", "mean"),
            high_fraud_signal_rate=("high_fraud_signal", "mean"),
        ).reset_index()
        result["margin_pct"] = safe_divide(result["profit"], result["revenue"]) * 100
        return result

    country = grouped(["country"])
    category = grouped(["category"])
    country_category = grouped(["country", "category"])
    product = grouped(["product_name"])
    campaign = grouped(["campaign_source"])
    fulfillment = grouped(["warehouse_location", "shipping_method"])
    payment = grouped(["payment_method", "device_type"])

    totals = {
        "rows": int(len(data)),
        "orders": int(data["order_id"].nunique()),
        "customers": int(data["customer_id"].nunique()),
        "countries": int(data["country"].nunique()),
        "revenue": round(float(data["total_price_usd"].sum()), 2),
        "profit": round(float(data["profit_usd"].sum()), 2),
        "margin_pct": round(float(data["profit_usd"].sum() / data["total_price_usd"].sum() * 100), 2),
        "return_rate": round(float(data["is_returned"].mean() * 100), 2),
        "support_rate": round(float(data["has_support_ticket"].mean() * 100), 2),
        "avg_delivery_days": round(float(data["delivery_days"].mean()), 2),
        "date_start": data["order_date"].min().date().isoformat(),
        "date_end": data["order_date"].max().date().isoformat(),
    }
    return {
        "totals": totals,
        "monthly": monthly.round(4).to_dict("records"),
        "countries": country.round(4).sort_values("profit", ascending=False).to_dict("records"),
        "categories": category.round(4).sort_values("profit", ascending=False).to_dict("records"),
        "country_category": country_category.round(4).to_dict("records"),
        "products": product.round(4).sort_values("profit", ascending=False).to_dict("records"),
        "campaigns": campaign.round(4).sort_values("profit", ascending=False).to_dict("records"),
        "fulfillment": fulfillment.round(4).to_dict("records"),
        "payment_device": payment.round(4).to_dict("records"),
    }


def _classification_metrics(y_true, probability, threshold=0.5):
    prediction = (probability >= threshold).astype(int)
    order = np.argsort(-probability)
    top_n = max(1, int(len(order) * 0.10))
    prevalence = float(np.mean(y_true))
    lift = float(np.mean(np.asarray(y_true)[order[:top_n]]) / prevalence) if prevalence else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probability)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probability)), 4),
        "recall_at_0_5": round(float(recall_score(y_true, prediction, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probability)), 4),
        "top_decile_lift": round(lift, 4),
        "positive_rate": round(prevalence, 4),
    }


def train_inactivity_model(data: pd.DataFrame, output_dir: Path, max_rows: int = 250_000) -> dict:
    ordered = data.sort_values(["customer_id", "order_date"])
    first = ordered.groupby("customer_id", observed=True, sort=False).first().reset_index()
    last = ordered.groupby("customer_id", observed=True, sort=False)["order_date"].max().rename("last_order_date")
    counts = ordered.groupby("customer_id", observed=True, sort=False).size().rename("observed_orders")
    frame = first.merge(last, on="customer_id").merge(counts, on="customer_id")
    cutoff = data["order_date"].max() - pd.Timedelta(days=90)
    frame = frame[frame["order_date"] <= cutoff].copy()
    frame["repeat_within_90d"] = (
        frame["observed_orders"].gt(1) & frame["last_order_date"].le(frame["order_date"] + pd.Timedelta(days=90))
    ).astype(int)
    frame["inactive_90d"] = 1 - frame["repeat_within_90d"]
    if len(frame) > max_rows:
        positives = frame[frame["repeat_within_90d"].eq(1)]
        negatives = frame[frame["repeat_within_90d"].eq(0)].sample(
            n=min(max_rows - len(positives), len(frame) - len(positives)), random_state=42
        )
        frame = pd.concat([positives, negatives]).sort_values("order_date")

    train_end, valid_end = chronological_boundaries(frame["order_date"])
    train = frame[frame["order_date"] <= train_end]
    valid = frame[(frame["order_date"] > train_end) & (frame["order_date"] <= valid_end)]
    test = frame[frame["order_date"] > valid_end]
    features = NUMERIC_CUSTOMER_FEATURES + CAT_CUSTOMER_FEATURES

    logistic_pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC_CUSTOMER_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_CUSTOMER_FEATURES),
    ])
    logistic = Pipeline([
        ("preprocess", logistic_pre),
        ("model", LogisticRegression(max_iter=300, class_weight="balanced", random_state=42)),
    ])
    tree_pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_CUSTOMER_FEATURES),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), CAT_CUSTOMER_FEATURES),
    ])
    boosted = Pipeline([
        ("preprocess", tree_pre),
        ("model", HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced", random_state=42)),
    ])

    y_train = train["repeat_within_90d"]
    y_valid = valid["repeat_within_90d"]
    y_test = test["repeat_within_90d"]
    results = {}
    for name, model in [("logistic_regression", logistic), ("gradient_boosting", boosted)]:
        model.fit(train[features], y_train)
        valid_prob = model.predict_proba(valid[features])[:, 1]
        test_prob = model.predict_proba(test[features])[:, 1]
        results[name] = {
            "validation": _classification_metrics(y_valid, valid_prob),
            "test": _classification_metrics(y_test, test_prob),
        }
    chosen_name = max(results, key=lambda n: results[n]["validation"]["roc_auc"])
    chosen = logistic if chosen_name == "logistic_regression" else boosted
    joblib.dump(chosen, output_dir / "customer_repeat_model.joblib")
    test_prob = chosen.predict_proba(test[features])[:, 1]
    customer_risk = test[["customer_segment", "country", "total_price_usd"]].copy()
    customer_risk["inactivity_risk"] = 1 - test_prob
    risk_summary = customer_risk.groupby("customer_segment", observed=True).agg(
        customers=("inactivity_risk", "size"), avg_inactivity_risk=("inactivity_risk", "mean"),
        revenue_at_risk=("total_price_usd", "sum"),
    ).reset_index().sort_values("avg_inactivity_risk", ascending=False)
    return {
        "target": "repeat within 90 days (deployed score shown as 1 - repeat probability)",
        "chosen_model": chosen_name,
        "rows_used": int(len(frame)),
        "train_rows": int(len(train)), "validation_rows": int(len(valid)), "test_rows": int(len(test)),
        "train_end": train_end.isoformat(), "validation_end": valid_end.isoformat(),
        "models": results,
        "risk_segments": risk_summary.round(4).to_dict("records"),
        "limitation": "Identifiers are almost unique and repeat behavior is extremely rare. Metrics are reported honestly; this model is a benchmark, not a production retention model.",
    }


def _regression_metrics(actual, predicted):
    actual, predicted = np.asarray(actual), np.clip(np.asarray(predicted), 0, None)
    error = predicted - actual
    return {
        "mae": round(float(mean_absolute_error(actual, predicted)), 3),
        "rmse": round(float(math.sqrt(mean_squared_error(actual, predicted))), 3),
        "wape": round(float(np.abs(error).sum() / max(actual.sum(), 1) * 100), 3),
        "bias_pct": round(float(error.sum() / max(actual.sum(), 1) * 100), 3),
    }


def train_demand_model(data: pd.DataFrame, output_dir: Path) -> dict:
    weekly = data.groupby(["order_week", "country", "category"], observed=True).agg(
        demand=("order_id", "nunique"), revenue=("total_price_usd", "sum"),
        avg_discount=("discount_percent", "mean"), avg_rating=("rating", "mean"),
    ).reset_index().sort_values(["country", "category", "order_week"])
    # The source ends early in its final calendar week. Excluding incomplete
    # weeks prevents a one-day partial count from masquerading as a demand crash.
    last_complete_week = (data["order_date"].max() - pd.Timedelta(days=6)).to_period("W").start_time
    weekly = weekly[weekly["order_week"] <= last_complete_week].copy()
    grouped = weekly.groupby(["country", "category"], observed=True)
    for lag in (1, 2, 4, 8):
        weekly[f"lag_{lag}"] = grouped["demand"].shift(lag)
    weekly["rolling_4"] = grouped["demand"].transform(lambda x: x.shift(1).rolling(4).mean())
    weekly["rolling_8"] = grouped["demand"].transform(lambda x: x.shift(1).rolling(8).mean())
    week_num = weekly["order_week"].dt.isocalendar().week.astype(int)
    weekly["week_sin"] = np.sin(2 * np.pi * week_num / 52)
    weekly["week_cos"] = np.cos(2 * np.pi * week_num / 52)
    weekly = weekly.dropna().reset_index(drop=True)
    dates = weekly["order_week"].drop_duplicates().sort_values()
    train_end = dates.iloc[int(len(dates) * 0.70)]
    valid_end = dates.iloc[int(len(dates) * 0.85)]
    train = weekly[weekly["order_week"] <= train_end]
    valid = weekly[(weekly["order_week"] > train_end) & (weekly["order_week"] <= valid_end)]
    test = weekly[weekly["order_week"] > valid_end]
    numeric = ["lag_1", "lag_2", "lag_4", "lag_8", "rolling_4", "rolling_8", "avg_discount", "avg_rating", "week_sin", "week_cos"]
    categorical = ["country", "category"]
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical),
    ])
    model = Pipeline([
        ("preprocess", preprocess),
        ("model", HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, max_leaf_nodes=20, l2_regularization=1.0, random_state=42)),
    ])
    features = numeric + categorical
    model.fit(train[features], train["demand"])
    metrics = {
        "seasonal_lag4_baseline": {
            "validation": _regression_metrics(valid["demand"], valid["lag_4"]),
            "test": _regression_metrics(test["demand"], test["lag_4"]),
        },
        "gradient_boosting": {
            "validation": _regression_metrics(valid["demand"], model.predict(valid[features])),
            "test": _regression_metrics(test["demand"], model.predict(test[features])),
        },
    }
    joblib.dump(model, output_dir / "demand_forecast_model.joblib")
    latest = weekly.sort_values("order_week").groupby(["country", "category"], observed=True).tail(1).copy()
    latest["forecast"] = np.clip(model.predict(latest[features]), 0, None)
    latest["change_pct"] = safe_divide(latest["forecast"] - latest["demand"], latest["demand"]) * 100
    forecast = latest[["country", "category", "demand", "forecast", "change_pct"]].round(2)
    return {
        "grain": "weekly orders by country and category",
        "last_complete_week": last_complete_week.isoformat(),
        "train_end": train_end.isoformat(), "validation_end": valid_end.isoformat(),
        "train_rows": int(len(train)), "validation_rows": int(len(valid)), "test_rows": int(len(test)),
        "metrics": metrics,
        "next_week_forecasts": forecast.sort_values("change_pct", ascending=False).to_dict("records"),
    }


def build_recommendations(summary: dict, demand: dict) -> list[dict]:
    recs = []
    cc = pd.DataFrame(summary["country_category"])
    products = pd.DataFrame(summary["products"])
    fulfillment = pd.DataFrame(summary["fulfillment"])
    payment = pd.DataFrame(summary["payment_device"])
    forecasts = pd.DataFrame(demand["next_week_forecasts"])

    weak = cc[(cc["revenue"] >= cc["revenue"].quantile(0.70)) & (cc["margin_pct"] <= cc["margin_pct"].quantile(0.25))].sort_values("revenue", ascending=False).head(3)
    for _, row in weak.iterrows():
        recs.append({
            "priority": "High", "type": "Profit leakage", "segment": f"{row['category']} · {row['country']}",
            "evidence": f"${row['revenue']:,.0f} revenue at {row['margin_pct']:.1f}% margin with {row['avg_discount']:.1f}% average discount.",
            "impact": round(float(row["revenue"] * max(0, cc["margin_pct"].median() - row["margin_pct"]) / 100), 2),
            "action": "Audit discount and cost rules; test a lower discount band before scaling volume.", "confidence": "High",
        })
    risky_product = products[(products["return_rate"] >= products["return_rate"].quantile(0.75)) & (products["avg_rating"] <= products["avg_rating"].quantile(0.35))].sort_values("revenue", ascending=False).head(2)
    for _, row in risky_product.iterrows():
        recs.append({
            "priority": "High", "type": "Product quality", "segment": row["product_name"],
            "evidence": f"{row['return_rate']*100:.1f}% return rate, {row['avg_rating']:.2f}/5 rating, ${row['revenue']:,.0f} revenue exposed.",
            "impact": round(float(row["revenue"] * row["return_rate"]), 2),
            "action": "Review product quality, listing accuracy, and supplier performance before additional promotion.", "confidence": "High",
        })
    slow = fulfillment.sort_values(["avg_delivery_days", "support_rate"], ascending=False).head(2)
    for _, row in slow.iterrows():
        recs.append({
            "priority": "Medium", "type": "Fulfillment", "segment": f"{row['warehouse_location']} · {row['shipping_method']}",
            "evidence": f"{row['avg_delivery_days']:.1f} average delivery days and {row['support_rate']*100:.1f}% support-ticket rate.",
            "impact": round(float(row["orders"] * row["support_rate"]), 0),
            "action": "Review carrier SLA and route allocation; prioritize the highest-volume delayed lanes.", "confidence": "Medium",
        })
    fraud = payment.sort_values("high_fraud_signal_rate", ascending=False).head(2)
    for _, row in fraud.iterrows():
        recs.append({
            "priority": "Medium", "type": "Risk signal", "segment": f"{row['payment_method']} · {row['device_type']}",
            "evidence": f"{row['high_fraud_signal_rate']*100:.1f}% of orders exceed the synthetic risk-score threshold.",
            "impact": round(float(row["orders"] * row["high_fraud_signal_rate"]), 0),
            "action": "Apply step-up review to this combination; validate against real chargeback labels before automation.", "confidence": "Medium",
        })
    growth = forecasts.sort_values("change_pct", ascending=False).head(2)
    for _, row in growth.iterrows():
        recs.append({
            "priority": "Opportunity", "type": "Demand", "segment": f"{row['category']} · {row['country']}",
            "evidence": f"Next-week demand is forecast at {row['forecast']:.0f} orders, {row['change_pct']:+.1f}% versus the latest week.",
            "impact": round(float(max(0, row["forecast"] - row["demand"])), 0),
            "action": "Check stock and campaign capacity before demand arrives.", "confidence": "Model",
        })
    priority_order = {"High": 0, "Medium": 1, "Opportunity": 2}
    return sorted(recs, key=lambda x: (priority_order[x["priority"]], -float(x["impact"])))[:12]


def create_figures(summary: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)
    monthly = pd.DataFrame(summary["monthly"])
    countries = pd.DataFrame(summary["countries"]).sort_values("profit")
    categories = pd.DataFrame(summary["categories"]).sort_values("profit")

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(monthly["order_month_key"], monthly["revenue"] / 1e6, marker="o", label="Revenue")
    ax.plot(monthly["order_month_key"], monthly["profit"] / 1e6, marker="o", label="Profit")
    ax.set(title="Monthly commercial performance", ylabel="USD millions", xlabel="Month")
    ax.tick_params(axis="x", rotation=55)
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(output / "monthly_performance.png", dpi=180); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    sns.barplot(data=countries, x="profit", y="country", ax=axes[0], color="#6ee7b7")
    axes[0].set(title="Profit by country", xlabel="Profit (USD)", ylabel="")
    sns.barplot(data=categories, x="profit", y="category", ax=axes[1], color="#60a5fa")
    axes[1].set(title="Profit by category", xlabel="Profit (USD)", ylabel="")
    fig.tight_layout(); fig.savefig(output / "segment_profitability.png", dpi=180); plt.close(fig)

    cc = pd.DataFrame(summary["country_category"])
    fig, ax = plt.subplots(figsize=(9, 6))
    scatter = ax.scatter(cc["avg_discount"], cc["margin_pct"], s=np.sqrt(cc["revenue"]) * 0.4, c=cc["return_rate"], cmap="magma", alpha=0.72)
    ax.set(title="Discount, margin, and return exposure", xlabel="Average discount (%)", ylabel="Profit margin (%)")
    fig.colorbar(scatter, ax=ax, label="Return rate")
    fig.tight_layout(); fig.savefig(output / "profit_leakage_map.png", dpi=180); plt.close(fig)


def run_pipeline(csv_path: Path, project_root: Path, max_customer_rows: int = 250_000) -> dict:
    started = time.time()
    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    reports = project_root / "reports"
    models = project_root / "models"
    deploy_api = project_root / "vercel" / "api"
    reports.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    deploy_api.mkdir(parents=True, exist_ok=True)

    print("[1/7] Auditing source CSV in chunks...")
    audit = audit_csv(csv_path)
    write_json(reports / "data_audit.json", audit)
    print("[2/7] Loading modeling columns...")
    data = load_data(csv_path)
    quality = quality_checks(data)
    write_json(reports / "quality_report.json", quality)
    print("[3/7] Computing business analysis...")
    summary = business_summary(data)
    write_json(reports / "eda_summary.json", summary)
    create_figures(summary, reports / "figures")
    print("[4/7] Training leakage-safe inactivity benchmark...")
    inactivity = train_inactivity_model(data, models, max_rows=max_customer_rows)
    print("[5/7] Training demand forecast...")
    demand = train_demand_model(data, models)
    print("[6/7] Building anomaly-driven recommendations...")
    recommendations = build_recommendations(summary, demand)
    metrics = {"customer_inactivity": inactivity, "demand_forecast": demand}
    write_json(models / "metrics.json", metrics)
    deploy = {
        "product": "GlobalCommerceIQ", "model_context": "Sol", "generated_at": pd.Timestamp.utcnow().isoformat(),
        "overview": summary["totals"], "monthly": summary["monthly"], "countries": summary["countries"],
        "categories": summary["categories"], "products": summary["products"], "campaigns": summary["campaigns"],
        "fulfillment": summary["fulfillment"], "customer_risk": inactivity["risk_segments"],
        "forecast": demand["next_week_forecasts"], "recommendations": recommendations,
        "metrics": {
            "inactivity": {"chosen_model": inactivity["chosen_model"], **inactivity["models"][inactivity["chosen_model"]]["test"], "limitation": inactivity["limitation"]},
            "demand": demand["metrics"],
        },
        "methodology": {
            "source": "Synthetic Kaggle global e-commerce dataset, 1,000,123 rows.",
            "splits": "Chronological train/validation/test splits.",
            "fraud_note": "Fraud risk is a synthetic score used for triage, not a verified fraud label.",
            "raw_data_runtime": "The production application uses only compact precomputed artifacts.",
        },
    }
    write_json(deploy_api / "data.json", deploy)
    write_json(reports / "recommendations.json", recommendations)
    print("[7/7] Pipeline complete.")
    result = {"elapsed_seconds": round(time.time() - started, 2), "rows": len(data), "artifact": str(deploy_api / "data.json")}
    print(json.dumps(result, indent=2))
    return result
