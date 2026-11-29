"""Date-based stockout evaluation. Run with the project's requirements installed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from feature_engineering import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

KEYS = ["Store ID", "Product ID"]
TARGET = "stockout_within_7_days"


def prepare(path):
    data = pd.read_csv(path, parse_dates=["Date"]).sort_values(KEYS + ["Date"])
    data = data.reset_index(drop=True)
    grouped = data.groupby(KEYS, sort=False)
    if not grouped["Date"].diff().dropna().eq(pd.Timedelta(days=1)).all():
        raise ValueError("Expected one consecutive daily record per product and store.")
    data["sales_velocity"] = grouped["Units Sold"].transform(
        lambda values: values.shift().rolling(7, min_periods=3).mean()
    )
    data["demand_variability"] = grouped["Units Sold"].transform(
        lambda values: values.shift().rolling(7, min_periods=3).std()
    )
    data["lead_time_days"] = 3.0
    data["day_of_week"] = data["Date"].dt.dayofweek
    data["month"] = data["Date"].dt.month
    data = data.rename(columns={
        "Inventory Level": "current_stock", "Holiday/Promotion": "promotion_status",
        "Price": "price", "Discount": "discount", "Category": "category",
        "Region": "region", "Weather Condition": "weather_condition", "Seasonality": "seasonality",
    })
    data["same_day_proxy"] = (data["current_stock"] <= data["Units Sold"]).astype(int)
    grouped = data.groupby(KEYS, sort=False)
    for window in (7, 28):
        data[f"prior_proxy_rate_{window}"] = grouped["same_day_proxy"].transform(
            lambda values: values.shift().rolling(window, min_periods=3).mean()
        )
    data["stock_to_prior_sales"] = data["current_stock"] / data["sales_velocity"].clip(lower=1)
    data["label_end"] = grouped["Date"].shift(-7)
    data[TARGET] = pd.concat(
        [grouped["same_day_proxy"].shift(-days).eq(1) for days in range(1, 8)], axis=1
    ).any(axis=1).astype(int)
    return data.dropna(subset=["label_end"])


def periods(data):
    dates = data["Date"].sort_values().unique()
    validation_start = dates[int(len(dates) * 0.65)]
    test_start = dates[int(len(dates) * 0.80)]
    return {
        "train": data[data["label_end"] < validation_start],
        "validation": data[(data["Date"] >= validation_start) & (data["label_end"] < test_start)],
        "test": data[data["Date"] >= test_start],
    }


def pipeline(model, history):
    numeric = list(NUMERIC_FEATURES)
    categories = list(CATEGORICAL_FEATURES)
    if history:
        numeric += ["prior_proxy_rate_7", "prior_proxy_rate_28", "stock_to_prior_sales"]
        categories += KEYS
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", OneHotEncoder(handle_unknown="ignore"), categories),
    ])
    return make_pipeline(transformer, model)


def threshold_for_f1(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    denominator = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)
    # Prefer the higher cutoff if validation F1 ties.
    index = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[index])


def metrics(labels, scores, threshold):
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": threshold, "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, scores),
        "average_precision": average_precision_score(labels, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("retail_store_inventory.csv"))
    parser.add_argument("--output", type=Path, default=Path("chronological_evaluation.json"))
    args = parser.parse_args()
    split = periods(prepare(args.data))
    train, validation, test = (split[name] for name in ("train", "validation", "test"))
    models = [
        ("Logistic Regression, original features",
         LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), False),
        ("Logistic Regression, history features",
         LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42), True),
        ("Decision Tree, history features",
         DecisionTreeClassifier(max_depth=5, min_samples_leaf=60,
                                class_weight="balanced", random_state=42), True),
        ("Random Forest, history features",
         RandomForestClassifier(n_estimators=100, max_depth=9, min_samples_leaf=20,
                                class_weight="balanced", n_jobs=4, random_state=42), True),
    ]
    results, validation_scores = [], {}
    for name, estimator, history in models:
        model = pipeline(estimator, history).fit(train, train[TARGET])
        val_scores = model.predict_proba(validation)[:, 1]
        validation_scores[name] = val_scores
        test_scores = model.predict_proba(test)[:, 1]
        cutoff = threshold_for_f1(validation[TARGET], val_scores)
        # Exclude the score immediately below the validation alert budget, including ties.
        budget = max(1, int(0.10 * len(val_scores)))
        budget_cutoff = float(np.nextafter(np.sort(val_scores)[-budget - 1], np.inf))
        results.append({
            "name": name, "validation": metrics(validation[TARGET], val_scores, cutoff),
            "test": metrics(test[TARGET], test_scores, cutoff),
            "test_at_default": metrics(test[TARGET], test_scores, 0.5),
            "validation_at_budget": metrics(validation[TARGET], val_scores, budget_cutoff),
            "test_at_budget": metrics(test[TARGET], test_scores, budget_cutoff),
        })
    chosen = max(results, key=lambda row: row["validation"]["average_precision"])["name"]
    report = {
        "periods": {name: {"start": str(frame["Date"].min().date()),
                           "end": str(frame["Date"].max().date()),
                           "rows": len(frame), "positives": int(frame[TARGET].sum())}
                    for name, frame in split.items()},
        "selected_by_validation_average_precision": chosen, "models": results,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame({"label": validation[TARGET].to_numpy(), "score": validation_scores[chosen]}).to_csv(
        args.output.with_name("chronological_validation_scores.csv"), index=False
    )


if __name__ == "__main__":
    main()
