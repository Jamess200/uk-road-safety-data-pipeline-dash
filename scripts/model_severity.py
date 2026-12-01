#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Model: given the circumstances of a collision, how likely is it to be fatal or serious?

Target
    KSI collision (collision_severity is fatal or serious) vs slight.

Features
    Road and environment (speed limit, road type, junction, light, weather, surface, area),
    timing (hour, day, month), police force, and who was involved (pedestrian, motorcycle,
    pedal cycle, goods vehicle, bus). Nothing derived from the injury outcome is used.

Evaluation
    Out-of-time: train on every year except the latest, test on the latest year.
    Two models are compared against the base rate: logistic regression and
    gradient-boosted trees. Class imbalance is handled with class weights.

Writes reports/model_report.md and two figures in reports/figures/.

Run:
    python scripts/model_severity.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from common import FIGURES, REPORTS, load_casualties, load_collisions, load_vehicles

RANDOM_STATE = 42

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

CATEGORICAL = [
    "speed_limit", "road_type", "junction_detail", "first_road_class",
    "light_conditions", "weather_conditions", "road_surface_conditions",
    "urban_or_rural_area", "day_of_week", "police_force",
]
NUMERIC = ["hour", "month", "number_of_vehicles"]
FLAGS = ["pedestrian_involved", "motorcycle_involved", "pedal_cycle_involved",
         "goods_vehicle_involved", "bus_involved"]
FEATURES = CATEGORICAL + NUMERIC + FLAGS

MOTORCYCLE_TYPES = {2, 3, 4, 5, 23, 97}
GOODS_TYPES = {19, 20, 21, 98}
BUS_TYPES = {10, 11}

READABLE = {
    "speed_limit": "Speed limit", "road_type": "Road type", "junction_detail": "Junction type",
    "first_road_class": "Road class", "light_conditions": "Light conditions",
    "weather_conditions": "Weather", "road_surface_conditions": "Road surface",
    "urban_or_rural_area": "Urban or rural", "day_of_week": "Day of week",
    "police_force": "Police force", "hour": "Hour of day", "month": "Month",
    "number_of_vehicles": "Number of vehicles", "pedestrian_involved": "Pedestrian involved",
    "motorcycle_involved": "Motorcycle involved", "pedal_cycle_involved": "Pedal cycle involved",
    "goods_vehicle_involved": "Goods vehicle involved", "bus_involved": "Bus involved",
}


def build_dataset() -> pd.DataFrame:
    """One row per collision with the model features and the KSI target."""
    acc = load_collisions()
    veh = load_vehicles()
    cas = load_casualties()

    def involved(df: pd.DataFrame, mask: pd.Series) -> set:
        return set(df.loc[mask.fillna(False), "collision_index"])

    flags = {
        "pedestrian_involved": involved(cas, cas["casualty_class"] == 3),
        "motorcycle_involved": involved(veh, veh["vehicle_type"].isin(MOTORCYCLE_TYPES)),
        "pedal_cycle_involved": involved(veh, veh["vehicle_type"] == 1),
        "goods_vehicle_involved": involved(veh, veh["vehicle_type"].isin(GOODS_TYPES)),
        "bus_involved": involved(veh, veh["vehicle_type"].isin(BUS_TYPES)),
    }
    for name, ids in flags.items():
        acc[name] = acc["collision_index"].isin(ids).astype(int)

    data = acc[["collision_index", "collision_year", "is_ksi"] + FEATURES].copy()
    # Missing categories become their own level (-1); missing numerics take the median.
    for col in CATEGORICAL:
        data[col] = data[col].astype("Int64").fillna(-1).astype(int)
    for col in NUMERIC:
        data[col] = data[col].astype(float).fillna(data[col].astype(float).median())
    data["is_ksi"] = data["is_ksi"].astype(int)
    return data


def evaluate(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    # Of the 10% of collisions the model rates riskiest, what share really were KSI?
    cutoff = np.quantile(probs, 0.9)
    top_decile_rate = y_test[probs >= cutoff].mean()
    return {
        "model": name,
        "probs": probs,
        "roc_auc": roc_auc_score(y_test, probs),
        "average_precision": average_precision_score(y_test, probs),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "top_decile_rate": top_decile_rate,
    }


def style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, colors=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    data = build_dataset()
    test_year = int(data["collision_year"].max())
    train = data[data["collision_year"] < test_year]
    test = data[data["collision_year"] == test_year]
    X_train, y_train = train[FEATURES], train["is_ksi"]
    X_test, y_test = test[FEATURES], test["is_ksi"]
    base_rate = y_test.mean()
    print(f"Train: {len(train):,} collisions ({train['collision_year'].min()} to {train['collision_year'].max()})")
    print(f"Test:  {len(test):,} collisions ({test_year}), KSI share {base_rate:.1%}")

    # ---- Logistic regression: one-hot categories, scaled numerics ----
    logreg = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ], remainder="passthrough")),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    logreg.fit(X_train, y_train)

    # ---- Gradient-boosted trees: categories handled natively ----
    boosted = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ], remainder="passthrough", verbose_feature_names_out=False)),
        ("model", HistGradientBoostingClassifier(
            categorical_features=list(range(len(CATEGORICAL))),
            class_weight="balanced", learning_rate=0.1, max_iter=300,
            early_stopping=True, validation_fraction=0.1, random_state=RANDOM_STATE,
        )),
    ])
    boosted.fit(X_train, y_train)

    results = [
        evaluate("Logistic regression", logreg, X_test, y_test),
        evaluate("Gradient-boosted trees", boosted, X_test, y_test),
    ]
    for r in results:
        print(f"{r['model']}: ROC-AUC {r['roc_auc']:.3f} | average precision {r['average_precision']:.3f} | "
              f"precision {r['precision']:.3f} | recall {r['recall']:.3f} | top-decile KSI rate {r['top_decile_rate']:.1%}")

    FIGURES.mkdir(parents=True, exist_ok=True)

    # ---- Figure: ROC and precision-recall curves ----
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for r, colour in zip(results, [BLUE, ORANGE]):
        fpr, tpr, _ = roc_curve(y_test, r["probs"])
        ax_roc.plot(fpr, tpr, color=colour, linewidth=2, label=f"{r['model']} (AUC {r['roc_auc']:.2f})")
        precision, recall, _ = precision_recall_curve(y_test, r["probs"])
        ax_pr.plot(recall, precision, color=colour, linewidth=2,
                   label=f"{r['model']} (AP {r['average_precision']:.2f})")
    ax_roc.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="No skill")
    ax_pr.axhline(base_rate, color=MUTED, linewidth=1, linestyle="--", label=f"Base rate ({base_rate:.2f})")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate")
    ax_pr.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1))
    ax_roc.set_title("ROC curve", loc="left", fontweight="bold", color=INK)
    ax_pr.set_title("Precision-recall curve", loc="left", fontweight="bold", color=INK)
    for ax in (ax_roc, ax_pr):
        style(ax)
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"Predicting fatal or serious collisions, tested on {test_year}", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "model_roc_pr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure: permutation importance of the boosted model on a test sample ----
    sample = test.sample(n=min(30_000, len(test)), random_state=RANDOM_STATE)
    importance = permutation_importance(
        boosted, sample[FEATURES], sample["is_ksi"], scoring="roc_auc",
        n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1,
    )
    ranked = (pd.Series(importance.importances_mean, index=[READABLE[f] for f in FEATURES])
                .sort_values(ascending=False).head(10).sort_values())
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(ranked.index, ranked.values, color=BLUE, height=0.55)
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled", color=MUTED)
    ax.set_title("What the gradient-boosted model relies on most", loc="left", fontweight="bold", color=INK)
    style(ax)
    ax.yaxis.grid(False)
    fig.savefig(FIGURES / "model_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- Report ----
    lines = [
        "# Severity model report",
        "",
        "Question: given the circumstances of a collision, how likely is it to be fatal or serious?",
        "",
        f"- Training data: {len(train):,} collisions, {train['collision_year'].min()} to {train['collision_year'].max()}",
        f"- Test data: {len(test):,} collisions from {test_year} (never seen in training)",
        f"- Share of test collisions that were fatal or serious (the base rate): {base_rate:.1%}",
        "",
        "| Model | ROC-AUC | Average precision | Precision at 0.5 | Recall at 0.5 | KSI rate in riskiest 10% |",
        "|---|---|---|---|---|---|",
        f"| Base rate (no model) | 0.500 | {base_rate:.3f} | - | - | {base_rate:.1%} |",
    ]
    for r in results:
        lines.append(f"| {r['model']} | {r['roc_auc']:.3f} | {r['average_precision']:.3f} | "
                     f"{r['precision']:.3f} | {r['recall']:.3f} | {r['top_decile_rate']:.1%} |")
    lines += [
        "",
        "## Most important features (gradient-boosted model)",
        "",
        "| Feature | Drop in ROC-AUC when shuffled |",
        "|---|---|",
    ]
    for feature, value in ranked.sort_values(ascending=False).items():
        lines.append(f"| {feature} | {value:.4f} |")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "model_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {REPORTS / 'model_report.md'} and figures in {FIGURES}")


if __name__ == "__main__":
    main()
