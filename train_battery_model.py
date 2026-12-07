import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from battery_prediction import BATTERY_MODEL_FEATURES


DATA_PATH = Path("data/ev_battery_failure_dataset_cleaned.csv")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
TARGET = "battery_failure"
GROUP_COLUMN = "vehicle_id"


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    required_columns = {*BATTERY_MODEL_FEATURES, TARGET, GROUP_COLUMN}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "The battery dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    if df[TARGET].isna().any():
        raise ValueError(f"{TARGET} contains missing labels.")
    if df[GROUP_COLUMN].isna().any():
        raise ValueError(f"{GROUP_COLUMN} contains missing vehicle IDs.")

    labels = pd.to_numeric(df[TARGET], errors="raise")
    if not set(labels.unique()).issubset({0, 1}) or labels.nunique() != 2:
        raise ValueError(f"{TARGET} must contain both binary labels 0 and 1.")

    features = df[list(BATTERY_MODEL_FEATURES)].apply(
        pd.to_numeric,
        errors="raise",
    )
    features = features.replace([np.inf, -np.inf], np.nan)
    return df, features, labels.astype(int), df[GROUP_COLUMN]


def split_by_vehicle(features, labels, groups):
    development_indices, test_indices = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.15,
            random_state=42,
        ).split(features, labels, groups)
    )
    train_indices, validation_indices = next(
        GroupShuffleSplit(
            n_splits=1,
            test_size=0.17647058823529413,
            random_state=43,
        ).split(
            features.iloc[development_indices],
            labels.iloc[development_indices],
            groups.iloc[development_indices],
        )
    )
    train_indices = development_indices[train_indices]
    validation_indices = development_indices[validation_indices]

    for split_name, indices in (
        ("training", train_indices),
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        if labels.iloc[indices].nunique() != 2:
            raise ValueError(
                f"The {split_name} split must contain both battery failure labels."
            )

    return train_indices, validation_indices, test_indices


def build_models():
    return {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=42,
            )),
        ]),
        "Decision Tree": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", DecisionTreeClassifier(
                class_weight="balanced",
                max_depth=12,
                min_samples_leaf=20,
                random_state=42,
            )),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("classifier", RandomForestClassifier(
                n_estimators=160,
                max_depth=16,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
    }


def calculate_metrics(model, features, labels):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The trained model does not contain the battery failure class.")

    probabilities = model.predict_proba(features)[:, classes.index(1)]
    predictions = model.predict(features)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, features, labels, groups = load_dataset()
    train_indices, validation_indices, test_indices = split_by_vehicle(
        features,
        labels,
        groups,
    )
    development_indices = np.concatenate((train_indices, validation_indices))

    validation_results = {}
    models = build_models()
    for name, model in models.items():
        print(f"Training {name} for validation...")
        model.fit(features.iloc[train_indices], labels.iloc[train_indices])
        validation_results[name] = calculate_metrics(
            model,
            features.iloc[validation_indices],
            labels.iloc[validation_indices],
        )

    selected_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["f1"],
            validation_results[name]["recall"],
            validation_results[name]["roc_auc"],
        ),
    )
    selected_model = build_models()[selected_name]
    selected_model.fit(features.iloc[development_indices], labels.iloc[development_indices])
    test_metrics = calculate_metrics(
        selected_model,
        features.iloc[test_indices],
        labels.iloc[test_indices],
    )

    joblib.dump(selected_model, MODEL_DIR / "battery_failure_model.joblib")
    joblib.dump(
        list(BATTERY_MODEL_FEATURES),
        MODEL_DIR / "battery_feature_columns.joblib",
    )

    metadata = {
        "dataset": DATA_PATH.as_posix(),
        "target": TARGET,
        "rows": len(df),
        "vehicle_count": int(groups.nunique()),
        "feature_count": len(BATTERY_MODEL_FEATURES),
        "features": list(BATTERY_MODEL_FEATURES),
        "missing_feature_values": int(features.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "selection_metric": "validation_f1",
        "selected_model": selected_name,
        "validation_metrics": validation_results[selected_name],
        "test_metrics": test_metrics,
        "split_rows": {
            "training": len(train_indices),
            "validation": len(validation_indices),
            "test": len(test_indices),
        },
        "warnings": [
            "The source battery dataset is synthetic; holdout metrics do not "
            "establish real-world diagnostic performance.",
            "The model only predicts the battery_failure label. It cannot "
            "diagnose motor, drivetrain, braking, tire, or suspension failures.",
        ],
    }
    with open(OUTPUT_DIR / "battery_model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    print(f"\nSelected model by validation F1: {selected_name}")
    print("Vehicle-held-out test metrics:")
    print(json.dumps(test_metrics, indent=2))
    for warning in metadata["warnings"]:
        print(f"WARNING: {warning}")
    print("Saved the battery model, feature columns, and metadata.")


if __name__ == "__main__":
    main()
