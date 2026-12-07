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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from motor_prediction import (
    MOTOR_DTC_CODES,
    MOTOR_MODEL_FEATURES,
    prepare_motor_profile_features,
    motor_dtc_label,
)


BASE_DIR = Path(__file__).resolve().parent
PROFILE_FILES = {
    "daily": "daily_user.csv",
    "moderate": "moderate_user.csv",
    "rare": "rare_user.csv",
    "heavy": "heavy_user.csv",
}
TIMESTAMP_COLUMN = "Unnamed: 0"
DTC_COLUMN = "DTC"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_dataset():
    profile_frames = []
    profile_counts = {}
    excluded_dtc_counts = {}

    for profile_name, filename in PROFILE_FILES.items():
        path = BASE_DIR / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Required motor profile CSV is missing: {path}"
            )

        raw = pd.read_csv(path)
        required = {TIMESTAMP_COLUMN, DTC_COLUMN}
        missing = required.difference(raw.columns)
        if missing:
            raise ValueError(
                f"{filename} is missing required columns: "
                + ", ".join(sorted(missing))
            )

        timestamps = pd.to_datetime(raw[TIMESTAMP_COLUMN], errors="raise")
        if timestamps.isna().any():
            raise ValueError(f"{filename} contains missing timestamps.")
        if timestamps.duplicated().any():
            raise ValueError(f"{filename} contains duplicate timestamps.")

        labels = raw[DTC_COLUMN].map(motor_dtc_label)
        labelled = labels.notna()
        excluded_values = (
            raw.loc[~labelled, DTC_COLUMN]
            .fillna("<missing>")
            .astype(str)
            .value_counts()
        )
        for dtc_value, count in excluded_values.items():
            excluded_dtc_counts[dtc_value] = (
                excluded_dtc_counts.get(dtc_value, 0) + int(count)
            )

        labelled_rows = raw.loc[labelled].copy()
        labelled_rows["timestamp"] = timestamps.loc[labelled]
        labelled_rows["usage_profile"] = profile_name
        labelled_rows["motor_dtc_label"] = labels.loc[labelled].astype(int)
        features = prepare_motor_profile_features(labelled_rows)
        for feature in MOTOR_MODEL_FEATURES:
            labelled_rows[feature] = features[feature]

        profile_frames.append(labelled_rows)
        profile_counts[profile_name] = {
            "rows": int(len(raw)),
            "labelled_rows": int(labelled.sum()),
            "motor_dtc_rows": int((labels == 1).sum()),
            "normal_rows": int((labels == 0).sum()),
            "excluded_rows": int((~labelled).sum()),
        }

    dataset = (
        pd.concat(profile_frames, ignore_index=True)
        .sort_values(["timestamp", "usage_profile"])
        .reset_index(drop=True)
    )
    features = dataset[list(MOTOR_MODEL_FEATURES)].replace(
        [np.inf, -np.inf],
        np.nan,
    )
    labels = dataset["motor_dtc_label"].astype(int)
    profiles = dataset["usage_profile"]
    timestamps = dataset["timestamp"]

    if labels.nunique() != 2:
        raise ValueError("The labelled motor profiles must contain both classes.")

    return (
        dataset,
        features,
        labels,
        profiles,
        timestamps,
        profile_counts,
        excluded_dtc_counts,
    )


def split_by_timestamp(timestamps, labels):
    unique_timestamps = pd.Index(timestamps.unique()).sort_values()
    if len(unique_timestamps) < 3:
        raise ValueError("At least three unique timestamps are required.")

    train_end = int(len(unique_timestamps) * 0.70)
    validation_end = int(len(unique_timestamps) * 0.85)
    train_times = unique_timestamps[:train_end]
    validation_times = unique_timestamps[train_end:validation_end]
    test_times = unique_timestamps[validation_end:]

    split_indices = (
        np.flatnonzero(timestamps.isin(train_times)),
        np.flatnonzero(timestamps.isin(validation_times)),
        np.flatnonzero(timestamps.isin(test_times)),
    )
    for name, indices in zip(("training", "validation", "test"), split_indices):
        if len(indices) == 0 or labels.iloc[indices].nunique() != 2:
            raise ValueError(
                f"The {name} split must contain rows from both DTC classes."
            )

    return split_indices, {
        "training": {
            "start": str(train_times[0]),
            "end": str(train_times[-1]),
        },
        "validation": {
            "start": str(validation_times[0]),
            "end": str(validation_times[-1]),
        },
        "test": {
            "start": str(test_times[0]),
            "end": str(test_times[-1]),
        },
    }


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
        raise ValueError("The trained model does not contain the Motor DTC class.")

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
    dataset, features, labels, profiles, timestamps, profile_counts, excluded = (
        load_dataset()
    )
    (train_indices, validation_indices, test_indices), split_periods = (
        split_by_timestamp(timestamps, labels)
    )
    development_indices = np.concatenate((train_indices, validation_indices))

    validation_results = {}
    for name, model in build_models().items():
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
    selected_model.fit(
        features.iloc[development_indices],
        labels.iloc[development_indices],
    )
    test_metrics = calculate_metrics(
        selected_model,
        features.iloc[test_indices],
        labels.iloc[test_indices],
    )

    test_profiles = profiles.iloc[test_indices]
    per_profile_test_metrics = {}
    for profile_name in PROFILE_FILES:
        profile_mask = test_profiles == profile_name
        profile_indices = np.asarray(test_indices)[profile_mask.to_numpy()]
        profile_labels = labels.iloc[profile_indices]
        if profile_labels.nunique() != 2:
            raise ValueError(
                f"The {profile_name} test split must contain both DTC classes."
            )
        per_profile_test_metrics[profile_name] = calculate_metrics(
            selected_model,
            features.iloc[profile_indices],
            profile_labels,
        )

    input_ranges = {}
    training_features = features.iloc[train_indices]
    for feature in MOTOR_MODEL_FEATURES:
        values = training_features[feature].dropna()
        if values.empty:
            raise ValueError(f"The training data has no values for {feature}.")
        input_ranges[feature] = {
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "median": float(values.median()),
        }

    split_class_counts = {}
    for split_name, indices in (
        ("training", train_indices),
        ("validation", validation_indices),
        ("test", test_indices),
    ):
        split_labels = labels.iloc[indices]
        split_class_counts[split_name] = {
            "normal": int((split_labels == 0).sum()),
            "motor_dtc": int((split_labels == 1).sum()),
        }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected_model, MODEL_DIR / "motor_failure_model.joblib")
    joblib.dump(
        list(MOTOR_MODEL_FEATURES),
        MODEL_DIR / "motor_feature_columns.joblib",
    )
    joblib.dump(input_ranges, MODEL_DIR / "motor_input_ranges.joblib")

    metadata = {
        "dataset_files": list(PROFILE_FILES.values()),
        "target": "motor_dtc_label",
        "label_mapping": {
            "motor_dtc": sorted(MOTOR_DTC_CODES),
            "normal_dtc": "DTC exactly 0",
            "other_dtc": "excluded",
        },
        "rows": int(len(dataset)),
        "feature_count": len(MOTOR_MODEL_FEATURES),
        "features": list(MOTOR_MODEL_FEATURES),
        "profile_counts": profile_counts,
        "excluded_dtc_counts": excluded,
        "split_periods": split_periods,
        "split_rows": {
            "training": int(len(train_indices)),
            "validation": int(len(validation_indices)),
            "test": int(len(test_indices)),
        },
        "split_class_counts": split_class_counts,
        "selection_metric": "validation_f1",
        "selected_model": selected_name,
        "validation_metrics": validation_results[selected_name],
        "test_metrics": test_metrics,
        "per_profile_test_metrics": per_profile_test_metrics,
        "input_ranges": input_ranges,
        "warnings": [
            "The P0MR/P0MT and DTC=0 mapping was provided by the user and was "
            "not independently verified.",
            "The target is a Motor DTC label at the same timestamp, not a "
            "forecast of a future failure or a confirmed diagnosis.",
            "Metrics describe only these profile CSVs; their provenance and "
            "vehicle-level independence have not been independently verified.",
            "A high or perfect chronological holdout score within these files "
            "is not external validation on independent vehicles.",
        ],
    }
    with open(
        OUTPUT_DIR / "motor_model_metadata.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, indent=2)

    print(f"\nSelected model by validation F1: {selected_name}")
    print("Chronological test metrics:")
    print(json.dumps(test_metrics, indent=2))
    print("Per-profile chronological test metrics:")
    print(json.dumps(per_profile_test_metrics, indent=2))
    for warning in metadata["warnings"]:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
