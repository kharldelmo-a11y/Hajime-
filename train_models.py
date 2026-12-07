import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


DATA_PATH = Path("data/EV_Predictive_Maintenance_Dataset_15min.csv")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")
TARGET = "Failure_Probability"
EXCLUDED_FEATURES = {
    "Timestamp",
    TARGET,
    "RUL",
    "TTF",
    "Maintenance_Type",
    "Component_Health_Score",
}


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    required_columns = EXCLUDED_FEATURES
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            "The EVIoT dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="raise")
    df = df.sort_values("Timestamp").reset_index(drop=True)

    if df[TARGET].isna().any():
        raise ValueError(f"{TARGET} contains missing labels.")
    labels = set(df[TARGET].unique())
    if not labels.issubset({0, 1}) or len(labels) != 2:
        raise ValueError(f"{TARGET} must contain both binary labels 0 and 1.")

    feature_columns = [
        column for column in df.columns if column not in EXCLUDED_FEATURES
    ]
    features = df[feature_columns].apply(pd.to_numeric, errors="raise")
    return df, features, df[TARGET].astype(int), feature_columns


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
                min_samples_leaf=10,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            )),
        ]),
    }


def predict_failure_probability(model, features):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError("The trained model does not contain the failure class.")
    failure_index = classes.index(1)
    return model.predict_proba(features)[:, failure_index]


def calculate_metrics(model, features, labels):
    probabilities = predict_failure_probability(model, features)
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }
    return metrics, predictions


def save_confusion_matrix(name, labels, predictions):
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["No failure", "Failure"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"{name} Confusion Matrix")
    plt.tight_layout()
    filename = f"{name.lower().replace(' ', '_')}_confusion_matrix.png"
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df, features, labels, feature_columns = load_dataset()
    row_count = len(df)
    train_end = int(row_count * 0.70)
    validation_end = int(row_count * 0.85)
    if train_end == 0 or validation_end <= train_end or validation_end >= row_count:
        raise ValueError("The dataset is too small for chronological train/validation/test splits.")

    X_train, y_train = features.iloc[:train_end], labels.iloc[:train_end]
    X_validation, y_validation = (
        features.iloc[train_end:validation_end],
        labels.iloc[train_end:validation_end],
    )
    X_development, y_development = (
        features.iloc[:validation_end],
        labels.iloc[:validation_end],
    )
    X_test, y_test = features.iloc[validation_end:], labels.iloc[validation_end:]

    validation_results = {}
    for name, model in build_models().items():
        print(f"Training {name} for validation...")
        model.fit(X_train, y_train)
        metrics, _ = calculate_metrics(model, X_validation, y_validation)
        validation_results[name] = metrics

    selected_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["f1"],
            validation_results[name]["recall"],
            validation_results[name]["roc_auc"],
        ),
    )

    test_results = {}
    final_models = build_models()
    for name, model in final_models.items():
        print(f"Training {name} for the chronological test evaluation...")
        model.fit(X_development, y_development)
        metrics, predictions = calculate_metrics(model, X_test, y_test)
        test_results[name] = metrics
        save_confusion_matrix(name, y_test, predictions)
        print(f"\n{name} test metrics:")
        print(json.dumps(metrics, indent=2))
        print(classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["No failure", "Failure"],
            zero_division=0,
        ))

    selected_model = final_models[selected_name]
    selected_test_metrics = test_results[selected_name]
    warnings = []
    if selected_test_metrics["roc_auc"] < 0.55:
        warnings.append(
            "The selected model's time-based holdout ROC-AUC is near chance. "
            "Treat predictions as a software demonstration, not a reliable "
            "maintenance or safety estimate."
        )
    warnings.append(
        "The dataset has no vehicle identifier, so performance across different "
        "vehicles cannot be evaluated."
    )

    input_ranges = {
        column: {
            "minimum": float(X_development[column].min()),
            "maximum": float(X_development[column].max()),
            "median": float(X_development[column].median()),
        }
        for column in feature_columns
    }
    joblib.dump(selected_model, MODEL_DIR / "ev_failure_model.joblib")
    joblib.dump(feature_columns, MODEL_DIR / "feature_columns.joblib")
    joblib.dump(input_ranges, MODEL_DIR / "input_ranges.joblib")

    metrics_output = {
        "dataset": DATA_PATH.as_posix(),
        "target": TARGET,
        "rows": row_count,
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "excluded_columns": sorted(EXCLUDED_FEATURES),
        "duplicates": int(df.duplicated().sum()),
        "missing_values": int(df.isna().sum().sum()),
        "failure_rate": float(labels.mean()),
        "chronological_split": {
            "train_end": str(df["Timestamp"].iloc[train_end - 1]),
            "validation_start": str(df["Timestamp"].iloc[train_end]),
            "validation_end": str(df["Timestamp"].iloc[validation_end - 1]),
            "test_start": str(df["Timestamp"].iloc[validation_end]),
            "test_end": str(df["Timestamp"].iloc[-1]),
        },
        "selection_metric": "validation_f1",
        "selected_model": selected_name,
        "models": {
            name: {
                "validation": validation_results[name],
                "test": test_results[name],
            }
            for name in validation_results
        },
        "warnings": warnings,
    }
    with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics_output, file, indent=2)
    with open(OUTPUT_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump({
            "selected_model": selected_name,
            "test_metrics": selected_test_metrics,
            "warnings": warnings,
        }, file, indent=2)

    plot_data = pd.DataFrame({
        name: test_results[name]
        for name in test_results
    }).T[["precision", "recall", "f1", "roc_auc"]]
    plot_data.plot(kind="bar", figsize=(10, 6))
    plt.title("EV Failure Model Comparison (Chronological Test Set)")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=150)
    plt.close()

    print(f"\nSelected model by validation F1: {selected_name}")
    print(f"Chronological test ROC-AUC: {selected_test_metrics['roc_auc']:.3f}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    print("Saved the model, feature columns, input ranges, metrics, and charts.")


if __name__ == "__main__":
    main()
