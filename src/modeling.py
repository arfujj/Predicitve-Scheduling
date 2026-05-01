from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class ModelData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_full: pd.DataFrame


def prepare_model_data(feature_df: pd.DataFrame) -> ModelData:
    """Split engineered data into train and test sets."""
    feature_columns = [
        "appointment_type",
        "previous_visits",
        "previous_no_shows",
        "lead_time_days",
        "appointment_day_of_week",
        "appointment_month",
        "appointment_hour",
        "previous_no_show_rate",
    ]

    X = feature_df[feature_columns].copy()
    y = feature_df["no_show"].copy()

    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify,
    )

    return ModelData(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_full=X,
    )


def build_preprocessor() -> ColumnTransformer:
    """Create the shared preprocessing logic for all models."""
    numeric_features = [
        "previous_visits",
        "previous_no_shows",
        "lead_time_days",
        "appointment_month",
        "appointment_hour",
        "previous_no_show_rate",
    ]
    categorical_features = ["appointment_type", "appointment_day_of_week"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def train_models(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Train the requested classification models."""
    preprocessor = build_preprocessor()

    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_split=4,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def evaluate_models(models: dict, X_test: pd.DataFrame, y_test: pd.Series):
    """Evaluate each model and select the best one by ROC-AUC."""
    evaluation_results = {}

    for name, model in models.items():
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        evaluation_results[name] = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities)
            if y_test.nunique() > 1
            else 0.5,
            "confusion_matrix": confusion_matrix(y_test, predictions),
        }

    metrics_df = (
        pd.DataFrame(evaluation_results)
        .T.reset_index()
        .rename(columns={"index": "model"})
    )
    metrics_df = metrics_df[["model", "accuracy", "precision", "recall", "roc_auc"]]
    metrics_df = metrics_df.sort_values("roc_auc", ascending=False).reset_index(drop=True)

    best_model_name = metrics_df.loc[0, "model"]
    return evaluation_results, metrics_df, best_model_name
