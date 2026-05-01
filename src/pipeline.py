from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.data_processing import clean_appointment_data
from src.features import engineer_features


@dataclass
class PipelineResult:
    feature_df: pd.DataFrame

    @staticmethod
    def assign_risk_level(probability: float) -> str:
        """Map probabilities into business-friendly risk buckets."""
        if probability < 0.30:
            return "Low"
        if probability <= 0.60:
            return "Medium"
        return "High"


def run_prediction_pipeline(raw_df: pd.DataFrame) -> PipelineResult:
    """Clean raw data and create engineered features."""
    cleaned_df = clean_appointment_data(raw_df)
    feature_df = engineer_features(cleaned_df)
    return PipelineResult(feature_df=feature_df)
