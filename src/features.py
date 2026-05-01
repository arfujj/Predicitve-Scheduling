from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create model-ready features from cleaned appointment data."""
    feature_df = df.copy()

    feature_df["lead_time_days"] = (
        feature_df["appointment_date"] - feature_df["booking_date"]
    ).dt.days
    feature_df["lead_time_days"] = feature_df["lead_time_days"].clip(lower=0)

    feature_df["appointment_day_of_week"] = feature_df["appointment_date"].dt.day_name()
    feature_df["appointment_month"] = feature_df["appointment_date"].dt.month
    feature_df["appointment_hour"] = feature_df["appointment_time"].dt.hour

    visits_denominator = feature_df["previous_visits"].replace(0, np.nan)
    feature_df["previous_no_show_rate"] = (
        feature_df["previous_no_shows"] / visits_denominator
    ).fillna(0.0)
    feature_df["previous_no_show_rate"] = feature_df["previous_no_show_rate"].clip(0, 1)

    return feature_df
