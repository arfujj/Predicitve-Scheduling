from __future__ import annotations

import pandas as pd


REQUIRED_COLUMNS = [
    "appointment_id",
    "patient_id",
    "booking_date",
    "appointment_date",
    "appointment_time",
    "appointment_type",
    "previous_visits",
    "previous_no_shows",
    "no_show",
]


def validate_columns(df: pd.DataFrame) -> None:
    """Raise an error if required columns are missing."""
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Missing required columns: {missing_text}")


def normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize text columns by trimming whitespace and using title case."""
    normalized_df = df.copy()
    text_columns = ["appointment_type"]

    for column in text_columns:
        normalized_df[column] = (
            normalized_df[column]
            .fillna("Unknown")
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace("_", " ", regex=False)
            .str.title()
        )

    return normalized_df


def convert_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date, time, and numeric fields into analysis-friendly formats."""
    converted_df = df.copy()

    converted_df["booking_date"] = pd.to_datetime(
        converted_df["booking_date"], errors="coerce"
    )
    converted_df["appointment_date"] = pd.to_datetime(
        converted_df["appointment_date"], errors="coerce"
    )
    converted_df["appointment_time"] = pd.to_datetime(
        converted_df["appointment_time"], format="%H:%M", errors="coerce"
    )

    numeric_columns = ["previous_visits", "previous_no_shows", "no_show"]
    for column in numeric_columns:
        converted_df[column] = pd.to_numeric(converted_df[column], errors="coerce")

    return converted_df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing values with simple beginner-friendly defaults."""
    filled_df = df.copy()

    filled_df["appointment_type"] = filled_df["appointment_type"].fillna("Unknown")

    numeric_fill_values = {
        "previous_visits": filled_df["previous_visits"].median(),
        "previous_no_shows": filled_df["previous_no_shows"].median(),
        "no_show": filled_df["no_show"].mode().iloc[0]
        if not filled_df["no_show"].mode().empty
        else 0,
    }

    for column, fill_value in numeric_fill_values.items():
        if pd.isna(fill_value):
            fill_value = 0
        filled_df[column] = filled_df[column].fillna(fill_value)

    # Drop rows with critical missing schedule information after attempted conversion.
    filled_df = filled_df.dropna(
        subset=["appointment_id", "patient_id", "booking_date", "appointment_date"]
    )

    # If time is missing, default to 09:00 to keep the row usable.
    default_time = pd.to_datetime("09:00", format="%H:%M", errors="coerce")
    filled_df["appointment_time"] = filled_df["appointment_time"].fillna(default_time)

    return filled_df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate appointment records."""
    return df.drop_duplicates(subset=["appointment_id"]).reset_index(drop=True)


def clean_appointment_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning workflow."""
    validate_columns(df)
    cleaned_df = normalize_text_columns(df)
    cleaned_df = convert_data_types(cleaned_df)
    cleaned_df = handle_missing_values(cleaned_df)
    cleaned_df = remove_duplicates(cleaned_df)
    cleaned_df["no_show"] = cleaned_df["no_show"].astype(int).clip(0, 1)
    cleaned_df["previous_visits"] = cleaned_df["previous_visits"].astype(int).clip(lower=0)
    cleaned_df["previous_no_shows"] = (
        cleaned_df["previous_no_shows"].astype(int).clip(lower=0)
    )
    return cleaned_df
