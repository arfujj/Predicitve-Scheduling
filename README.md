# Predictive Scheduling and No-Show Analysis

This project is a beginner-friendly Streamlit app for exploring appointment data, predicting likely no-shows, and highlighting high-risk appointments.

## Project Structure

```text
Predictive Scheduling/
├── app.py
├── data/
│   └── sample_appointments.csv
├── requirements.txt
├── README.md
└── src/
    ├── __init__.py
    ├── data_processing.py
    ├── features.py
    ├── modeling.py
    └── pipeline.py
```

## Features

- Upload a CSV file with appointment data
- Clean and preprocess the dataset
- Engineer scheduling and no-show history features
- Train Logistic Regression and Random Forest models
- Compare model performance using common classification metrics
- Score appointments by no-show probability
- Show a dashboard with trends, metrics, and high-risk appointments
- Download a CSV file with model predictions

## Expected Input Columns

The uploaded CSV should contain these columns:

- `appointment_id`
- `patient_id`
- `booking_date`
- `appointment_date`
- `appointment_time`
- `appointment_type`
- `previous_visits`
- `previous_no_shows`
- `no_show`

## Setup

1. Create and activate a virtual environment.
2. Install the dependencies:

```bash
pip install -r requirements.txt
```

3. Start the Streamlit app:

```bash
streamlit run app.py
```

4. Upload your own CSV or test with `data/sample_appointments.csv`.

## Data Processing Steps

- Handle missing values
- Convert dates and times into proper data types
- Remove duplicate appointments
- Normalize categorical values such as appointment type

## Engineered Features

- `lead_time_days`
- `appointment_day_of_week`
- `appointment_month`
- `appointment_hour`
- `previous_no_show_rate`

## Model Evaluation

The app reports:

- Accuracy
- Precision
- Recall
- ROC-AUC
- Confusion matrix

## Risk Levels

- Low risk: probability less than `0.30`
- Medium risk: probability from `0.30` to `0.60`
- High risk: probability greater than `0.60`

## Notes

- The sample dataset is included for demonstration and testing.
- The app automatically picks the better-performing model based on ROC-AUC for final scoring.
- The code is intentionally modular and commented so it is easier to learn from and extend.
