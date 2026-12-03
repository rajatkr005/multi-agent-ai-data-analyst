
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest


def detect_iqr_outliers(df, column):
    """Detect outliers in one numeric column using IQR."""

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' must be numeric.")

    series = df[column].dropna()

    if series.empty:
        raise ValueError(f"Column '{column}' has no valid values.")

    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = series[
        (series < lower_bound) | (series > upper_bound)
    ]

    return {
        "column": column,
        "method": "IQR",
        "lower_bound": float(lower_bound),
        "upper_bound": float(upper_bound),
        "outlier_count": int(len(outliers)),
        "outlier_percentage": round(
            len(outliers) / len(series) * 100, 2
        ),
        "outlier_values": outliers.head(20).tolist(),
        "total_valid_values": int(len(series)),
    }



def detect_isolation_forest(
    df,
    contamination=0.05,
    exclude_columns=None,
):
    """Detect multivariate numerical anomalies."""

    exclude_columns = exclude_columns or []

    # Automatically identify common ID columns.
    id_columns = [
        column
        for column in df.columns
        if (
            column.lower() in [
                "id",
                "passengerid",
                "customerid",
                "userid",
                "orderid",
                "transactionid",
            ]
            or column.lower().endswith("_id")
        )
    ]

    # Exclude identifiers and explicitly excluded columns.
    excluded = set(id_columns + exclude_columns)

    numeric_df = df.select_dtypes(
        include="number"
    ).drop(
        columns=list(excluded.intersection(df.columns)),
        errors="ignore",
    )

    if numeric_df.empty:
        raise ValueError("No eligible numeric columns found.")

    # Remove constant columns.
    numeric_df = numeric_df.loc[
        :, numeric_df.nunique(dropna=True) > 1
    ]

    if numeric_df.empty:
        raise ValueError("No varying numeric columns available.")

    # Handle infinity and missing values.
    numeric_df = numeric_df.replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(numeric_df) < 10:
        raise ValueError(
            "At least 10 complete numerical rows are required."
        )

    if not 0 < contamination <= 0.5:
        raise ValueError("Invalid contamination value.")

    model = IsolationForest(
        contamination=contamination,
        random_state=42,
    )

    predictions = model.fit_predict(numeric_df)

    anomaly_mask = predictions == -1

    anomalies = numeric_df.loc[anomaly_mask]

    return {
        "method": "Isolation Forest",
        "excluded_columns": list(excluded),
        "numeric_columns": numeric_df.columns.tolist(),
        "total_rows_analyzed": int(len(numeric_df)),
        "anomaly_count": int(anomaly_mask.sum()),
        "anomaly_percentage": round(
            anomaly_mask.mean() * 100, 2
        ),
        "anomaly_indices": anomalies.index.tolist()[:20],
        "anomaly_records": anomalies.head(20).to_dict(
            orient="records"
        ),
        "interpretation": (
            "These records are statistically unusual, "
            "not necessarily incorrect."
        ),
    }


def detect_data_quality_anomalies(df):
    """Inspect common data quality issues."""

    missing = df.isnull().sum()

    constant_columns = [
        column
        for column in df.columns
        if df[column].nunique(dropna=False) <= 1
    ]

    return {
        "dataset_shape": df.shape,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {
            column: int(count)
            for column, count in missing.items()
            if count > 0
        },
        "constant_columns": constant_columns,
    }
