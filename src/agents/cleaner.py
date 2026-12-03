
import pandas as pd
import numpy as np

from pandas.api.types import (
    is_numeric_dtype,
    is_bool_dtype,
    is_datetime64_any_dtype,
)


def detect_column_type(series: pd.Series) -> str:
    """
    Detect the broad type of a column.
    """

    if is_bool_dtype(series):
        return "boolean"

    if is_datetime64_any_dtype(series):
        return "datetime"

    if is_numeric_dtype(series):

        unique_count = series.nunique(dropna=True)

        # Potential identifier detection is deliberately conservative.
        if (
            unique_count == len(series.dropna())
            and unique_count > 20
            and unique_count / max(len(series), 1) > 0.8
        ):
            return "possible_identifier"

        return "numeric"

    if series.dtype == "object" or isinstance(
        series.dtype, pd.StringDtype
    ):

        return "categorical_or_text"

    if isinstance(series.dtype, pd.CategoricalDtype):
        return "categorical"

    return "other"


def cleaning_strategy_agent(
    df: pd.DataFrame,
    findings: dict
) -> dict:
    """
    Dataset-independent cleaning planner.

    Works with arbitrary structured Pandas DataFrames.

    It only generates recommendations and proposed operations.
    It never modifies the original DataFrame.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a Pandas DataFrame.")

    if not isinstance(findings, dict):
        raise TypeError("Findings must be a dictionary.")

    recommendations = []
    proposed_operations = []

    missing_values = findings.get(
        "missing_values", {}
    )

    # --------------------------------------------------
    # DYNAMIC COLUMN ANALYSIS
    # --------------------------------------------------

    for column in df.columns:

        series = df[column]

        column_type = detect_column_type(series)

        missing_count = int(series.isna().sum())

        # ----------------------------------------------
        # MISSING VALUE HANDLING
        # ----------------------------------------------

        if missing_count > 0:

            percentage = (
                missing_count / len(df) * 100
                if len(df) else 0
            )

            operation = None

            # Numeric column
            if column_type == "numeric":

                valid_values = series.dropna()

                if not valid_values.empty:

                    median_value = valid_values.median()

                    if pd.notna(median_value):

                        operation = {
                            "action": "fill_missing",
                            "column": column,
                            "value": median_value.item()
                            if isinstance(median_value, np.generic)
                            else median_value,
                        }

                        strategy = "median imputation"

            # Boolean column
            elif column_type == "boolean":

                modes = series.mode(dropna=True)

                if not modes.empty:

                    value = modes.iloc[0]

                    operation = {
                        "action": "fill_missing",
                        "column": column,
                        "value": bool(value),
                    }

                    strategy = "mode imputation"

            # Categorical column
            elif column_type in (
                "categorical",
                "categorical_or_text"
            ):

                modes = series.mode(dropna=True)

                # Use mode only when a meaningful mode exists.
                if not modes.empty:

                    value = modes.iloc[0]

                    if pd.api.types.is_scalar(value):

                        operation = {
                            "action": "fill_missing",
                            "column": column,
                            "value": value,
                        }

                        strategy = "mode imputation"

            # Datetime column
            elif column_type == "datetime":

                valid_values = series.dropna()

                if not valid_values.empty:

                    median_timestamp = valid_values.median()

                    operation = {
                        "action": "fill_missing",
                        "column": column,
                        "value": median_timestamp.isoformat(),
                    }

                    strategy = "median timestamp imputation"

            if operation is not None:

                operation_id = (
                    f"fill_missing_{len(proposed_operations) + 1}"
                )

                operation["operation_id"] = operation_id

                proposed_operations.append(operation)

                recommendations.append({
                    "operation_id": operation_id,
                    "column": str(column),
                    "column_type": column_type,
                    "issue": (
                        f"{missing_count} missing values "
                        f"({percentage:.2f}%)."
                    ),
                    "recommended_action": strategy,
                    "reason": (
                        f"Selected based on detected "
                        f"column type: {column_type}."
                    ),
                    "risk": (
                        "Imputation changes missing values "
                        "and may introduce statistical bias."
                    ),
                })

            else:

                recommendations.append({
                    "operation_id": None,
                    "column": str(column),
                    "column_type": column_type,
                    "issue": (
                        f"{missing_count} missing values "
                        f"({percentage:.2f}%)."
                    ),
                    "recommended_action": (
                        "Manual review required."
                    ),
                    "reason": (
                        "No safe automatic strategy "
                        "could be selected."
                    ),
                    "risk": (
                        "Automatic imputation may destroy "
                        "meaningful information."
                    ),
                })

        # ----------------------------------------------
        # CONSTANT COLUMN DETECTION
        # ----------------------------------------------

        if (
            len(df) > 0
            and series.nunique(dropna=False) <= 1
        ):

            recommendations.append({
                "operation_id": None,
                "column": str(column),
                "column_type": column_type,
                "issue": "Constant column detected.",
                "recommended_action": (
                    "Review whether the column is useful."
                ),
                "reason": (
                    "The column contains no meaningful variation."
                ),
                "risk": (
                    "Dropping the column may remove "
                    "important domain information."
                ),
            })

    # --------------------------------------------------
    # DUPLICATE DETECTION
    # --------------------------------------------------

    duplicate_count = int(
        findings.get("duplicate_rows", 0)
    )

    if duplicate_count > 0:

        operation_id = "drop_exact_duplicates"

        proposed_operations.append({
            "operation_id": operation_id,
            "action": "drop_exact_duplicates",
        })

        recommendations.append({
            "operation_id": operation_id,
            "column": None,
            "issue": (
                f"{duplicate_count} duplicate rows detected."
            ),
            "recommended_action": (
                "Remove exact duplicate rows."
            ),
            "reason": (
                "Exact duplicates can distort analysis."
            ),
            "risk": (
                "Repeated records may sometimes be legitimate."
            ),
        })

    # --------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------

    return {
        "status": "ready_for_review",

        "dataset_shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
        },

        "summary": (
            f"Generated {len(proposed_operations)} "
            "proposed operations."
        ),

        "recommendations": recommendations,

        "proposed_operations": proposed_operations,

        "requires_human_approval": True,

        "original_dataset_modified": False,
    }
