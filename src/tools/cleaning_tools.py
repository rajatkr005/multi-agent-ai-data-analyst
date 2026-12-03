
import pandas as pd


# ==================================================
# DATA QUALITY INSPECTION
# ==================================================

def inspect_data_quality(df: pd.DataFrame) -> dict:
    """
    Inspect dataset quality:
    - Missing values
    - Duplicate rows
    - Data types
    - Constant columns
    - Basic domain-specific validation
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    findings = {
        "dataset_shape": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1])
        },
        "missing_values": {},
        "duplicate_rows": int(df.duplicated().sum()),
        "data_types": {},
        "constant_columns": [],
        "potential_issues": []
    }

    # ----------------------------------------------
    # Missing values and data types
    # ----------------------------------------------

    for column in df.columns:

        missing_count = int(df[column].isna().sum())

        findings["data_types"][column] = str(
            df[column].dtype
        )

        if missing_count > 0:

            percentage = (
                missing_count / len(df) * 100
                if len(df) > 0 else 0
            )

            findings["missing_values"][column] = {
                "count": missing_count,
                "percentage": round(percentage, 2)
            }

            findings["potential_issues"].append(
                f"{column} contains {missing_count} missing "
                f"values ({percentage:.2f}%)."
            )

    # ----------------------------------------------
    # Duplicate rows
    # ----------------------------------------------

    if findings["duplicate_rows"] > 0:

        findings["potential_issues"].append(
            f"Dataset contains "
            f"{findings['duplicate_rows']} duplicate rows."
        )

    # ----------------------------------------------
    # Constant columns
    # ----------------------------------------------

    if len(df) > 0:

        constant_columns = [
            column
            for column in df.columns
            if df[column].nunique(dropna=False) <= 1
        ]

        findings["constant_columns"] = constant_columns

        for column in constant_columns:

            findings["potential_issues"].append(
                f"{column} is a constant column."
            )

    # ----------------------------------------------
    # Quantity validation
    # ----------------------------------------------

    if "Qty" in df.columns:

        if pd.api.types.is_numeric_dtype(df["Qty"]):

            invalid_qty = int(
                (df["Qty"].dropna() <= 0).sum()
            )

            if invalid_qty > 0:

                findings["potential_issues"].append(
                    f"{invalid_qty} records have "
                    f"non-positive Qty values."
                )

    # ----------------------------------------------
    # Amount validation
    # ----------------------------------------------

    if "Amount" in df.columns:

        if pd.api.types.is_numeric_dtype(df["Amount"]):

            invalid_amount = int(
                (df["Amount"].dropna() < 0).sum()
            )

            if invalid_amount > 0:

                findings["potential_issues"].append(
                    f"{invalid_amount} records have "
                    f"negative Amount values."
                )

    return findings


# ==================================================
# APPLY APPROVED CLEANING OPERATIONS
# ==================================================

def apply_cleaning_operations(
    df: pd.DataFrame,
    approved_operations: list
):
    """
    Apply only explicitly approved cleaning operations.

    Supported actions:
    1. fill_missing
    2. drop_exact_duplicates
    3. create_missing_indicator

    Returns:
        cleaned_df
        audit_log
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a Pandas DataFrame.")

    if not isinstance(approved_operations, list):
        raise TypeError(
            "Approved operations must be a list."
        )

    # Always work on a copy.
    cleaned_df = df.copy()

    audit_log = []

    for operation in approved_operations:

        if not isinstance(operation, dict):
            raise TypeError(
                "Every cleaning operation must be a dictionary."
            )

        action = operation.get("action")

        # ------------------------------------------
        # ACTION 1: Fill missing values
        # ------------------------------------------

        if action == "fill_missing":

            column = operation.get("column")

            if column not in cleaned_df.columns:
                raise ValueError(
                    f"Unknown column: {column}"
                )

            if "value" not in operation:
                raise ValueError(
                    "fill_missing requires a replacement value."
                )

            value = operation["value"]

            if not pd.api.types.is_scalar(value):
                raise ValueError(
                    "Replacement value must be a scalar."
                )

            if pd.isna(value):
                raise ValueError(
                    "Replacement value cannot be missing."
                )

            missing_before = int(
                cleaned_df[column].isna().sum()
            )

            if missing_before == 0:
                continue

            cleaned_df[column] = (
                cleaned_df[column].fillna(value)
            )

            audit_log.append({
                "column": column,
                "action": action,
                "value": value,
                "values_filled": missing_before
            })

        # ------------------------------------------
        # ACTION 2: Drop exact duplicate rows
        # ------------------------------------------

        elif action == "drop_exact_duplicates":

            before = len(cleaned_df)

            cleaned_df = cleaned_df.drop_duplicates()

            removed = before - len(cleaned_df)

            audit_log.append({
                "column": None,
                "action": action,
                "rows_removed": int(removed)
            })

        # ------------------------------------------
        # ACTION 3: Create missing-value indicator
        # ------------------------------------------

        elif action == "create_missing_indicator":

            column = operation.get("column")
            new_column = operation.get("new_column")

            if column not in cleaned_df.columns:
                raise ValueError(
                    f"Unknown source column: {column}"
                )

            if not new_column:
                raise ValueError(
                    "new_column must be specified."
                )

            if new_column in cleaned_df.columns:
                raise ValueError(
                    f"Column '{new_column}' already exists."
                )

            cleaned_df[new_column] = (
                cleaned_df[column]
                .notna()
                .astype("int8")
            )

            audit_log.append({
                "column": column,
                "action": action,
                "new_column": new_column,
                "meaning": (
                    "1 = value present, 0 = value missing"
                )
            })

        # ------------------------------------------
        # Unsupported action
        # ------------------------------------------

        else:

            raise ValueError(
                f"Unsupported cleaning action: {action}"
            )

    return cleaned_df, audit_log
