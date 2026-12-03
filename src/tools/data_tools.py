
import pandas as pd


def calculate_statistic(df: pd.DataFrame, column: str, operation: str):
    if column not in df.columns:
        raise ValueError(f"Column not found: {column}")

    allowed = ["mean", "median", "min","max", "sum", "count", "std"]

    if operation not in allowed:
        raise ValueError("Unsupported operation")

    series = df[column]

    if operation != "count":
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError("Column must be numeric")

    result = getattr(series, operation)()

    return {
        "column": column,
        "operation": operation,
        "result": (
            float(result) if pd.notna(result) else None
        )
    }


def group_analysis(
    df: pd.DataFrame,
    group_column: str,
    value_column: str,
    operation: str = "sum"
):

    for column in [group_column, value_column]:
        if column not in df.columns:
            raise ValueError(f"Column not found: {column}")

    allowed = ["sum", "mean", "median", "count", "min", "max"]

    if operation not in allowed:
        raise ValueError("Unsupported operation")

    if operation != "count":
        if not pd.api.types.is_numeric_dtype(df[value_column]):
            raise ValueError("Value column must be numeric")

    result = (df.groupby(group_column, dropna=False)[value_column].agg(operation).sort_values(ascending=False))

    return {
        "group_column": group_column,
        "value_column": value_column,
        "operation": operation,
        "results": {
            str(key): (
                float(value) if pd.notna(value) else None
            )
            for key, value in result.items()
        }
    }


def category_analysis(
    df: pd.DataFrame,
    column: str
):

    if column not in df.columns:
        raise ValueError("Column not found")

    counts = df[column].value_counts(dropna=False)

    percentages = df[column].value_counts(dropna=False,normalize=True) * 100

    return {
        "column": column,
        "counts": {
            str(k): int(v) for k, v in counts.items()
        },
        "percentages": {
            str(k): round(float(v), 2)
            for k, v in percentages.items()
        }
    }


def correlation_analysis(
    df: pd.DataFrame,
    column1: str,
    column2: str
):

    for column in [column1, column2]:
        if column not in df.columns:
            raise ValueError(f"Column not found: {column}")

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"{column} must be numeric")

    correlation = df[[column1, column2]].corr().iloc[0, 1]

    return {
        "column1": column1,
        "column2": column2,
        "correlation": (
            round(float(correlation), 4)
            if pd.notna(correlation) else None
        )
    }
