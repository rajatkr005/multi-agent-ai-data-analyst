
import pandas as pd


def understand_schema(df: pd.DataFrame) -> dict:

    numeric = df.select_dtypes(include="number").columns.tolist()

    categorical = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    datetime = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    return {
        "columns": list(df.columns),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
        "datetime_columns": datetime,
        "row_count": len(df),
        "column_count": len(df.columns)
    }
