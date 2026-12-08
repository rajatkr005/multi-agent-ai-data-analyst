
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from agents.analyst import data_analyst_agent
from agents.visualizer import data_visualizer_agent
from agents.anomly_detector import anomaly_detector_agent
from agents.report_generator import report_generator_agent
from agents.cleaner import cleaning_strategy_agent

from tools.cleaning_tools import inspect_data_quality


def to_plain(value: Any) -> Any:
    """Convert agent outputs into ordinary Python data."""

    if hasattr(value, "model_dump"):
        return to_plain(value.model_dump())

    if hasattr(value, "dict") and callable(value.dict):
        return to_plain(value.dict())

    if isinstance(value, dict):
        return {
            str(key): to_plain(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [to_plain(item) for item in value]

    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")

    if isinstance(value, pd.Series):
        return value.to_dict()

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (ValueError, TypeError):
            pass

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


# --------------------------------------------------
# AGENT 1: DATA PROFILER
# --------------------------------------------------

def profiler_adapter(df, question, previous):
    """Generate a deterministic dataset profile using Pandas."""

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    numeric_set = set(numeric_columns)

    categorical_columns = [
        column for column in df.columns
        if column not in numeric_set
    ]

    numeric_summary = {}

    if numeric_columns:
        numeric_summary = to_plain(
            df[numeric_columns].describe().to_dict()
        )

    categorical_summary = {}

    for column in categorical_columns:
        categorical_summary[str(column)] = to_plain(
            df[column]
            .value_counts(dropna=False)
            .head(10)
            .to_dict()
        )

    return {
        "shape": [
            int(df.shape[0]),
            int(df.shape[1])
        ],
        "columns": [str(c) for c in df.columns],

        "dtypes": {
            str(c): str(dtype)
            for c, dtype in df.dtypes.items()
        },

        "missing_values": {
            str(c): int(count)
            for c, count in df.isna().sum().items()
            if count > 0
        },

        "duplicate_rows": int(df.duplicated().sum()),

        "numeric_columns": [
            str(c) for c in numeric_columns
        ],

        "categorical_columns": [
            str(c) for c in categorical_columns
        ],

        "numeric_summary": numeric_summary,
        "categorical_top_values": categorical_summary,

        "profile_method": "pandas_deterministic_profile"
    }


# --------------------------------------------------
# AGENT 2: DATA CLEANER
# --------------------------------------------------

def cleaner_adapter(df, question, previous):
    """
    Inspect data and generate a cleaning plan.
    Does not modify the original DataFrame.
    """

    findings = inspect_data_quality(df)

    plan = cleaning_strategy_agent(df = df, findings = findings)

    return {
        "status": "ready_for_review",
        "findings": to_plain(findings),
        "plan": to_plain(plan),
        "note": (
            "No data has been changed. "
            "Human approval is required before cleaning."
        )
    }


# --------------------------------------------------
# DATASET SCHEMA
# --------------------------------------------------

def get_schema(df):
    schema = []

    for column in df.columns:
        series = df[column]

        schema.append({
            "column": str(column),
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "unique_values": int(
                series.nunique(dropna=True)
            )
        })

    return json.dumps(schema, indent=2)


# --------------------------------------------------
# ANOMALY DETECTION FEATURE SELECTION
# --------------------------------------------------

def get_continuous_numeric_columns(df):

    id_names = {
        "id",
        "passengerid",
        "customerid",
        "userid",
        "orderid",
        "transactionid"
    }

    selected = []

    for column in df.select_dtypes(
        include="number"
    ).columns:

        normalized = (
            str(column)
            .lower()
            .replace("_", "")
            .replace("-", "")
        )

        if normalized in id_names or normalized.endswith("id"):
            continue

        if df[column].nunique(dropna=True) > 10:
            selected.append(str(column))

    return selected[:5]


# --------------------------------------------------
# AGENT 3: DATA ANALYST
# --------------------------------------------------

def analyst_adapter(df, question, previous):

    return data_analyst_agent(
        df=df,
        user_question=question
    )


# --------------------------------------------------
# AGENT 4: VISUALIZATION
# --------------------------------------------------

def visualizer_adapter(df, question, previous):

    task = f"""
    Original user request:
    {question}

    You are the Visualization Agent.

    Dataset schema:
    {get_schema(df)}

    Generate useful visualizations using the generate_chart tool.

    Requirements:
    1. Generate up to four charts.
    2. Do not ask the user for clarification.
    3. Use histograms for numerical distributions.
    4. Use bar charts for categorical comparisons.
    5. For grouped bar charts, preserve both x and color groups.
    6. For binary survival outcomes, use mean aggregation.
    7. For passenger counts, use count aggregation.
    8. Never sum identifier columns to calculate counts.
    9. Report only confirmed chart paths.
    """

    return data_visualizer_agent(
        df=df,
        user_question=task
    )


# --------------------------------------------------
# AGENT 5: ANOMALY DETECTION
# --------------------------------------------------

def anomaly_adapter(df, question, previous):

    suitable_columns = get_continuous_numeric_columns(df)

    task = f"""
    Original user request:
    {question}

    You are the Anomaly Detection Agent.

    Dataset schema:
    {get_schema(df)}

    Suitable continuous numeric columns:
    {suitable_columns}

    Execute the anomaly detection tools.

    Required operations:
    1. Run the data quality tool.
    2. Run IQR detection on suitable numerical columns.
    3. Run Isolation Forest if enough suitable features exist.
    4. Exclude identifier and low-cardinality encoded columns.
    5. Explain statistical outliers separately from confirmed errors.
    6. Do not invent statistics.
    7. Do not ask the user to choose a method.

    Explain limitations of the results.
    """

    return anomaly_detector_agent(
        df=df,
        user_question=task
    )


# --------------------------------------------------
# AGENT 6: REPORT GENERATOR
# --------------------------------------------------

def report_adapter(df, question, previous):

    result = report_generator_agent(
        df=df,
        agent_results=previous,
        user_question=question
    )

    return to_plain(result)


# --------------------------------------------------
# REGISTER ALL AGENTS
# --------------------------------------------------

def create_agent_adapters():

    return {
        "profiler": profiler_adapter,
        "cleaner": cleaner_adapter,
        "analyst": analyst_adapter,
        "visualizer": visualizer_adapter,
        "anomaly": anomaly_adapter,
        "report": report_adapter
    }
