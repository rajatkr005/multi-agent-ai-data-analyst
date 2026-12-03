import re
from pathlib import Path

import pandas as pd
import plotly.express as px


CHART_DIR = Path("outputs/charts")

ALLOWED_AGGREGATIONS = {"sum", "mean", "median", "count"}


def _validate_column(df, column, argument_name, required=False):
    if column is None:
        if required:
            raise ValueError(f"'{argument_name}' is required for this chart.")
        return

    if not isinstance(column, str):
        raise TypeError(f"'{argument_name}' must be a column name string.")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' does not exist in the DataFrame.")


def _group_columns(x, color=None):
    """Return unique grouping columns while preserving their order."""
    return list(dict.fromkeys([x] + ([color] if color else [])))


def create_visualization(
    df,
    chart_type,
    x,
    y=None,
    color=None,
    aggregation="sum",
    title=None,
):
    """
    Generate and save a Plotly chart from a DataFrame.

    Supported chart types:
        bar, line, scatter, histogram, box, pie

    For bar charts:
        - x is the primary grouping column.
        - color is an optional second grouping column.
        - aggregation is applied to y within each group.
        - aggregation="count" counts rows in each group; y may be omitted.

    For box charts:
        - x is the optional category axis.
        - y is the numeric measurement.
        - color optionally splits the boxes by another category.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot create a chart from an empty DataFrame.")

    if not isinstance(chart_type, str):
        raise TypeError("chart_type must be a string.")

    chart_type = chart_type.lower().strip()
    allowed_charts = {"bar", "line", "scatter", "histogram", "box", "pie"}

    if chart_type not in allowed_charts:
        raise ValueError(
            f"Unsupported chart type. Choose from {sorted(allowed_charts)}."
        )

    _validate_column(df, x, "x", required=True)
    _validate_column(df, y, "y")
    _validate_column(df, color, "color")

    if aggregation not in ALLOWED_AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation '{aggregation}'. "
            f"Choose from {sorted(ALLOWED_AGGREGATIONS)}."
        )

    if chart_type in {"line", "scatter"}:
        _validate_column(df, y, "y", required=True)
        if not pd.api.types.is_numeric_dtype(df[y]):
            raise ValueError(f"Column '{y}' must be numeric for {chart_type} charts.")

    if chart_type == "bar":
        if aggregation != "count":
            _validate_column(df, y, "y", required=True)
            if not pd.api.types.is_numeric_dtype(df[y]):
                raise ValueError(
                    f"Column '{y}' must be numeric for '{aggregation}' aggregation."
                )

    if chart_type == "box":
        _validate_column(df, y, "y", required=True)
        if not pd.api.types.is_numeric_dtype(df[y]):
            raise ValueError(f"Column '{y}' must be numeric for box charts.")

    if chart_type == "pie":
        _validate_column(df, y, "y", required=True)
        if not pd.api.types.is_numeric_dtype(df[y]):
            raise ValueError("Column 'y' must be numeric for pie charts.")

    if not title:
        title = f"{chart_type.title()} Chart: {x}"

    plot_df = df.copy()
    rows_input = int(len(df))
    grouped_by = []

    if chart_type == "bar":
        grouped_by = _group_columns(x, color)

        # Preserve both x and color during aggregation. This is important
        # for charts such as survival rate by class, split by sex.
        grouped = plot_df.groupby(
            grouped_by,
            dropna=False,
            sort=False,
            observed=True,
        )

        if aggregation == "count":
            plot_df = grouped.size().reset_index(name="count")
            y_column = "count"
        else:
            plot_df = (
                grouped[y]
                .agg(aggregation)
                .reset_index(name=y)
            )
            y_column = y

        fig = px.bar(
            plot_df,
            x=x,
            y=y_column,
            color=color,
            title=title,
            barmode="group",
        )
        rows_visualized = int(len(plot_df))

    elif chart_type == "line":
        fig = px.line(
            plot_df,
            x=x,
            y=y,
            color=color,
            title=title,
            markers=True,
        )
        required_columns = [x, y] + ([color] if color else [])
        rows_visualized = int(plot_df[required_columns].dropna().shape[0])

    elif chart_type == "scatter":
        fig = px.scatter(
            plot_df,
            x=x,
            y=y,
            color=color,
            title=title,
        )
        required_columns = [x, y] + ([color] if color else [])
        rows_visualized = int(plot_df[required_columns].dropna().shape[0])

    elif chart_type == "histogram":
        fig = px.histogram(
            plot_df,
            x=x,
            color=color,
            title=title,
        )
        required_columns = [x] + ([color] if color else [])
        rows_visualized = int(plot_df[required_columns].dropna().shape[0])

    elif chart_type == "box":
        fig = px.box(
            plot_df,
            x=x,
            y=y,
            color=color,
            title=title,
        )
        required_columns = [x, y] + ([color] if color else [])
        rows_visualized = int(plot_df[required_columns].dropna().shape[0])

    else:  # pie
        grouped_by = _group_columns(x, color)
        grouped = plot_df.groupby(
            grouped_by,
            dropna=False,
            sort=False,
            observed=True,
        )

        if aggregation == "count":
            plot_df = grouped[y].count().reset_index(name="count")
            values_column = "count"
        else:
            plot_df = (
                grouped[y]
                .agg(aggregation)
                .reset_index(name=y)
            )
            values_column = y

        fig = px.pie(
            plot_df,
            names=x,
            values=values_column,
            color=color,
            title=title,
        )
        rows_visualized = int(len(plot_df))

    fig.update_layout(
        template="plotly_white",
        title_x=0.5,
        height=600,
    )

    CHART_DIR.mkdir(parents=True, exist_ok=True)

    safe_title = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        title,
    ).strip("_")[:60] or "chart"

    chart_path = CHART_DIR / f"{safe_title}.html"

    fig.write_html(
        str(chart_path),
        include_plotlyjs=True,
    )

    return {
        "status": "success",
        "chart_type": chart_type,
        "title": title,
        "x_column": x,
        "y_column": y,
        "color_column": color,
        "aggregation": aggregation if chart_type in {"bar", "pie"} else None,
        "grouped_by": grouped_by,
        "rows_input": rows_input,
        "rows_visualized": rows_visualized,
        "chart_path": str(chart_path),
    }
