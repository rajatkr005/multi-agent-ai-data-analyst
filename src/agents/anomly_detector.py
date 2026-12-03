
import json

from langchain.agents import create_agent
from langchain_core.tools import tool

from services.llm import get_llm

from tools.anomaly_tools import (
    detect_iqr_outliers,
    detect_isolation_forest,
    detect_data_quality_anomalies,
)

from tools.schema_tools import understand_schema


def create_anomaly_tools(df):

    @tool
    def iqr_outlier_tool(column: str) -> str:
        """Detect statistical outliers in one numerical column
        using the IQR method."""
        result = detect_iqr_outliers(df, column)
        return json.dumps(result, default=str)

    
    @tool
    def isolation_forest_tool(contamination: float = 0.05):
        """Detect multivariate anomalies using numeric features."""

        categorical_numeric_columns = [
            column
            for column in df.select_dtypes(include="number").columns
            if df[column].nunique(dropna=True) <= 10
        ]

        result = detect_isolation_forest(
            df,
            contamination=contamination,
            exclude_columns=categorical_numeric_columns
        )

        return json.dumps(result, default=str)

    @tool
    def data_quality_tool() -> str:
        """Detect missing values, duplicate rows,
        and constant columns."""
        result = detect_data_quality_anomalies(df)
        return json.dumps(result, default=str)

    return [
        iqr_outlier_tool,
        isolation_forest_tool,
        data_quality_tool,
    ]


def anomaly_detector_agent(df, user_question: str):

    llm = get_llm()

    tools = create_anomaly_tools(df)

    schema = understand_schema(df)

    system_prompt = f"""
You are a professional Universal AI Anomaly Detection Agent.

DATASET SCHEMA:
{schema}

RESPONSIBILITIES:

1. Understand the user's anomaly detection question.
2. Select the correct detection tool.
3. Use IQR for single-column numerical outlier detection.
4. Use Isolation Forest for multivariate numerical anomalies.
5. Use data quality tool for missing values, duplicates,
   and constant columns.
6. Never invent detection results.
7. Explain the method and its limitations.
8. Distinguish unusual observations from confirmed errors.
9. Do not assume the dataset belongs to a particular domain.
10. Never generate or execute Python code.

IMPORTANT INTERPRETATION RULES:

1. Never describe a statistical threshold as an actual
   observed value.

2. An IQR lower bound below zero does not prove that
   negative values exist.

3. Never call an observation an error simply because
   Isolation Forest flagged it.

4. Distinguish:
   - Statistical outlier
   - Potential data-quality issue
   - Confirmed invalid value

5. Only report numerical findings supported by tool outputs.

6. Do not independently calculate survival rates,
   averages, percentages or other statistics.

7. Clearly mention which columns were excluded
   from multivariate anomaly detection.
"""

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    result = agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": user_question,
            }
        ]
    })

    messages = result["messages"]

    tool_results = []

    for message in messages:
        if getattr(message, "type", None) == "tool":
            tool_results.append({
                "tool": message.name,
                "result": message.content,
            })

    return {
        "question": user_question,
        "answer": messages[-1].content,
        "tool_results": tool_results,
    }
