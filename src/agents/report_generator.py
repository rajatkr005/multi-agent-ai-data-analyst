
import json

from langchain.agents import create_agent
from langchain_core.tools import tool

from services.llm import get_llm
from tools.schema_tools import understand_schema
from tools.report_tools import save_analysis_report


def create_report_tools():

    @tool
    def save_report(report_markdown: str) -> str:
        """Save the completed data analysis report as a Markdown file.
        Pass the complete report content in Markdown format."""
        result = save_analysis_report(report_markdown)
        return json.dumps(result, default=str)

    return [save_report]


def report_generator_agent(
    df,
    agent_results=None,
    user_question="Generate a comprehensive data analysis report.",
):
    """
    Generate a report using the dataset and verified agent outputs.

    agent_results should contain outputs from the Profiler,
    Cleaner, Analyst, Visualizer and Anomaly Detector.
    """

    llm = get_llm()

    tools = create_report_tools()

    schema = understand_schema(df)

    # Build a compact dataset summary.
    dataset_summary = {
        "shape": list(df.shape),
        "columns": df.columns.tolist(),
        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },
        "missing_values": {
            column: int(count)
            for column, count in df.isnull().sum().items()
            if count > 0
        },
        "duplicate_rows": int(df.duplicated().sum()),
    }

    # Combine outputs from previous agents.
    context = {
        "dataset_summary": dataset_summary,
        "dataset_schema": schema,
        "previous_agent_results": agent_results or {},
    }

    system_prompt = f"""
You are a professional Data Analysis Report Generator.

YOUR INPUT:
You will receive dataset information and results from
other specialized AI agents.

DATASET AND AGENT RESULTS:
{json.dumps(context, default=str)}

YOUR RESPONSIBILITIES:

Create a professional, comprehensive Markdown report.

Use the following sections:

1. Executive Summary
2. Dataset Overview
3. Data Quality Assessment
4. Data Cleaning Summary
5. Statistical Analysis
6. Visualization Summary
7. Anomaly Detection Findings
8. Key Insights
9. Limitations
10. Recommendations
11. Conclusion

IMPORTANT RULES:

- Use only facts supported by the supplied dataset information
  and agent results.
- Never invent numerical values, findings, or chart paths.
- Clearly identify sections where an agent result is unavailable.
- Distinguish detected anomalies from confirmed data errors.
- Do not claim that data was cleaned unless cleaning results
  confirm that an operation was performed.
- Do not claim a chart exists unless visualization results
  confirm successful generation.
- Write in professional, understandable language.
- Use Markdown headings, lists and tables where appropriate.
- Do not generate or execute Python code.

After preparing the report, call the save_report tool
with the complete Markdown content.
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
