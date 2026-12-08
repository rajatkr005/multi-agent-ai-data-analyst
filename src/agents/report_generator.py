
import json

from langchain.agents import create_agent
from langchain_core.tools import tool

from services.llm import get_llm
from tools.schema_tools import understand_schema
from tools.report_tools import save_analysis_report


def create_report_tools():

    @tool
    def save_report(report_markdown: str) -> str:
        """Save the complete data analysis report as Markdown."""

        result = save_analysis_report(report_markdown)

        return json.dumps(result, default=str)

    return [save_report]


def report_generator_agent(
    df,
    agent_results=None,
    user_question="Generate a comprehensive data analysis report.",
):
    """
    Generate a report using dataset information
    and the outputs of previous agents.
    """

    llm = get_llm()

    tools = create_report_tools()

    schema = understand_schema(df)

    # Compact deterministic dataset summary.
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

    context = {
        "dataset_summary": dataset_summary,
        "dataset_schema": schema,
        "previous_agent_results": agent_results or {},
    }

    context_json = json.dumps(context, default=str)

    system_prompt = f"""
You are a professional Data Analysis Report Generator.

DATASET INFORMATION AND PREVIOUS AGENT RESULTS:

{context_json}

YOUR TASK:

Create a comprehensive Markdown report using the
available dataset information and previous agent results.

Use these sections:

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

- Use only facts supported by the dataset and agent results.
- Never invent numerical values or findings.
- Clearly identify unavailable agent results.
- Distinguish statistical anomalies from confirmed errors.
- Do not claim that data was cleaned unless cleaning results
  confirm that an operation was actually performed.
- Do not claim that a chart exists unless its generation
  was confirmed successful.
- Clearly distinguish proposed cleaning from applied cleaning.
- Do not make unsupported causal claims.
- Use professional, understandable language.
- Use Markdown headings, lists and tables.
- Do not generate or execute Python code.

After preparing the complete report, call the save_report
tool with the full Markdown report.

After the tool succeeds, provide a short confirmation
including the saved report path.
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

    messages = result.get("messages", [])

    if not messages:
        raise RuntimeError(
            "Report Generator returned no messages."
        )

    tool_results = []

    for message in messages:
        if getattr(message, "type", None) == "tool":

            tool_results.append({
                "tool": getattr(message, "name", "unknown"),
                "result": message.content,
            })

    final_message = messages[-1]

    return {
        "question": user_question,
        "answer": final_message.content,
        "tool_results": tool_results,
    }
