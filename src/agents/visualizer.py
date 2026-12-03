
import json

from langchain.agents import create_agent
from langchain_core.tools import tool

from services.llm import get_llm
from tools.schema_tools import understand_schema
from tools.visualization_tools import create_visualization


def create_visualization_tools(df):

    @tool
    def generate_chart(
        chart_type: str,
        x: str,
        y: str = "",
        color: str = "",
        aggregation: str = "sum",
        title: str = "",
    ) -> str:
        """
        Generate an interactive Plotly visualization.

        Supported chart types:
        bar, line, scatter, histogram, box, pie.

        Use:
        - x: dataset column for the x-axis or categories
        - y: numeric dataset column for values
        - color: optional grouping column
        - aggregation: sum, mean, median or count
        - title: optional chart title
        """

        result = create_visualization(
            df=df,
            chart_type=chart_type,
            x=x,
            y=y or None,
            color=color or None,
            aggregation=aggregation,
            title=title or None,
        )

        return json.dumps(result, default=str)

    return [generate_chart]


def data_visualizer_agent(df, user_question: str):

    llm = get_llm()

    tools = create_visualization_tools(df)

    schema = understand_schema(df)

    system_prompt = f"""
You are a professional AI Data Visualization Agent.

DATASET SCHEMA:
{schema}

YOUR RESPONSIBILITIES:

1. Understand the user's visualization request.
2. Select the appropriate chart type.
3. Use exact column names from the dataset.
4. Generate charts using the available tool.
5. Never invent dataset columns.
6. Do not generate Python code.
7. Do not claim a chart was created unless the tool succeeds.
8. Explain why the selected chart is suitable.

CHART SELECTION GUIDELINES:

- bar: Compare categories.
- line: Show trends across ordered or time-based data.
- scatter: Explore relationships between numerical variables.
- histogram: Examine numerical distributions.
- box: Examine distributions and potential outliers.
- pie: Show proportions across categories.

For bar charts, choose an appropriate aggregation.
For pie charts, use a numerical values column.

If the user's request is ambiguous, choose a reasonable chart
only when the dataset supports it. Otherwise explain what is missing.
"""

    visualizer = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    result = visualizer.invoke({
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
