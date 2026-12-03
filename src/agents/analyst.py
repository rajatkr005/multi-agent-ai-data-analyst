
import json

from langchain.agents import create_agent
from langchain_core.tools import tool

from services.llm import get_llm
from tools.data_tools import (
    calculate_statistic,
    group_analysis,
    category_analysis,
    correlation_analysis,
)
from tools.schema_tools import understand_schema


def create_analyst_tools(df):
    """Create analytical tools for the supplied DataFrame."""

    @tool
    def statistic_tool(column: str, operation: str) -> str:
        """Calculate mean, median, min, max, sum, count or std
        for a dataset column."""
        result = calculate_statistic(df, column, operation)
        return json.dumps(result, default=str)

    @tool
    def group_analysis_tool(
        group_column: str,
        value_column: str,
        operation: str,
    ) -> str:
        """Group a dataset by one column and aggregate another.
        Operations: sum, mean, median, count, min, max."""
        result = group_analysis(
            df, group_column, value_column, operation
        )
        return json.dumps(result, default=str)

    @tool
    def category_analysis_tool(column: str) -> str:
        """Calculate category counts and percentages for a column."""
        result = category_analysis(df, column)
        return json.dumps(result, default=str)

    @tool
    def correlation_tool(column1: str, column2: str) -> str:
        """Calculate Pearson correlation between two numeric columns."""
        result = correlation_analysis(df, column1, column2)
        return json.dumps(result, default=str)

    return [
        statistic_tool,
        group_analysis_tool,
        category_analysis_tool,
        correlation_tool,
    ]


def data_analyst_agent(df, user_question: str):

    # 1. Initialize LLM
    llm = get_llm()

    # 2. Create dataset-specific tools
    tools = create_analyst_tools(df)

    # 3. Understand dataset schema
    schema = understand_schema(df)

    # 4. Define agent instructions
    system_prompt = f"""
You are a professional Universal AI Data Analyst.

DATASET INFORMATION:
{schema}

YOUR TASK:
Analyze the user's question using the available analytical tools.

RULES:
1. Use exact column names from the dataset.
2. Never invent columns or numerical values.
3. Always use tools for numerical calculations.
4. Choose the most appropriate analytical tool.
5. You may call multiple tools when necessary.
6. Explain the results using actual tool outputs.
7. If the question cannot be answered, explain the limitation.
8. Do not assume the dataset belongs to a specific domain.
9. Do not claim a tool succeeded if it returned an error.
"""

    # 5. Create LangChain agent
    analyst = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )

    # 6. Invoke agent
    result = analyst.invoke({
        "messages": [
            {
                "role": "user",
                "content": user_question,
            }
        ]
    })

    # 7. Extract final answer and tool execution details
    messages = result["messages"]

    tool_results = []

    for message in messages:
        if getattr(message, "type", None) == "tool":
            tool_results.append({
                "tool": message.name,
                "result": message.content,
            })

    final_answer = messages[-1].content

    return {
        "question": user_question,
        "answer": final_answer,
        "tool_results": tool_results,
    }
