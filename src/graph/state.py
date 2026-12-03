
from typing import Any, TypedDict


class AnalyticsState(TypedDict, total=False):

    # Reference to the DataFrame held outside LangGraph.
    dataset_id: str

    # User request
    user_question: str

    # Agent outputs
    profiler_result: Any
    cleaner_result: Any
    analyst_result: Any
    visualizer_result: Any
    anomaly_result: Any
    report_result: Any

    # Shared state
    agent_results: dict[str, Any]
    errors: list[dict[str, str]]
    warnings: list[str]

    # Cleaning approval
    cleaning_decision: dict[str, Any]
    approved_cleaning_operations: list[dict[str, Any]]
    cleaning_status: str
    cleaning_log: list[Any]
