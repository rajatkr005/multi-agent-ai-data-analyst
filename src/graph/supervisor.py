
from typing import Any, Sequence

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from graph.adapter import create_agent_adapters
from graph.workflow import create_analytics_workflow

from graph.data_store import register_dataset


class DataAnalysisSupervisor:

    def __init__(
        self,
        adapters: dict | None = None,
        selected_agents: Sequence[str] | None = None
    ):

        self.adapters = (
            adapters
            if adapters is not None
            else create_agent_adapters()
        )

        self.selected_agents = selected_agents

        self.checkpointer = MemorySaver()

        self.graph = create_analytics_workflow(
            adapters=self.adapters,
            selected_agents=self.selected_agents,
            checkpointer=self.checkpointer
        )

    @staticmethod
    def _format_result(state, thread_id):

        pending = state.get("__interrupt__", [])

        errors = state.get("errors", [])

        warnings = state.get("warnings", [])

        if pending:
            status = "awaiting_cleaning_approval"

        elif errors or warnings:
            status = "completed_with_warnings"

        else:
            status = "completed"

        return {
            "status": status,
            "thread_id": thread_id,
            "question": state.get("user_question"),
            "results": state.get("agent_results", {}),
            "errors": errors,
            "warnings": warnings,
            "interrupts": pending,
            "cleaning_status": state.get(
                "cleaning_status",
                "not_started"
            )
        }

    def start(
        self,
        df: Any,
        user_question: str,
        thread_id: str = "titanic-analysis"
    ):

        if df is None or not hasattr(df, "columns"):
            raise ValueError("Please provide a valid DataFrame.")

        if (
            not isinstance(user_question, str)
            or not user_question.strip()
        ):
            raise ValueError("Please provide a valid question.")

        # Store DataFrame outside checkpointed graph state.
        register_dataset(
            thread_id,
            df
        )

        initial_state = {
            "dataset_id": thread_id,
            "user_question": user_question.strip(),
            "agent_results": {},
            "errors": [],
            "warnings": [],
            "cleaning_status": "not_started"
        }

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        state = self.graph.invoke(
            initial_state,
            config=config
        )

        return self._format_result(
            state,
            thread_id
        )

    def resume(
        self,
        thread_id: str,
        decision: dict
    ):

        if not isinstance(decision, dict):
            raise TypeError(
                "Decision must be a dictionary."
            )

        config = {
            "configurable": {
                "thread_id": thread_id
            }
        }

        state = self.graph.invoke(
            Command(resume=decision),
            config=config
        )

        return self._format_result(
            state,
            thread_id
        )


def run_data_analysis(
    df: Any,
    user_question: str,
    adapters: dict | None = None,
    selected_agents: Sequence[str] | None = None
):

    supervisor = DataAnalysisSupervisor(
        adapters=adapters,
        selected_agents=selected_agents
    )

    return supervisor.start(
        df=df,
        user_question=user_question
    )
