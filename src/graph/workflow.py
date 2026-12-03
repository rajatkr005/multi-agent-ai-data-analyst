
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from graph.state import AnalyticsState
from graph.adapter import to_plain

from graph.data_store import (
    get_dataset,
    update_dataset
)

from tools.cleaning_tools import apply_cleaning_operations


AgentAdapter = Callable[
    [Any, str, dict[str, Any]],
    Any
]


AGENT_ORDER = (
    "profiler",
    "cleaner",
    "analyst",
    "visualizer",
    "anomaly",
    "report"
)


# --------------------------------------------------
# GENERIC AGENT NODE
# --------------------------------------------------

def make_agent_node(
    agent_name: str,
    adapter: AgentAdapter
):

    result_key = f"{agent_name}_result"

    def execute_agent(state: AnalyticsState):

        previous = dict(
            state.get("agent_results", {})
        )

        try:
            # Retrieve DataFrame outside checkpointed state.
            df = get_dataset(state["dataset_id"])

            output = adapter(
                df,
                state.get("user_question", ""),
                previous
            )

            output = to_plain(output)

            updated = {
                **previous,
                agent_name: output
            }

            return {
                result_key: output,
                "agent_results": updated
            }

        except Exception as exc:

            message = (
                f"{type(exc).__name__}: {exc}"
            )

            failure = {
                "status": "error",
                "error": message
            }

            updated = {
                **previous,
                agent_name: failure
            }

            errors = list(
                state.get("errors", [])
            )

            errors.append({
                "agent": agent_name,
                "error": message
            })

            return {
                result_key: failure,
                "agent_results": updated,
                "errors": errors
            }

    return execute_agent


# --------------------------------------------------
# ROUTE AFTER CLEANER
# --------------------------------------------------

def route_after_cleaner(state: AnalyticsState):

    result = state.get("cleaner_result")

    if not isinstance(result, dict):
        return "skip_review"

    if result.get("status") == "error":
        return "skip_review"

    return "review"


# --------------------------------------------------
# HUMAN APPROVAL
# --------------------------------------------------

def cleaning_approval_node(state: AnalyticsState):

    cleaner_result = state.get(
        "cleaner_result", {}
    )

    decision = interrupt({

        "type": "cleaning_approval_required",

        "message": (
            "Review the proposed cleaning operations. "
            "No dataset changes have been made yet."
        ),

        "findings": cleaner_result.get(
            "findings", {}
        ),

        "cleaning_plan": cleaner_result.get(
            "plan", {}
        ),

        "allowed_operation_names": [
            "fill_missing",
            "drop_exact_duplicates",
            "create_missing_indicator"
            ]
    })

    if not isinstance(decision, dict):
        decision = {"approved": False}

    approved = decision.get("approved") is True

    operations = decision.get("operations", [])

    if (
        not isinstance(operations, list)
        or any(
            not isinstance(operation, dict)
            for operation in operations
        )
    ):
        approved = False
        operations = []

    if not approved:
        status = "rejected"
        operations = []

    elif not operations:
        status = "approved_no_operations"

    else:
        status = "approved_pending_application"

    return {
        "cleaning_decision": {
            **decision,
            "approved": approved
        },
        "approved_cleaning_operations": operations,
        "cleaning_status": status
    }


# --------------------------------------------------
# ROUTE AFTER APPROVAL
# --------------------------------------------------

def route_after_approval(state: AnalyticsState):

    decision = state.get(
        "cleaning_decision", {}
    )

    if (
        decision.get("approved") is True
        and state.get("approved_cleaning_operations")
    ):
        return "apply"

    return "continue"


# --------------------------------------------------
# APPLY APPROVED CLEANING
# --------------------------------------------------

def apply_cleaning_node(state: AnalyticsState):

    dataset_id = state["dataset_id"]

    original_df = get_dataset(dataset_id)

    operations = state.get(
        "approved_cleaning_operations", []
    )

    errors = list(
        state.get("errors", [])
    )

    try:

        applied = apply_cleaning_operations(
            original_df,
            operations
        )

        # Support either:
        # DataFrame
        # (DataFrame, audit_log)
        # {"df": DataFrame, "audit_log": [...]}

        if isinstance(applied, tuple) and len(applied) == 2:

            cleaned_df, audit_log = applied

        elif isinstance(applied, dict):

            cleaned_df = applied.get(
                "df",
                applied.get("cleaned_df")
            )

            audit_log = applied.get(
                "audit_log",
                applied.get("log", [])
            )

        else:

            cleaned_df = applied
            audit_log = []

        if not hasattr(cleaned_df, "columns"):
            raise TypeError(
                "Cleaning function did not return a DataFrame."
            )

        # Update external store, not LangGraph state.
        update_dataset(
            dataset_id,
            cleaned_df
        )

        cleaner_result = dict(
            state.get("cleaner_result", {})
        )

        cleaner_result["application"] = {

            "status": "success",

            "operations_applied": to_plain(
                operations
            ),

            "audit_log": to_plain(
                audit_log
            ),

            "shape_before": list(
                original_df.shape
            ),

            "shape_after": list(
                cleaned_df.shape
            )
        }

        results = dict(
            state.get("agent_results", {})
        )

        results["cleaner"] = cleaner_result

        return {

            "cleaner_result": cleaner_result,

            "agent_results": results,

            "cleaning_status": "applied",

            "cleaning_log": to_plain(
                audit_log
            )
        }

    except Exception as exc:

        message = (
            f"{type(exc).__name__}: {exc}"
        )

        errors.append({
            "agent": "cleaner_apply",
            "error": message
        })

        cleaner_result = dict(
            state.get("cleaner_result", {})
        )

        cleaner_result["application"] = {
            "status": "error",
            "error": message
        }

        results = dict(
            state.get("agent_results", {})
        )

        results["cleaner"] = cleaner_result

        return {

            "cleaner_result": cleaner_result,

            "agent_results": results,

            "errors": errors,

            "cleaning_status": (
                "application_failed_original_data_retained"
            )
        }


# --------------------------------------------------
# BUILD WORKFLOW
# --------------------------------------------------

def create_analytics_workflow(
    adapters: Mapping[str, AgentAdapter],
    selected_agents: Sequence[str] | None = None,
    checkpointer=None
):

    unknown_agents = (
        set(adapters) - set(AGENT_ORDER)
    )

    if unknown_agents:
        raise ValueError(
            f"Unknown agents: {sorted(unknown_agents)}"
        )

    selected = (
        set(adapters)
        if selected_agents is None
        else set(selected_agents)
    )

    unknown_selected = selected - set(AGENT_ORDER)

    if unknown_selected:
        raise ValueError(
            f"Unknown selected agents: {sorted(unknown_selected)}"
        )

    unavailable = selected - set(adapters)

    if unavailable:
        raise ValueError(
            f"No adapter supplied for: {sorted(unavailable)}"
        )

    active_agents = [
        name for name in AGENT_ORDER
        if name in selected
    ]

    if not active_agents:
        raise ValueError("No agents selected.")

    graph = StateGraph(AnalyticsState)

    for name in active_agents:
        graph.add_node(
            name,
            make_agent_node(name, adapters[name])
        )

    if "cleaner" in active_agents:

        graph.add_node(
            "cleaning_approval",
            cleaning_approval_node
        )

        graph.add_node(
            "apply_cleaning",
            apply_cleaning_node
        )

    graph.add_edge(
        START,
        active_agents[0]
    )

    for index, name in enumerate(active_agents):

        next_node = (
            active_agents[index + 1]
            if index + 1 < len(active_agents)
            else END
        )

        if name == "cleaner":

            graph.add_conditional_edges(
                "cleaner",
                route_after_cleaner,
                {
                    "review": "cleaning_approval",
                    "skip_review": next_node
                }
            )

            graph.add_conditional_edges(
                "cleaning_approval",
                route_after_approval,
                {
                    "apply": "apply_cleaning",
                    "continue": next_node
                }
            )

            graph.add_edge(
                "apply_cleaning",
                next_node
            )

        else:

            graph.add_edge(
                name,
                next_node
            )

    return graph.compile(
        checkpointer=checkpointer
    )
