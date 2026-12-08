
from pathlib import Path
from io import BytesIO
import hashlib
import json
import uuid

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.graph.supervisor import DataAnalysisSupervisor
from graph.data_store import get_dataset


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data(show_spinner=False)
def load_dataset(file_name: str, file_bytes: bytes) -> pd.DataFrame:

    extension = Path(file_name).suffix.lower()

    if extension == ".csv":
        try:
            df = pd.read_csv(BytesIO(file_bytes))
        except UnicodeDecodeError:
            df = pd.read_csv(
                BytesIO(file_bytes),
                encoding="latin-1"
            )

    elif extension == ".xlsx":
        df = pd.read_excel(
            BytesIO(file_bytes),
            engine="openpyxl"
        )

    else:
        raise ValueError("Only CSV and XLSX files are supported.")

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    if len(df.columns) == 0:
        raise ValueError("The dataset contains no columns.")

    return df


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def get_supervisor():

    # Keep the same Supervisor and MemorySaver
    # across Streamlit reruns.

    if "supervisor" not in st.session_state:

        st.session_state["supervisor"] = (
            DataAnalysisSupervisor()
        )

    return st.session_state["supervisor"]


def answer_to_text(answer):

    if isinstance(answer, str):
        return answer

    if isinstance(answer, list):

        parts = []

        for item in answer:

            if isinstance(item, dict):

                content = item.get("text")

                if content:
                    parts.append(str(content))

        if parts:
            return "\n\n".join(parts)

    if answer is None:
        return "No response was returned."

    return json.dumps(
        answer,
        indent=2,
        default=str
    )


def parse_tool_results(agent_result):

    parsed = []

    if not isinstance(agent_result, dict):
        return parsed

    for item in agent_result.get("tool_results", []):

        raw = item.get("result")

        if isinstance(raw, dict):
            payload = raw

        elif isinstance(raw, str):

            try:
                payload = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                payload = {"raw_result": raw}

        else:
            payload = {"raw_result": str(raw)}

        parsed.append({
            "tool": item.get("tool", "unknown"),
            "payload": payload
        })

    return parsed


def safe_generated_file(file_path, allowed_directory):

    """
    Allow access only to generated files inside
    the expected output directory.
    """

    if not file_path:
        return None

    root = Path(allowed_directory).resolve()
    candidate = Path(str(file_path)).resolve()

    if root not in candidate.parents:
        return None

    if not candidate.is_file():
        return None

    return candidate


def get_interrupt_payloads(result):

    payloads = []

    for interrupt_item in result.get("interrupts", []):

        payload = getattr(
            interrupt_item,
            "value",
            interrupt_item
        )

        if isinstance(payload, dict):
            payloads.append(payload)

    return payloads


# ==================================================
# CHART DISPLAY
# ==================================================

def render_visualizations(agent_result):

    tool_results = parse_tool_results(agent_result)

    charts = []

    for item in tool_results:

        payload = item["payload"]

        if (
            item["tool"] == "generate_chart"
            and payload.get("status") == "success"
            and payload.get("chart_path")
        ):
            charts.append(payload)

    if not charts:

        st.info("No successfully generated charts were returned.")
        return

    st.subheader("Generated Visualizations")

    for chart in charts:

        chart_path = safe_generated_file(
            chart.get("chart_path"),
            "outputs/charts"
        )

        title = chart.get(
            "title",
            "Generated Chart"
        )

        with st.expander(title, expanded=True):

            if chart_path is None:

                st.warning(
                    "The chart was reported as generated, "
                    "but its HTML file could not be found "
                    "in the charts directory."
                )

                st.code(chart.get("chart_path", ""))
                continue

            try:

                html_content = chart_path.read_text(
                    encoding="utf-8"
                )

                if chart_path.stat().st_size > 15 * 1024 * 1024:
                    st.warning("Chart file is too large to embed.")
                    continue

                components.html(
                    html_content,
                    height=550,
                    scrolling=True
                )

                st.caption(str(chart_path))

            except OSError as exc:

                st.error(f"Could not display chart: {exc}")


# ==================================================
# REPORT DISPLAY
# ==================================================

def render_report(agent_result):

    if not isinstance(agent_result, dict):
        st.info("No report result available.")
        return

    if agent_result.get("status") == "error":

        st.error(
            agent_result.get(
                "error",
                "Report generation failed."
            )
        )

        return

    st.markdown(
        answer_to_text(agent_result.get("answer"))
    )

    saved_report_path = None

    for item in parse_tool_results(agent_result):

        if item["tool"] == "save_report":

            payload = item["payload"]

            if payload.get("status") == "success":
                saved_report_path = payload.get("file_path")

    if not saved_report_path:
        st.info("No successful report-save operation was confirmed.")
        return

    report_path = safe_generated_file(
        saved_report_path,
        "outputs/reports"
    )

    if report_path is None:

        st.warning(
            "The report was saved according to the agent, "
            "but the file could not be found."
        )

        return

    try:

        report_markdown = report_path.read_text(
            encoding="utf-8"
        )

        st.divider()
        st.subheader("Final Analysis Report")

        st.download_button(
            label="Download Markdown Report",
            data=report_markdown,
            file_name="data_analysis_report.md",
            mime="text/markdown"
        )

        with st.expander("View complete report", expanded=True):
            st.markdown(report_markdown)

    except OSError as exc:

        st.error(f"Could not read report: {exc}")


# ==================================================
# CLEANING APPROVAL INTERFACE
# ==================================================

def render_cleaning_approval(result):

    pending = get_interrupt_payloads(result)

    if not pending:
        return

    supervisor = get_supervisor()

    thread_id = st.session_state["analysis_thread_id"]

    payload = pending[0]

    plan = payload.get("cleaning_plan", {})

    operations = plan.get("proposed_operations", [])

    recommendations = plan.get("recommendations", [])

    recommendation_by_id = {
        item.get("operation_id"): item
        for item in recommendations
    }

    st.divider()

    st.warning("Human approval required before cleaning.")

    st.markdown(
        payload.get(
            "message",
            "Review the proposed cleaning operations."
        )
    )

    findings = payload.get("findings", {})

    with st.expander("Data-quality findings", expanded=False):

        st.json(findings)

    st.subheader("Proposed Cleaning Operations")

    if not operations:

        st.info("No proposed cleaning operations.")
        return

    selected_operations = []

    with st.form(
        key=f"cleaning_approval_{thread_id}"
    ):

        st.caption(
            "Select the operations you want to apply. "
            "Nothing changes until you approve."
        )

        for index, operation in enumerate(operations):

            operation_id = operation.get(
                "operation_id",
                f"operation_{index}"
            )

            recommendation = recommendation_by_id.get(
                operation_id,
                {}
            )

            column = operation.get(
                "column",
                "Entire dataset"
            )

            action = recommendation.get(
                "recommended_action",
                operation.get("action", "Cleaning operation")
            )

            issue = recommendation.get(
                "issue",
                ""
            )

            risk = recommendation.get(
                "risk",
                ""
            )

            with st.container(border=True):

                checked = st.checkbox(
                    f"{column}: {action}",
                    value=False,
                    key=f"{thread_id}_{operation_id}"
                )

                if issue:
                    st.caption(f"Issue: {issue}")

                if risk:
                    st.caption(f"Risk: {risk}")

                if checked:
                    selected_operations.append(operation)

        approve_button, reject_button = st.columns(2)

        with approve_button:

            approve_clicked = st.form_submit_button(
                "Approve selected operations",
                type="primary",
                use_container_width=True
            )

        with reject_button:

            reject_clicked = st.form_submit_button(
                "Reject and continue",
                use_container_width=True
            )

    if approve_clicked:

        if not selected_operations:

            st.warning(
                "Select at least one operation before approving."
            )

        else:

            decision = {
                "approved": True,
                "operations": selected_operations
            }

            try:

                with st.spinner("Applying approved cleaning operations..."):

                    resumed_result = supervisor.resume(
                        thread_id=thread_id,
                        decision=decision
                    )

                st.session_state["analysis_result"] = resumed_result

                st.rerun()

            except Exception as exc:

                st.error(f"Could not resume workflow: {exc}")

    if reject_clicked:

        decision = {
            "approved": False,
            "reason": "Rejected from the dashboard."
        }

        try:

            with st.spinner("Continuing without cleaning..."):

                resumed_result = supervisor.resume(
                    thread_id=thread_id,
                    decision=decision
                )

            st.session_state["analysis_result"] = resumed_result

            st.rerun()

        except Exception as exc:

            st.error(f"Could not resume workflow: {exc}")


# ==================================================
# AGENT RESULTS
# ==================================================

def render_agent_results(results):

    profiler_tab, cleaner_tab, analyst_tab, visualizer_tab, anomaly_tab, report_tab = st.tabs(
        [
            "Profiler",
            "Cleaner",
            "Analyst",
            "Visualizations",
            "Anomalies",
            "Final Report"
        ]
    )

    # --------------------------------------------------
    # PROFILER
    # --------------------------------------------------

    with profiler_tab:

        output = results.get("profiler")

        if not output:
            st.info("Profiler has not returned results yet.")

        elif output.get("status") == "error":
            st.error(output.get("error"))

        else:

            st.subheader("Dataset Profile")
            st.json(output)

    # --------------------------------------------------
    # CLEANER
    # --------------------------------------------------

    with cleaner_tab:

        output = results.get("cleaner")

        if not output:
            st.info("Cleaner has not returned results yet.")

        elif output.get("status") == "error":
            st.error(output.get("error"))

        else:

            st.subheader("Cleaning Plan")

            st.write(
                output.get(
                    "note",
                    output.get("plan", {}).get("summary", "")
                )
            )

            st.json(output.get("findings", {}))

            st.markdown("#### Proposed Operations")

            st.json(
                output.get("plan", {}).get(
                    "proposed_operations",
                    []
                )
            )

            application = (
                output.get("application")
                or output.get("plan", {}).get("application")
            )

            if application:

                st.markdown("#### Cleaning Application")

                st.json(application)

    # --------------------------------------------------
    # ANALYST
    # --------------------------------------------------

    with analyst_tab:

        output = results.get("analyst")

        if not output:
            st.info("Analyst has not returned results yet.")

        elif output.get("status") == "error":
            st.error(output.get("error"))

        else:

            st.markdown(
                answer_to_text(output.get("answer"))
            )

    # --------------------------------------------------
    # VISUALIZER
    # --------------------------------------------------

    with visualizer_tab:

        output = results.get("visualizer")

        if not output:
            st.info("Visualizer has not returned results yet.")

        elif output.get("status") == "error":
            st.error(output.get("error"))

        else:

            st.markdown(
                answer_to_text(output.get("answer"))
            )

            render_visualizations(output)

    # --------------------------------------------------
    # ANOMALY DETECTOR
    # --------------------------------------------------

    with anomaly_tab:

        output = results.get("anomaly")

        if not output:
            st.info("Anomaly Detector has not returned results yet.")

        elif output.get("status") == "error":
            st.error(output.get("error"))

        else:

            st.markdown(
                answer_to_text(output.get("answer"))
            )

    # --------------------------------------------------
    # REPORT
    # --------------------------------------------------

    with report_tab:

        output = results.get("report")

        if not output:
            st.info("Report Generator has not returned results yet.")

        else:
            render_report(output)


# ==================================================
# DASHBOARD HEADER
# ==================================================

st.title("📊 AI Data Analyst")

st.caption(
    "Multi-agent automated data analysis, "
    "visualization and intelligent reporting."
)

with st.sidebar:

    st.title("Workspace")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx"],
        help="Upload a CSV or Excel XLSX file."
    )

    st.divider()

    st.markdown("### AI Agents")

    agent_names = [
        "Data Profiler",
        "Data Cleaner",
        "Data Analyst",
        "Visualization Agent",
        "Anomaly Detector",
        "Report Generator"
    ]

    for agent_name in agent_names:
        st.write(f"🤖 {agent_name}")


if uploaded_file is None:

    st.info("Upload a dataset to start your analysis.")

    st.markdown(
        """
        ### Your AI analysis workspace

        - Automated data profiling
        - Intelligent data-quality assessment
        - Statistical analysis and insights
        - Interactive Plotly visualizations
        - Anomaly detection
        - Cleaning approval
        - Downloadable reports
        """
    )

    st.stop()


# ==================================================
# LOAD THE UPLOADED DATASET
# ==================================================

file_bytes = uploaded_file.getvalue()

fingerprint = hashlib.sha256(
    uploaded_file.name.encode("utf-8") + file_bytes
).hexdigest()

try:

    df = load_dataset(
        uploaded_file.name,
        file_bytes
    )

except Exception as exc:

    st.error(f"Dataset loading failed: {exc}")
    st.stop()


# Reset displayed results if a different dataset is uploaded.

if st.session_state.get("upload_fingerprint") != fingerprint:

    st.session_state["upload_fingerprint"] = fingerprint

    st.session_state.pop("analysis_result", None)
    st.session_state.pop("analysis_thread_id", None)
    st.session_state.pop("analysis_fingerprint", None)


# ==================================================
# DATASET PREVIEW AND METRICS
# ==================================================

st.success(
    f"Dataset loaded: {uploaded_file.name}"
)

thread_id = st.session_state.get("analysis_thread_id")

# Show the latest stored version after approved cleaning.
display_df = df

if (
    thread_id
    and st.session_state.get("analysis_fingerprint") == fingerprint
):
    try:
        display_df = get_dataset(thread_id)
    except (KeyError, Exception):
        display_df = df


rows, columns = display_df.shape

missing_cells = int(
    display_df.isna().sum().sum()
)

duplicates = int(
    display_df.duplicated().sum()
)

st.subheader("Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Rows", f"{rows:,}")
col2.metric("Columns", f"{columns:,}")
col3.metric("Missing Cells", f"{missing_cells:,}")
col4.metric("Duplicate Rows", f"{duplicates:,}")


with st.expander("Preview uploaded dataset", expanded=True):

    st.dataframe(
        display_df.head(100),
        use_container_width=True,
        height=350
    )


# ==================================================
# RUN THE AI AGENTS
# ==================================================

st.divider()

st.subheader("AI Analysis")

question = st.text_area(
    "What should the AI agents investigate?",
    value=(
        "Analyze this dataset. Identify important patterns, "
        "statistical insights, useful visualizations, "
        "and potential anomalies. Generate a final report."
    ),
    height=110
)

if st.button(
    "🚀 Run AI Analysis",
    type="primary",
    use_container_width=True
):

    if not question.strip():

        st.error("Please enter an analysis question.")

    else:

        try:

            supervisor = get_supervisor()

            new_thread_id = (
                "dashboard-" + uuid.uuid4().hex
            )

            with st.spinner(
                "Running the six AI agents. Please keep this dashboard open..."
            ):

                result = supervisor.start(
                    df=df,
                    user_question=question,
                    thread_id=new_thread_id
                )

            st.session_state["analysis_result"] = result

            st.session_state["analysis_thread_id"] = new_thread_id

            st.session_state["analysis_fingerprint"] = fingerprint

            st.rerun()

        except Exception as exc:

            st.error(f"Could not start analysis: {exc}")


# ==================================================
# DISPLAY WORKFLOW RESULTS
# ==================================================

result = st.session_state.get("analysis_result")

if result and (
    st.session_state.get("analysis_fingerprint") == fingerprint
):

    st.divider()

    st.subheader("Workflow Status")

    status = result.get("status", "unknown")

    if status == "completed":

        st.success("All selected workflow steps completed.")

    elif status == "awaiting_cleaning_approval":

        st.warning("Waiting for your cleaning approval.")

    elif status == "completed_with_warnings":

        st.warning("Workflow completed with warnings.")

    else:

        st.info(f"Workflow status: {status}")

    st.write(
        "Cleaning status:",
        result.get("cleaning_status", "not_started")
    )

    errors = result.get("errors", [])

    if errors:

        with st.expander("Workflow errors", expanded=True):
            st.json(errors)

    warnings = result.get("warnings", [])

    if warnings:

        with st.expander("Workflow warnings"):
            st.json(warnings)

    # Show approval controls while the graph is paused.
    if status == "awaiting_cleaning_approval":

        render_cleaning_approval(result)

    # Display all results available so far.
    render_agent_results(
        result.get("results", {})
    )

    st.caption(
        f"Workflow ID: {result.get('thread_id', '')}"
    )
