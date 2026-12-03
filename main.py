
import json
from pathlib import Path

import pandas as pd

from src.graph.supervisor import DataAnalysisSupervisor


def main():

    dataset_path = Path("data/titanic.csv")

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path.resolve()}"
        )

    df = pd.read_csv(dataset_path)

    question = (
        "Analyze this dataset. Identify important patterns, "
        "statistical insights, useful visualizations, "
        "and potential anomalies. Generate a final report."
    )

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    print("\nStarting Multi-Agent Data Analyst...\n")

    supervisor = DataAnalysisSupervisor()

    thread_id = "titanic-analysis-local"

    result = supervisor.start(
        df=df,
        user_question=question,
        thread_id=thread_id
    )

    # Continue after human approval pauses.
    while result["status"] == "awaiting_cleaning_approval":

        print("\n" + "=" * 50)
        print("CLEANING APPROVAL REQUIRED")
        print("=" * 50)

        for item in result["interrupts"]:

            payload = getattr(item, "value", item)

            print(
                json.dumps(
                    payload,
                    indent=2,
                    default=str
                )
            )

        print("\nEnter your decision:")
        print('Reject: {"approved": false}')
        print(
            'Approve: {"approved": true, "operations": [...]}'
        )

        raw = input("\nDecision: ").strip()

        try:
            decision = json.loads(raw)

            if not isinstance(decision, dict):
                raise ValueError(
                    "Enter a JSON object."
                )

        except (json.JSONDecodeError, ValueError) as exc:

            print("Invalid decision:", exc)

            decision = {
                "approved": False,
                "reason": "Invalid input"
            }

        result = supervisor.resume(
            thread_id=thread_id,
            decision=decision
        )

    print("\n" + "=" * 50)
    print("WORKFLOW FINISHED")
    print("=" * 50)

    print("Status:", result["status"])
    print("Cleaning:", result["cleaning_status"])

    print("\nErrors:")
    print(
        json.dumps(
            result["errors"],
            indent=2,
            default=str
        )
    )

    print("\nAgent Results:")

    for name, output in result["results"].items():

        print(f"\n{'=' * 15} {name.upper()} {'=' * 15}")

        print(
            json.dumps(
                output,
                indent=2,
                default=str
            )
        )


if __name__ == "__main__":
    main()
