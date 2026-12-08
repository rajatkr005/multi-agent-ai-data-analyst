
from pathlib import Path


REPORT_DIR = Path("outputs") / "reports"


def save_analysis_report(report_markdown: str) -> dict:
    """Save a generated analysis report as a Markdown file."""

    if not isinstance(report_markdown, str):
        raise TypeError("Report must be a string.")

    if not report_markdown.strip():
        raise ValueError("Report cannot be empty.")

    if len(report_markdown) > 100_000:
        raise ValueError("Report exceeds the maximum allowed size.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "data_analysis_report.md"

    report_path.write_text(
        report_markdown,
        encoding="utf-8",
    )

    return {
        "status": "success",
        "file_path": str(report_path),
        "file_type": "Markdown",
        "characters": len(report_markdown),
    }
