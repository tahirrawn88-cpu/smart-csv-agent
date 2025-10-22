from langchain.tools import Tool
import pandas as pd
from typing import List
from tools import pandas_tool
from services.eda import run_eda_task as run_eda_task_service


def _format_section(title: str, body_lines: List[str]) -> str:
    """Format a section with a title and bullet-like indented lines."""
    if not body_lines:
        return f"## {title}\n(none)"
    body = "\n".join(body_lines)
    return f"## {title}\n{body}"


def _safe_describe(df: pd.DataFrame) -> str:
    try:
        desc = df.describe(include="all").transpose()
        return desc.to_string()
    except Exception:
        try:
            desc = df.describe().transpose()
            return desc.to_string()
        except Exception:
            return "(could not compute describe)"


def run_insight_eda(_: str) -> dict:
    """Run a multi-step EDA by delegating specific tasks to pandas_tool.run_eda_task.

    Returns a structured dict: { 'sections': [ {title, text, plots, task}... ] }
    """
    df = pandas_tool.global_df
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {"sections": [{"title": "No Data", "text": "No data is loaded.", "plots": [], "task": "no_data"}]}

    tasks = [
        "missing_values",
        "describe",
        "correlations",
        "numeric_distributions",
        "top_categorical",
    ]

    sections: List[dict] = []
    for t in tasks:
        try:
            sec = run_eda_task_service(df, t)
            # Normalize structure
            sections.append({
                "task": sec.get("task", t),
                "title": sec.get("title", t.title()),
                "text": sec.get("text", ""),
                "plots": list(sec.get("plots", [])),
            })
        except Exception as e:
            sections.append({
                "task": t,
                "title": t.title(),
                "text": f"(error running task: {e})",
                "plots": [],
            })

    return {"sections": sections}


InsightTool = Tool(
    name="InsightTool",
    func=run_insight_eda,
    description=(
        "Run multi-step EDA producing text and plots by delegating to PandasTool. "
        "Returns structured sections including titles, text, and plot file paths."
    ),
)


