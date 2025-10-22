"""Exploratory Data Analysis helpers.

These functions operate on a provided pandas DataFrame and return
structured results along with any generated plots saved via
`services.plotting.save_open_figures`.
"""

from __future__ import annotations

from typing import List, Dict, Any

import pandas as pd

from services.plotting import plt, save_open_figures


def run_eda_task(df: pd.DataFrame | None, task: str) -> Dict[str, Any]:
    """Run a single EDA task and return a structured result with plots.

    Returns a dict like: { 'task': str, 'title': str, 'text': str, 'plots': list[str] }
    Supported tasks: 'missing_values', 'describe', 'correlations', 'numeric_distributions', 'top_categorical'
    """
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return {"task": task, "title": "No Data", "text": "No DataFrame loaded.", "plots": []}

    normalized_task = (task or "").strip().lower()
    title = normalized_task.replace("_", " ").title()
    text_lines: List[str] = []

    # Missing values analysis
    if normalized_task == "missing_values":
        missing = df.isnull().sum()
        if missing.sum() > 0:
            text_lines.append("Missing values detected (column -> count):")
            counts = missing[missing > 0].sort_values(ascending=False)
            for col, cnt in counts.items():
                text_lines.append(f"- {col}: {int(cnt)}")
            # Plot missing bar chart
            try:
                plt.figure(figsize=(6, 2.5 + 0.25 * len(counts)))
                counts.plot(kind="bar", color="#d62728")
                plt.title("Missing Values per Column")
                plt.ylabel("Count")
                plt.tight_layout()
            except Exception:
                pass
        else:
            text_lines.append("No missing values detected.")
        plots = save_open_figures()
        return {"task": normalized_task, "title": "Missing Values", "text": "\n".join(text_lines), "plots": plots}

    # Descriptive statistics
    if normalized_task == "describe":
        try:
            try:
                desc = df.describe(include="all").transpose()
            except Exception:
                desc = df.describe().transpose()
            text_lines.append(desc.to_string())
        except Exception as exc:
            text_lines.append(f"(error computing describe: {exc})")
        plots = save_open_figures()  # none expected
        return {"task": normalized_task, "title": "Descriptive Statistics", "text": "\n".join(text_lines), "plots": plots}

    # Correlation heatmap for numeric columns
    if normalized_task == "correlations":
        try:
            numeric_df = df.select_dtypes(include=["number"])
            if not numeric_df.empty:
                corr = numeric_df.corr(numeric_only=True)
                text_lines.append("Correlation matrix (numeric):")
                text_lines.append(corr.to_string())
                # Plot heatmap
                try:
                    import numpy as np  # noqa: F401  (used implicitly by matplotlib)
                    plt.figure(figsize=(8, 6))
                    im = plt.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
                    plt.colorbar(im, fraction=0.046, pad=0.04)
                    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right", fontsize=8)
                    plt.yticks(range(len(corr.index)), corr.index, fontsize=8)
                    plt.title("Correlation Heatmap (Numeric)")
                    plt.tight_layout()
                except Exception:
                    pass
            else:
                text_lines.append("No numeric columns detected.")
        except Exception as exc:
            text_lines.append(f"(error computing correlations: {exc})")
        plots = save_open_figures()
        return {"task": normalized_task, "title": "Numeric Correlations", "text": "\n".join(text_lines), "plots": plots}

    # Numeric distributions (histograms)
    if normalized_task == "numeric_distributions":
        try:
            numeric_cols = list(df.select_dtypes(include=["number"]).columns)
            if numeric_cols:
                # Grid of histograms (up to 4 per figure)
                cols_per_fig = 2
                rows_per_fig = 2
                per_fig = cols_per_fig * rows_per_fig
                for start in range(0, len(numeric_cols), per_fig):
                    batch = numeric_cols[start:start + per_fig]
                    plt.figure(figsize=(10, 6))
                    for index, col in enumerate(batch, start=1):
                        plt.subplot(rows_per_fig, cols_per_fig, index)
                        try:
                            df[col].dropna().hist(bins=15, color="#1f77b4")
                        except Exception:
                            pass
                        plt.title(f"{col} distribution", fontsize=9)
                        plt.tight_layout()
                text_lines.append("Histograms created for numeric columns: " + ", ".join(numeric_cols))
            else:
                text_lines.append("No numeric columns detected.")
        except Exception as exc:
            text_lines.append(f"(error computing numeric distributions: {exc})")
        plots = save_open_figures()
        return {"task": normalized_task, "title": "Numeric Distributions", "text": "\n".join(text_lines), "plots": plots}

    # Top categorical frequencies (bar charts per categorical column)
    if normalized_task == "top_categorical":
        try:
            categorical_columns = list(df.select_dtypes(include=["object", "category"]).columns)
            if categorical_columns:
                for col in categorical_columns:
                    try:
                        freq = df[col].astype(str).value_counts().head(5)
                        text_lines.append(f"Top values for {col}:")
                        text_lines.append(freq.to_string())
                        # Plot bar chart
                        plt.figure(figsize=(6, 3))
                        freq.plot(kind="bar", color="#2ca02c")
                        plt.title(f"Top values for {col}")
                        plt.ylabel("Count")
                        plt.tight_layout()
                    except Exception:
                        pass
            else:
                text_lines.append("No categorical columns detected.")
        except Exception as exc:
            text_lines.append(f"(error computing categorical frequencies: {exc})")
        plots = save_open_figures()
        return {"task": normalized_task, "title": "Top Categorical Frequencies", "text": "\n".join(text_lines), "plots": plots}

    return {"task": normalized_task, "title": title or "EDA", "text": "Task not recognized.", "plots": []}


__all__ = ["run_eda_task"]


