"""Factory to build the LangChain Agent for data analysis.

Wires up the local Ollama LLM, memory, and the tool set (PandasTool,
InsightTool). Also enriches the PandasTool description with dataset
schema hints to guide code generation.
"""

from __future__ import annotations

from typing import Any

from langchain_ollama import ChatOllama
from langchain.agents import initialize_agent, AgentType
from langchain.memory import ConversationBufferMemory
from langchain.agents.agent import AgentExecutor

from tools import pandas_tool
from tools.insight_tool import InsightTool


def _build_schema_hint(df) -> dict | None:
    try:
        columns = list(df.columns)
        rows, cols_count = df.shape
        sample = df.iloc[0].to_dict() if rows > 0 else {}
        return {
            "rows": rows,
            "cols": cols_count,
            "columns": columns,
            "sample": sample,
        }
    except Exception:
        return None


def create_agent() -> AgentExecutor:
    """Create and configure the LangChain agent."""

    llm = ChatOllama(
        model="mistral:latest",
        temperature=0.2,
    )
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

    # Refresh tool description with schema hints (columns + one sample row)
    schema = _build_schema_hint(pandas_tool.global_df)
    if schema and isinstance(pandas_tool.PandasTool.description, str):
        sample_preview = ", ".join(f"{k}={v}" for k, v in list(schema.get("sample", {}).items()))
        cols_preview = ", ".join(schema.get("columns", []))
        pandas_tool.PandasTool.description = (
            "Run Python Pandas code on the loaded DataFrame (as `df`). "
            "Prefer assigning the final value to `result`. Backticks and fenced code are supported. "
            "For charts, use `plt` (matplotlib); figures are auto-saved to the `plots/` folder. "
            f"Columns: {cols_preview}. "
            f"Sample row: {sample_preview}. "
            "Do not import or read files; the DataFrame is already loaded."
        )

    agent: AgentExecutor = initialize_agent(
        tools=[pandas_tool.PandasTool, InsightTool],
        llm=llm,
        agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        memory=memory,
        verbose=True,
        handle_parsing_errors=True,
    )
    return agent


__all__ = ["create_agent"]


