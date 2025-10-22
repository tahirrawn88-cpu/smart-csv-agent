"""Reporting helpers powered by the local LLM (Ollama).

Turns raw EDA insight text into a polished report via a concise prompt.
"""

from __future__ import annotations

from langchain_ollama import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


REPORT_PROMPT = (
    "You are a professional data analyst. You will receive raw analysis output and must "
    "turn it into a polished, structured report text. The report should contain: \n"
    "1) Title and short intro about the dataset\n"
    "2) Summary of key statistics\n"
    "3) Insights with explanations (correlations, missing data, etc.)\n"
    "4) Optional charts descriptions\n"
    "5) A clear conclusion\n"
    "Make the language human-friendly, not too technical.\n"
)


def polish_report(insights_text: str) -> str:
    """Use the local LLM to convert raw insights into a polished narrative."""
    llm = ChatOllama(model="mistral:latest", temperature=0.2)
    prompt = PromptTemplate(
        template=REPORT_PROMPT + "\n\nRaw insights:\n{insights}\n\nPolished Report:",
        input_variables=["insights"],
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"insights": insights_text or ""})


__all__ = ["polish_report"]


