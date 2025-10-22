"""Legacy agent configuration helpers.

These remain for backward compatibility if other scripts import them.
They are not used by the refactored entrypoint, but kept stable.
"""

from __future__ import annotations

import re
import json
from typing import Any, Dict


def extract_code_from_response(text: str) -> str:
    """Extract the first fenced python code block. If none, return raw text."""
    match = re.search(r"```(?:python)?\n([\s\S]*?)```", text, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # sometimes model returns code without fences
    return text.strip()


def generate_code_from_question(llm, question: str, schema_hint: Dict[str, Any] | None = None) -> str:
    """Ask the LLM to write python/pandas code that uses `df` and sets `result`.

    Returns the code string (no fences).
    """
    schema_text = ""
    if schema_hint:
        schema_text = (
            f"Dataset has {schema_hint.get('rows')} rows and {schema_hint.get('cols')} cols. "
            f"Columns: {', '.join(schema_hint.get('columns', [])[:20])}."
        )

    prompt = f"""
You are a python data assistant. A pandas DataFrame variable named `df` is available.
Write a Python snippet (pandas) that answers the user's question below and assign the final answer to a variable called `result`.
Do NOT include any imports or file operations. Use only `pd` and `df` (and `plt` for plotting if needed).
If producing a plot, call `plt.savefig('plot.png')` or rely on the runtime to detect open figures.
Output only the python code inside a single fenced ```python block — no explanation.

Dataset hint: {schema_text}

User question: {question}
"""
    resp = llm(prompt)
    code = extract_code_from_response(resp)
    return code


def explain_result(llm, question: str, code: str, execution_output: Dict[str, Any] | str) -> str:
    """Ask the model to produce a short human explanation of the execution output."""
    if not isinstance(execution_output, str):
        try:
            execution_text = json.dumps(execution_output, indent=2, default=str)
        except Exception:
            execution_text = str(execution_output)
    else:
        execution_text = execution_output

    prompt = f"""
You are a helpful analyst. The user asked: {question}
The python code run was:
{code}

The execution output was:
{execution_text}

Provide a brief, clear explanation for a non-technical reader.
"""
    return llm(prompt)