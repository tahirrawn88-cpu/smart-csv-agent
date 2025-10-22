from langchain.tools import Tool
import pandas as pd
import re
from services.plotting import plt, save_open_figures

# Global dataframe shared between functions
global_df = None  
# Persist the last computed result across tool invocations
last_result = None

def _extract_clean_code(raw: str) -> str:
    '''Extract python code from backticks/triple-fences and unwrap bad patterns.

    Handles cases like:
    - `df.groupby(...).mean()`
    - ```python\nresult = df...\n```
    - result = """df.groupby(...).mean()"""
    '''
    text = raw.strip()

    # First try to capture any fenced block anywhere in the text
    fence_match = re.search(r"```(?:python)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()

    # Unwrap the first single-backtick segment, even if extra text trails after it
    single_bt = re.search(r"`([^`]+)`", text)
    if single_bt:
        text = single_bt.group(1).strip()

    # Unwrap result = """ ... """ where the inner triple-quoted string is actual code
    triple_assign = re.fullmatch(r"result\s*=\s*\"\"\"([\s\S]*?)\"\"\"", text)
    if triple_assign:
        text = triple_assign.group(1).strip()

    return text


def _is_probably_expression(line: str) -> bool:
    """Heuristic to decide if a single line is an expression we can eval."""
    keywords = (
        " return ",
        " def ",
        " class ",
        " for ",
        " while ",
        " if ",
        " with ",
        " try ",
        " except ",
        " finally ",
        " import ",
        " from ",
    )
    s = line.strip()
    if not s:
        return False
    # If line starts with a variable assignment, it's not a pure expression
    if re.match(r"^\s*[A-Za-z_][A-Za-z0-9_\[\]\.]*\s*=", s):
        return False
    if any(kw in s for kw in keywords):
        return False
    return True


def _normalize_column_name_literals(code_text: str, df: pd.DataFrame | None) -> str:
    """Replace any string literal that equals a column name (case-insensitive)
    with the DataFrame's canonical column casing. This helps when the model
    writes 'Sales' but the real column is 'sales'.
    """
    if df is None or not hasattr(df, "columns"):
        return code_text

    # Build a mapping from lowercase -> original column
    case_map = {str(col).lower(): str(col) for col in df.columns}
    if not case_map:
        return code_text

    def repl(match: re.Match) -> str:
        quote = match.group(1)
        inner = match.group(2)
        canonical = case_map.get(inner.lower())
        if canonical is None:
            return match.group(0)
        return f"{quote}{canonical}{quote}"

    # Replace single or double quoted literals
    # Handles contexts like ["Sales"], ['month'], groupby('Month'), etc.
    return re.sub(r"([\'\"])\s*([^\1]*?)\s*\1", repl, code_text)


def run_pandas_query(code: str):
    """Safely execute Pandas code using the global df.

    Improvements:
    - Sanitizes backticks and code fences
    - Allows one-line expressions by auto-assigning to `result`
    - Preserves the existing basic safety filter
    """
    global global_df, last_result
    local_env = {"pd": pd, "df": global_df, "result": last_result, "plt": plt}

    try:
        cleaned = _extract_clean_code(code)
        cleaned = _normalize_column_name_literals(cleaned, global_df)

        # Basic safety filter to block dangerous operations
        blocked_keywords = ["import", "os.", "sys.", "open(", "exec(", "eval("]
        for kw in blocked_keywords:
            if kw in cleaned:
                return {"error": f"Code blocked by sanitizer: {kw}"}

        # If user didn't assign to result, try to treat it as an expression
        assigns_result = re.search(r"(^|\n)\s*result\s*=", cleaned) is not None
        if not assigns_result:
            lines = [ln for ln in cleaned.splitlines() if ln.strip()]
            if len(lines) == 1 and _is_probably_expression(lines[0]):
                # Evaluate the expression directly into result
                local_env["result"] = eval(lines[0], {}, local_env)
                last_result = local_env["result"]
                saved = save_open_figures()
                text = str(local_env["result"]) if local_env["result"] is not None else ""
                if saved:
                    text = f"{text}\n🖼️ Saved plots: {', '.join(saved)}" if text else f"🖼️ Saved plots: {', '.join(saved)}"
                return text

        # Otherwise, execute as-is
        exec(cleaned, {}, local_env)
        result = local_env.get("result", None)
        if result is not None:
            last_result = result
            saved = save_open_figures()
            text = str(result)
            if saved:
                text = f"{text}\n🖼️ Saved plots: {', '.join(saved)}"
            return text

        # As a fallback, try to evaluate the last non-empty line as an expression
        lines = [ln for ln in cleaned.splitlines() if ln.strip()]
        if lines and _is_probably_expression(lines[-1]):
            try:
                local_env["result"] = eval(lines[-1], {}, local_env)
                last_result = local_env["result"]
                saved = save_open_figures()
                text = str(local_env["result"]) if local_env["result"] is not None else ""
                if saved:
                    text = f"{text}\n🖼️ Saved plots: {', '.join(saved)}" if text else f"🖼️ Saved plots: {', '.join(saved)}"
                return text
            except Exception:
                pass

        saved = save_open_figures()
        if saved:
            return f"✅ Code executed successfully.\n🖼️ Saved plots: {', '.join(saved)}"
        return "✅ Code executed successfully, but no variable named 'result' was returned."

    except Exception as e:
        return f"❌ Error executing code: {e}"


# Define the LangChain Tool
PandasTool = Tool(
    name="PandasTool",
    func=run_pandas_query,
    description=(
        "Run Python Pandas code on the loaded DataFrame (as `df`). "
        "Prefer assigning the final value to `result`. Backticks and fenced code are supported. "
        "For plotting, use `plt` (matplotlib); figures are auto-saved to the `plots/` folder."
    ),
)


__all__ = ["PandasTool", "global_df", "last_result"]