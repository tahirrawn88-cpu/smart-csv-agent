## Plot saving

## Report workflow

Type a query containing "report" or "insights" in the CLI to trigger the automated pipeline:

1. InsightTool runs EDA over the loaded DataFrame and returns a structured text summary.
2. The LLM rewrites those insights into a polished report.
3. A PDF is generated as `report.pdf` in the project directory (requires `reportlab`).

When you or the agent create charts using matplotlib (`plt`), any open figures are automatically saved to the `plots/` directory using a timestamped filename like `plot-YYYYMMDD-HHMMSS-1.png`. This works in headless environments as well. You can reference the saved file paths printed in the agent's response.


.\.venv\Scripts\activate
python main.py
