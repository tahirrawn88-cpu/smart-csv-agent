import os
from dotenv import load_dotenv

# Import custom modules
from utils.file_loader import load_csv
from tools import pandas_tool
from tools.insight_tool import InsightTool
from utils.pdf_generator import generate_pdf_report
from agent.agent_builder import create_agent
from agent.reporting import polish_report

load_dotenv()

load_dotenv()


if __name__ == "__main__":
    # Step 1: Load your dataset
    file_path = input("📂 Enter path to your CSV file: ")
    pandas_tool.global_df = load_csv(file_path)

    # Step 2: Create the AI Data Analyst Agent
    agent = create_agent()

    # Step 3: Start interactive session
    print("\n🤖 Ask questions about your data! (type 'exit' to quit)\n")
    while True:
        query = input("🧠 You: ")
        if query.lower() in ["exit", "quit"]:
            print("👋 Goodbye!")
            break

        try:
            lower = query.lower()

            if any(k in lower for k in ["full report", "report", "insight", "insights"]):
                # 1) Run insight tool to get structured sections with plots
                insights_struct = InsightTool.func("")
                # Backward compatibility if it returns text
                if isinstance(insights_struct, str):
                    insights_text = insights_struct
                    all_plots = []
                else:
                    sections = insights_struct.get("sections", []) if isinstance(insights_struct, dict) else []
                    insights_text_lines = []
                    all_plots = []
                    for sec in sections:
                        title = sec.get("title", "Section")
                        text = sec.get("text", "")
                        insights_text_lines.append(f"## {title}\n{text}")
                        for p in sec.get("plots", []):
                            all_plots.append(p)
                    insights_text = "\n\n".join(insights_text_lines)

                # 2) Use LLM to polish into a report
                report_text = polish_report(insights_text)

                # 3) Generate PDF
                try:
                    output_path = generate_pdf_report(report_text, images=all_plots)
                    print(f"\n📄 Report saved to: {output_path}\n")
                except Exception as e:
                    print(f"⚠️ Could not generate PDF automatically: {e}")

                print(f"\n📊 Insights:\n{insights_text}\n")
                if all_plots:
                    print(f"🖼️ Embedded plots: {', '.join(all_plots)}")
                print(f"\n📝 Polished Report:\n{report_text}\n")
                continue

            # Default: delegate to agent (Q&A on data)
            response = agent.invoke({"input": query})
            output = response.get("output") if isinstance(response, dict) else response
            print(f"\n📊 Agent:\n{output}\n")
        except Exception as e:
            print(f"❌ Error: {e}")
