import os


def generate_pdf_report(report_text: str, output_path: str | None = None, images: list[str] | None = None) -> str:
    """Generate a PDF report that includes text and optional images (plots).

    - report_text: full narrative text
    - images: list of file paths (PNG) to embed in order
    """
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.pagesizes import A4

    path = output_path or os.path.join(os.getcwd(), "report.pdf")
    styles = getSampleStyleSheet()
    story = []

    # Text content
    for line in (report_text or "").split("\n"):
        story.append(Paragraph(line, styles["Normal"]))
        story.append(Spacer(1, 10))

    # Images
    for img_path in (images or []):
        try:
            if os.path.exists(img_path):
                story.append(Spacer(1, 10))
                story.append(Image(img_path, width=500, height=350, hAlign='CENTER'))
                story.append(Spacer(1, 20))
        except Exception:
            # Skip any problematic image to avoid breaking the whole report
            continue

    doc = SimpleDocTemplate(path, pagesize=A4)
    doc.build(story)
    return path


