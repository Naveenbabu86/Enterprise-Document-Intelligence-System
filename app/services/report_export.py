"""Export saved analysis and comparison reports to downloadable formats."""
from __future__ import annotations

from html import escape
from io import BytesIO
from typing import Literal

from app.ai_module.schemas import CompareResponse, DocumentAnalysis, SavedReport

ReportFormat = Literal["pdf", "docx"]


def _report_sections(report: SavedReport) -> tuple[str, list[tuple[str, list[str]]]]:
    """Converts a saved report into titled sections for export."""
    filename = " / ".join(report.filenames)
    if report.workflow == "analysis":
        result = DocumentAnalysis.model_validate(report.result)
        return result.title or filename, [
            ("Document", [filename]),
            ("Summary", [result.summary]),
            ("Key topics", result.keywords or ["None reported."]),
            ("Details", [f"Language: {result.language}", f"Pages: {result.page_count}"]),
        ]

    result = CompareResponse.model_validate(report.result)
    sections: list[tuple[str, list[str]]] = [
        ("Documents", [f"Reference: {report.filenames[0]}", f"Second document: {report.filenames[1]}"]),
    ]
    if result.overview:
        sections.extend([
            ("Overview", [result.overview.overview]),
            ("Differences", result.overview.differences or ["None reported."]),
            ("Similarities", result.overview.similarities or ["None reported."]),
        ])
    changes = []
    for item in result.changes:
        if item.page:
            page_label = f"Page {item.page}"
            if item.reference_page is None and item.actual_page is not None:
                page_label = f"Added page {item.actual_page}"
            elif item.reference_page is not None and item.actual_page is None:
                page_label = f"Removed page {item.reference_page}"
            elif item.reference_page is not None and item.actual_page is not None:
                page_label = f"Reference page {item.reference_page} / second document page {item.actual_page}"
        else:
            page_label = "Section"
        changes.append(f"{page_label} ({'changed' if item.changed else 'unchanged'}): {item.summary}")
    sections.append(("Page and section results", changes or ["No changes were reported."]))
    if result.reference_sections:
        sections.append(("Reference section summaries", result.reference_sections))
    if result.actual_sections:
        sections.append(("Second document section summaries", result.actual_sections))
    sections.append(("Document details", [
        f"Comparison type: {result.comparison_kind}",
        f"Reference pages: {result.reference_pages}",
        f"Second document pages: {result.actual_pages}",
    ]))
    return "Document comparison", sections


def _append_review(sections: list[tuple[str, list[str]]], report: SavedReport) -> None:
    """Adds review status, feedback, and revision details to the export."""
    if report.note:
        sections.append(("Review note", [report.note]))
    sections.append(("Report details", [
        f"Review status: {report.status.replace('_', ' ').title()}",
        f"Generated: {report.created_at}",
    ]))


def export_report(report: SavedReport, file_format: ReportFormat) -> bytes:
    """Builds the requested PDF or DOCX representation of a saved report."""
    title, sections = _report_sections(report)
    _append_review(sections, report)
    if file_format == "docx":
        return _export_docx(title, sections)
    return _export_pdf(title, sections)


def _export_docx(title: str, sections: list[tuple[str, list[str]]]) -> bytes:
    """Creates a Word document containing the report sections."""
    from docx import Document

    document = Document()
    document.add_heading(title, 0)
    for heading, items in sections:
        document.add_heading(heading, level=1)
        for item in items:
            document.add_paragraph(item, style="List Bullet" if len(items) > 1 else "Normal")
    output = BytesIO()
    document.save(output)
    return output.getvalue()


def _export_pdf(title: str, sections: list[tuple[str, list[str]]]) -> bytes:
    """Creates a PDF containing the report sections."""
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    output = BytesIO()
    styles = getSampleStyleSheet()
    story = [Paragraph(escape(title), styles["Title"]), Spacer(1, 0.18 * inch)]
    for heading, items in sections:
        story.append(Paragraph(escape(heading), styles["Heading2"]))
        for item in items:
            text = escape(item).replace("\n", "<br/>")
            story.append(Paragraph(text, styles["BodyText"]))
            story.append(Spacer(1, 0.08 * inch))
    SimpleDocTemplate(
        output, pagesize=letter, rightMargin=0.7 * inch, leftMargin=0.7 * inch,
        topMargin=0.65 * inch, bottomMargin=0.65 * inch, title=title,
        author="EDIS",
    ).build(story, onFirstPage=_draw_page_number, onLaterPages=_draw_page_number)
    return output.getvalue()


def _draw_page_number(canvas, document) -> None:
    """Draws the current page number in the PDF footer."""
    from reportlab.lib import colors
    from reportlab.lib.units import inch

    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#d7deea"))
    canvas.line(0.7 * inch, 0.5 * inch, 7.8 * inch, 0.5 * inch)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#526078"))
    canvas.drawRightString(7.8 * inch, 0.32 * inch, f"Page {document.page}")
    canvas.restoreState()
