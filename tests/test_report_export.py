from io import BytesIO
from zipfile import ZipFile

import pytest

from app.ai_module.schemas import (
    ChangeItem, CompareResponse, ComparisonOverview, DocumentAnalysis, SavedReport,
)
from app.services.report_export import export_report


def analysis_report() -> SavedReport:
    return SavedReport(
        review_id="a" * 32,
        workflow="analysis",
        status="approved",
        note="Keep the key dates.",
        created_at="2026-11-29T10:00:00+00:00",
        reviewed_at="2026-11-29T11:00:00+00:00",
        revises_review_id=None,
        filenames=["policy.txt"],
        result=DocumentAnalysis(
            title="Policy summary", summary="Important policy details.", keywords=["renewal"],
            language="en", page_count=1, mode="groq",
        ),
    )


@pytest.mark.parametrize("file_format", ["pdf", "docx"])
def test_analysis_report_exports(file_format):
    content = export_report(analysis_report(), file_format)
    if file_format == "pdf":
        assert content.startswith(b"%PDF-")
        assert content.rstrip().endswith(b"%%EOF")
    else:
        with ZipFile(BytesIO(content)) as archive:
            xml = archive.read("word/document.xml")
        assert b"Policy summary" in xml
        assert b"Important policy details." in xml
        assert b"Keep the key dates." in xml


def test_comparison_docx_includes_overview_and_page_results():
    report = analysis_report().model_copy(update={
        "workflow": "compare",
        "filenames": ["reference.pdf", "updated.pdf"],
        "result": CompareResponse(
            changes=[ChangeItem(page=2, changed=True, summary="A date changed.", reference_page=2, actual_page=3)],
            reference_pages=2,
            actual_pages=3,
            mode="groq",
            overview=ComparisonOverview(
                overview="The second document updates the policy.",
                differences=["A date changed."],
                similarities=["The renewal clause remains."],
            ),
        ),
    })
    with ZipFile(BytesIO(export_report(report, "docx"))) as archive:
        xml = archive.read("word/document.xml")
    assert b"The second document updates the policy." in xml
    assert b"Reference page 2 / second document page 3" in xml
