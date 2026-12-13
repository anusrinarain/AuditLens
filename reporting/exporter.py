"""
reporting/exporter.py
----------------------
Audit report generation for AuditLens.

Produces two output formats:
    1. Excel (.xlsx) — colour-coded findings table with summary sheet
    2. Word  (.docx) — formatted audit report for sharing with clients

Both outputs are written to the configured REPORTS_DIR.

Excel structure:
    Sheet 1 — Executive Summary (score, counts by status/priority)
    Sheet 2 — Findings (one row per finding, colour-coded by status)

Word structure:
    Cover page → Executive Summary → Findings table → Appendix

Dependencies: openpyxl, python-docx
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from config.settings import REPORTS_DIR, HISTORY_DIR
from utils.helpers import get_logger

logger = get_logger("auditlens.reporting")

# Colour map for Excel cells
STATUS_COLOURS = {
    "compliant":     "C6EFCE",   # green
    "partial":       "FFEB9C",   # amber
    "non-compliant": "FFC7CE",   # red
}
PRIORITY_COLOURS = {
    "critical": "FF0000",
    "high":     "FF6600",
    "medium":   "FFCC00",
    "low":      "99CC00",
}
CONFIDENCE_COLOURS = {
    "High":   "C6EFCE",
    "Medium": "FFEB9C",
    "Low":    "FFC7CE",
}


# ── Excel export ───────────────────────────────────────────────────────────────

def export_excel(
    findings: list[dict],
    audit_summary: dict,
    query: str,
    output_path: Path | None = None,
) -> Path:
    """
    Export audit findings to a colour-coded Excel workbook.

    Args:
        findings      : scored + validated findings list
        audit_summary : output of compute_audit_score()
        query         : the audit query / clause topic
        output_path   : optional custom path; defaults to REPORTS_DIR

    Returns:
        Path to the generated .xlsx file
    """
    try:
        from openpyxl import Workbook
        from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
        from openpyxl.utils import get_column_letter
    except ImportError:
        logger.error("openpyxl not installed — run: pip install openpyxl")
        raise

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        output_path = REPORTS_DIR / f"auditlens_report_{timestamp}.xlsx"

    wb = Workbook()

    # ── Sheet 1: Executive Summary ────────────────────────────────────────────
    ws_summary = wb.active
    ws_summary.title = "Executive Summary"

    title_font = Font(bold=True, size=14)
    header_font = Font(bold=True, size=11)

    ws_summary["A1"] = "AuditLens — Compliance Audit Report"
    ws_summary["A1"].font = Font(bold=True, size=16)
    ws_summary["A2"] = f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    ws_summary["A3"] = f"Query: {query}"

    ws_summary["A5"] = "Overall Compliance Score"
    ws_summary["A5"].font = title_font
    ws_summary["B5"] = f"{audit_summary.get('overall_score', 0):.1f} / 100"
    ws_summary["B5"].font = Font(bold=True, size=14)

    summary_rows = [
        ("Total Findings",        audit_summary.get("total_findings", 0)),
        ("Compliant",             audit_summary.get("compliant_count", 0)),
        ("Partial",               audit_summary.get("partial_count", 0)),
        ("Non-Compliant",         audit_summary.get("noncompliant_count", 0)),
        ("",                      ""),
        ("High Confidence",       audit_summary.get("high_confidence", 0)),
        ("Medium Confidence",     audit_summary.get("medium_confidence", 0)),
        ("Low Confidence",        audit_summary.get("low_confidence", 0)),
    ]

    for row_idx, (label, value) in enumerate(summary_rows, start=7):
        ws_summary[f"A{row_idx}"] = label
        ws_summary[f"B{row_idx}"] = value
        if label:
            ws_summary[f"A{row_idx}"].font = header_font

    ws_summary.column_dimensions["A"].width = 30
    ws_summary.column_dimensions["B"].width = 20

    # ── Sheet 2: Findings ──────────────────────────────────────────────────────
    ws_findings = wb.create_sheet("Findings")

    # FIX (Issue #7): previously only "Clause" (the single primary ISO
    # clause_id) was exported — client_section (which client-document
    # section this finding is about) and iso_clauses (the FULL list of ISO
    # clauses that section maps to, populated by
    # consensus/engine.py:combine_model_results) were silently dropped even
    # though they're already present on every finding dict.
    headers = [
        "ISO Clause", "All ISO Clauses", "Client Section",
        "Status", "Priority", "Confidence",
        "Gap", "ISO Evidence", "Client Evidence",
        "Recommendation", "Timeline (days)", "Score",
    ]

    for col_idx, header in enumerate(headers, start=1):
        cell = ws_findings.cell(row=1, column=col_idx, value=header)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="2F5496")
        cell.alignment = Alignment(horizontal="center", wrap_text=True)

    for row_idx, finding in enumerate(findings, start=2):
        status   = finding.get("status", "").lower()
        priority = finding.get("priority", "").lower()
        conf     = finding.get("_confidence", {})
        conf_label = conf.get("label", "Low")
        conf_score = conf.get("score", 0.0)

        iso_clauses_val = finding.get("iso_clauses") or []
        iso_clauses_str = (
            ", ".join(iso_clauses_val)
            if isinstance(iso_clauses_val, list)
            else str(iso_clauses_val)
        )

        row_values = [
            finding.get("clause_id", ""),
            iso_clauses_str,
            finding.get("client_section", "—"),
            finding.get("status", ""),
            finding.get("priority", ""),
            conf_label,
            finding.get("gap", ""),
            finding.get("iso_evidence", ""),
            finding.get("client_evidence", ""),
            finding.get("recommendation", ""),
            finding.get("timeline", ""),
            f"{conf_score:.2f}",
        ]

        for col_idx, value in enumerate(row_values, start=1):
            cell = ws_findings.cell(row=row_idx, column=col_idx, value=str(value))
            cell.alignment = Alignment(wrap_text=True, vertical="top")

            # Colour-code status column
            if col_idx == 4 and status in STATUS_COLOURS:
                cell.fill = PatternFill("solid", fgColor=STATUS_COLOURS[status])

            # Colour-code priority column
            if col_idx == 5 and priority in PRIORITY_COLOURS:
                cell.fill = PatternFill("solid", fgColor=PRIORITY_COLOURS[priority])

            # Colour-code confidence column
            if col_idx == 6 and conf_label in CONFIDENCE_COLOURS:
                cell.fill = PatternFill("solid", fgColor=CONFIDENCE_COLOURS[conf_label])

    # Auto-size columns
    col_widths = [12, 28, 22, 14, 12, 12, 40, 40, 40, 40, 14, 10]
    for i, width in enumerate(col_widths, start=1):
        ws_findings.column_dimensions[get_column_letter(i)].width = width

    ws_findings.freeze_panes = "A2"

    wb.save(output_path)
    logger.info(f"Excel report saved: {output_path}")
    return output_path


# ── Word export ────────────────────────────────────────────────────────────────

def export_word(
    findings: list[dict],
    audit_summary: dict,
    query: str,
    output_path: Path | None = None,
) -> Path:
    """
    Export audit findings to a formatted Word document.

    Args:
        findings      : scored + validated findings list
        audit_summary : output of compute_audit_score()
        query         : the audit query / clause topic
        output_path   : optional custom path; defaults to REPORTS_DIR

    Returns:
        Path to the generated .docx file
    """
    try:
        from docx import Document as DocxDocument
        from docx.shared import Pt, RGBColor, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.enum.table import WD_TABLE_ALIGNMENT
    except ImportError:
        logger.error("python-docx not installed — run: pip install python-docx")
        raise

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        output_path = REPORTS_DIR / f"auditlens_report_{timestamp}.docx"

    doc = DocxDocument()

    # ── Title ─────────────────────────────────────────────────────────────────
    title = doc.add_heading("AuditLens — ISO Compliance Audit Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  "
        f"Query: {query}"
    )
    doc.add_paragraph("")

    # ── Executive Summary ──────────────────────────────────────────────────────
    doc.add_heading("Executive Summary", level=1)

    summary_table = doc.add_table(rows=1, cols=2)
    summary_table.style = "Table Grid"
    hdr = summary_table.rows[0].cells
    hdr[0].text = "Metric"
    hdr[1].text = "Value"

    summary_data = [
        ("Overall Compliance Score", f"{audit_summary.get('overall_score', 0):.1f} / 100"),
        ("Total Findings",           str(audit_summary.get("total_findings", 0))),
        ("Compliant",                str(audit_summary.get("compliant_count", 0))),
        ("Partial",                  str(audit_summary.get("partial_count", 0))),
        ("Non-Compliant",            str(audit_summary.get("noncompliant_count", 0))),
        ("High Confidence",          str(audit_summary.get("high_confidence", 0))),
        ("Medium Confidence",        str(audit_summary.get("medium_confidence", 0))),
        ("Low Confidence",           str(audit_summary.get("low_confidence", 0))),
    ]
    for label, value in summary_data:
        row = summary_table.add_row().cells
        row[0].text = label
        row[1].text = value

    doc.add_paragraph("")

    # ── Findings ───────────────────────────────────────────────────────────────
    doc.add_heading("Detailed Findings", level=1)

    for finding in findings:
        conf       = finding.get("_confidence", {})
        conf_label = conf.get("label", "Low")
        conf_score = conf.get("score", 0.0)

        # FIX (Issue #7): heading now leads with the client section (which
        # part of the CLIENT document this finding is about) so a reader
        # doesn't have to open the table below just to know what's being
        # discussed — previously only the ISO clause_id was shown.
        client_sec = finding.get("client_section", "")
        heading_text = (
            f"[{client_sec}] → Clause {finding.get('clause_id', 'N/A')} — "
            f"{finding.get('status', '').upper()}"
            if client_sec and client_sec not in ("—", "General", "")
            else f"Clause {finding.get('clause_id', 'N/A')} — "
                 f"{finding.get('status', '').upper()}"
        )
        heading = doc.add_heading(heading_text, level=2)

        finding_table = doc.add_table(rows=0, cols=2)
        finding_table.style = "Table Grid"

        iso_clauses_val = finding.get("iso_clauses") or []
        iso_clauses_str = (
            ", ".join(iso_clauses_val)
            if isinstance(iso_clauses_val, list)
            else str(iso_clauses_val)
        )

        fields = [
            ("Client Section",       finding.get("client_section", "—")),
            ("ISO Clause (Primary)", finding.get("clause_id", "")),
            ("All ISO Clauses",      iso_clauses_str),
            ("Status",               finding.get("status", "")),
            ("Priority",             finding.get("priority", "")),
            ("Confidence",           f"{conf_label} ({conf_score:.2f})"),
            ("Timeline",             f"{finding.get('timeline', '')} days"),
            ("Gap",                  finding.get("gap", "")),
            ("ISO Evidence",         finding.get("iso_evidence", "")),
            ("Client Evidence",      finding.get("client_evidence", "")),
            ("Recommendation",       finding.get("recommendation", "")),
        ]

        for field_name, field_value in fields:
            row = finding_table.add_row().cells
            row[0].text = field_name
            row[1].text = str(field_value) if field_value else "—"
            row[0].paragraphs[0].runs[0].bold = True

        doc.add_paragraph("")

    doc.save(output_path)
    logger.info(f"Word report saved: {output_path}")
    return output_path


# ── JSON history export ────────────────────────────────────────────────────────

def export_json(
    findings: list[dict],
    audit_summary: dict,
    query: str,
    model_results: list[dict],
    output_path: Path | None = None,
) -> Path:
    """
    Save the full audit run as JSON — used for history and reloading.

    Strips internal keys (_validation, _confidence) for clean storage
    but keeps the scores as top-level fields.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_path is None:
        output_path = HISTORY_DIR / f"audit_{timestamp}.json"

    clean_findings = []
    for f in findings:
        cf = {k: v for k, v in f.items() if not k.startswith("_")}
        cf["confidence_score"] = f.get("_confidence", {}).get("score", 0.0)
        cf["confidence_label"] = f.get("_confidence", {}).get("label", "Low")
        cf["citation_passed"]  = f.get("_validation", {}).get("citation_passed", False)
        cf["semantic_passed"]  = f.get("_validation", {}).get("semantic_passed", False)
        clean_findings.append(cf)

    payload = {
        "timestamp":     datetime.now().isoformat(),
        "query":         query,
        "summary":       audit_summary,
        "findings":      clean_findings,
        "models_used":   [r["model"] for r in model_results if not r.get("error")],
        "model_latencies": {r["model"]: r["latency"] for r in model_results},
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    logger.info(f"JSON history saved: {output_path}")
    return output_path
