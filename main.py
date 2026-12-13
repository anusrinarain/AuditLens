"""
main.py
--------
AuditLens entry point.

Usage:
    # Launch the Gradio UI (default)
    python main.py

    # Run a headless audit from CLI
    python main.py --query "Access Control" --clause "A.8.1"

    # Validate the ISO 27001:2022 OKF ontology (data/framework/iso27001_2022.json)
    python main.py --ingest-iso

    # Ingest client documents
    python main.py --ingest-client path/to/policy.pdf path/to/policy2.pdf
"""

import argparse
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="AuditLens — ISO Compliance Audit Platform"
    )
    parser.add_argument(
        "--ui", action="store_true", default=True,
        help="Launch the Gradio UI (default behaviour)",
    )
    parser.add_argument(
        "--query", type=str, default="",
        help="Run a headless audit for this query",
    )
    parser.add_argument(
        "--clause", type=str, default="",
        help="Focus audit on a specific clause (e.g. A.8.1)",
    )
    parser.add_argument(
        "--ingest-iso", action="store_true",
        help="Validate the ISO 27001:2022 OKF ontology graph and exit "
             "(reads data/framework/iso27001_2022.json — no PDFs needed)",
    )
    parser.add_argument(
        "--ingest-iso-pdf", nargs="+", metavar="PDF",
        help="Ingest an ADDITIONAL ISO/framework document as plain PDF(s) — "
             "e.g. ISO 27002, ISO 27017, an internal framework. Entirely "
             "separate from OKF (which stays the primary ISO 27001:2022 "
             "source); this evidence is layered alongside it at audit time. "
             "Calling this again replaces the previously ingested secondary "
             "PDF(s) — pass all files together in one call if you need more "
             "than one.",
    )
    parser.add_argument(
        "--ingest-client", nargs="+", metavar="PDF",
        help="Ingest specified client PDF files and exit",
    )
    parser.add_argument(
        "--no-export", action="store_true",
        help="Skip Excel/Word/JSON report generation",
    )
    parser.add_argument(
        "--iso-source", choices=["okf", "secondary", "both"], default="okf",
        help="Which ISO evidence source(s) to use for a headless audit: "
             "'okf' (ISO 27001:2022 ontology, default), 'secondary' "
             "(the additional framework PDF ingested via --ingest-iso-pdf, "
             "OKF excluded entirely), or 'both'.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ── Validate ISO OKF ontology ─────────────────────────────────────────────
    # ISO no longer runs on PDFs/embeddings — it's OKF (ontology graph) now,
    # loaded straight from data/framework/iso27001_2022.json. --ingest-iso is
    # kept as the CLI flag name for backward compatibility, but it now just
    # validates that ontology JSON loads correctly.
    if args.ingest_iso:
        from api.pipeline import ingest_iso_documents
        result = ingest_iso_documents()
        if result["status"] == "failed":
            print(f"OKF ontology validation FAILED: {result}")
            sys.exit(1)
        print(f"OKF ontology validated: {result}")
        sys.exit(0)

    # ── Ingest secondary ISO/framework PDF (optional, additive to OKF) ────────
    if args.ingest_iso_pdf:
        from api.pipeline import ingest_iso_pdf_documents
        result = ingest_iso_pdf_documents(args.ingest_iso_pdf)
        if result["status"] == "failed":
            print(f"Secondary ISO PDF ingestion FAILED: {result}")
            sys.exit(1)
        print(f"Secondary ISO PDF ingested: {result}")
        sys.exit(0)

    # ── Ingest client only ─────────────────────────────────────────────────────
    if args.ingest_client:
        from api.pipeline import ingest_client_documents
        result = ingest_client_documents(args.ingest_client)
        print(f"Client ingestion: {result}")
        sys.exit(0)

    # ── Headless audit ─────────────────────────────────────────────────────────
    if args.query:
        import json
        from api.pipeline import run_audit
        print(f"\nRunning audit: '{args.query}'" + (f" (clause: {args.clause})" if args.clause else ""))
        result = run_audit(
            query=args.query,
            clause_filter=args.clause,
            export=not args.no_export,
            iso_source=args.iso_source,
        )
        summary = result["summary"]
        print(f"\n{'='*60}")
        print(f"AUDIT COMPLETE")
        print(f"{'='*60}")
        print(f"Overall Score   : {summary['overall_score']:.1f} / 100")
        print(f"Total Findings  : {summary['total_findings']}")
        print(f"Compliant       : {summary['compliant_count']}")
        print(f"Partial         : {summary['partial_count']}")
        print(f"Non-Compliant   : {summary['noncompliant_count']}")
        print(f"{'='*60}")
        for i, f in enumerate(result["findings"], 1):
            conf = f.get("_confidence", {})
            print(f"\n[{i}] Clause {f.get('clause_id')} — {f.get('status','').upper()} "
                  f"| {f.get('priority','').upper()} | Confidence: {conf.get('label','?')} ({conf.get('score',0):.2f})")
            if f.get("_correction_note"):
                # Terminal/log-only — never written to gap/recommendation, so
                # the dashboard and exported reports stay clean while this
                # stays visible to you for verification.
                print(f"    ⚠ {f['_correction_note']}")
            print(f"    Gap: {f.get('gap','')[:100]}")
        if result.get("report_paths"):
            print(f"\nReports:")
            for k, v in result["report_paths"].items():
                print(f"  {k}: {v}")
        sys.exit(0)

    # ── Default: launch UI ─────────────────────────────────────────────────────
    print(f"""
    ╔══════════════════════════════════════════════════╗
    ║           AuditLens — Compliance Audit             ║
    ║         ISO/IEC 27001:2022 Gap Analysis          ║
    ╠══════════════════════════════════════════════════╣
    ║  UI:     http://localhost:7864                   ║
    ║  Mode:   Fully local — no data leaves machine    ║
    ╚══════════════════════════════════════════════════╝
    """)

    from ui.app import launch
    launch()


if __name__ == "__main__":
    main()