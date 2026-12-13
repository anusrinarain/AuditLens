"""
ingestion/framework_loader.py
------------------------------
Loads the ISO/IEC 27001:2022 structured JSON into PageRecord dicts —
the same format parser.py outputs, so chunker and store are unchanged.

STATUS (post-OKF migration):
  load_framework_json() / _entry_to_records() are now LEGACY / UNUSED by
  the main pipeline. ISO retrieval goes through okf/ontology.py +
  okf/retriever.py instead, which reads the same JSON directly into an
  ontology graph rather than PageRecord -> Chunk -> vector-store records.
  These functions are kept only in case anyone still wants to rebuild the
  old ISO vector store (USE_OKF_FOR_ISO = False path).

  get_all_clause_ids() and framework_json_exists() ARE still actively used
  — by llm/query_interpreter.py (full-audit clause expansion) and by
  okf/ontology.py's underlying JSON (same file, read independently).

FRAMEWORK_DIR and DEFAULT_JSON use FRAMEWORKS_DIR from settings —
single source of truth for the path, no hardcoding.
"""

from __future__ import annotations

import json
from pathlib import Path

from config.settings import FRAMEWORKS_DIR
from utils.helpers import get_logger, clean_text

logger = get_logger("auditlens.framework")

FRAMEWORK_DIR = FRAMEWORKS_DIR                          # from settings — data/framework/
DEFAULT_JSON  = FRAMEWORK_DIR / "iso27001_2022.json"   # the clean verified JSON


def _entry_to_records(entry: dict, doc_name: str) -> list[dict]:
    """
    Convert one clause/control entry into PageRecord dicts.

    Produces up to 2 records:
      1. Requirement text   — the normative "shall" statements
      2. Audit questions    — improves retrieval for question-style queries

    Both records share the same rich metadata so the chunker
    correctly tags every chunk with clause ID, parent, etc.
    """
    clause_id     = entry.get("id", "").strip()
    title         = entry.get("title", "").strip()
    parent_id     = entry.get("parent_id", "").strip()
    parent_title  = entry.get("parent_title", "").strip()
    sub_parent_id = entry.get("sub_parent_id", "").strip()
    keywords      = entry.get("keywords", [])
    entry_type    = entry.get("type", "clause")

    section_title  = f"{clause_id} — {title}" if title else clause_id
    parent_section = sub_parent_id or parent_id

    base = {
        "document_type":  "iso",
        "document_name":  doc_name,
        "page_number":    1,
        "clause":         clause_id,
        "section_title":  section_title,
        "parent_section": parent_section,
        "parent_id":      parent_id,
        "parent_title":   parent_title,
        "sub_parent_id":  sub_parent_id,
        "entry_type":     entry_type,
        "keywords":       ", ".join(keywords),
    }

    records: list[dict] = []

    # Record 1: requirement text
    requirements = entry.get("requirements", [])
    if requirements:
        req_text = clean_text(" ".join(requirements))
        if req_text:
            records.append({**base, "content": req_text, "element_type": "NarrativeText"})

    # Record 2: audit questions (separate embedding for question-style retrieval)
    audit_qs = entry.get("audit_questions", [])
    if audit_qs:
        qs_text = clean_text("Audit questions: " + " | ".join(audit_qs))
        if qs_text:
            records.append({**base, "content": qs_text, "element_type": "NarrativeText"})

    # Fallback: title only (short entries like 4.4)
    if not records and title:
        records.append({**base, "content": title, "element_type": "Title"})

    return records


def load_framework_json(json_path: str | Path = DEFAULT_JSON) -> list[dict]:
    """
    Load iso27001_2022.json and return PageRecord dicts.
    Same format as parser.py — splitter and store see no difference.
    """
    json_path = Path(json_path)
    if not json_path.exists():
        raise FileNotFoundError(
            f"Framework JSON not found: {json_path}\n"
            f"Expected location: {DEFAULT_JSON}"
        )

    logger.info(f"Loading framework JSON: {json_path.name}")

    with open(json_path, encoding="utf-8-sig") as f:   # utf-8-sig strips BOM if present
        data = json.load(f)

    doc_name = data.get("standard", json_path.stem) + ".json"
    records: list[dict] = []

    clauses = data.get("clauses", [])
    for entry in clauses:
        records.extend(_entry_to_records(entry, doc_name))
    logger.info(f"Loaded {len(clauses)} clauses → {len(records)} records so far")

    annex_start = len(records)
    annex = data.get("annex_a", [])
    for entry in annex:
        records.extend(_entry_to_records(entry, doc_name))
    logger.info(
        f"Loaded {len(annex)} Annex A controls → "
        f"{len(records) - annex_start} records. "
        f"Total: {len(records)} ISO records"
    )

    return records


def framework_json_exists(json_path: str | Path = DEFAULT_JSON) -> bool:
    """True if the framework JSON file exists on disk."""
    return Path(json_path).exists()


def get_all_clause_ids(json_path: str | Path = DEFAULT_JSON) -> list[str]:
    """
    Return all clause and control IDs from the JSON.
    Used by query_interpreter.py for full-audit mode.
    Returns [] if file doesn't exist.
    """
    json_path = Path(json_path)
    if not json_path.exists():
        return []
    with open(json_path, encoding="utf-8-sig") as f:
        data = json.load(f)
    ids  = [e["id"] for e in data.get("clauses", [])  if e.get("id")]
    ids += [e["id"] for e in data.get("annex_a", []) if e.get("id")]
    return ids