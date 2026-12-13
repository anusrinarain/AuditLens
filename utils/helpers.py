"""

utils/helpers.py

----------------

Shared utility functions used across all AuditLens modules.

Includes JSON repair, text cleaning, logging setup, and timing helpers.

"""
 
import re

import json

import time

import logging

import hashlib

import unicodedata

from typing import Any

from functools import wraps
 
# ── Logging ───────────────────────────────────────────────────────────────────
 
def get_logger(name: str) -> logging.Logger:

    """Return a consistently formatted logger for any module."""

    logger = logging.getLogger(name)

    if not logger.handlers:

        handler = logging.StreamHandler()

        handler.setFormatter(logging.Formatter(

            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",

            datefmt="%H:%M:%S"

        ))

        logger.addHandler(handler)

        logger.setLevel(logging.INFO)

    return logger
 
 
# ── JSON repair ───────────────────────────────────────────────────────────────
 
def repair_and_parse_json(raw: str) -> dict | list | None:

    if not raw or not raw.strip():

        return None

    # Strategy 1: direct parse

    try:

        return json.loads(raw.strip())

    except json.JSONDecodeError:

        pass

    # Strategy 2: strip markdown fences

    cleaned = re.sub(r"```(?:json)?", "", raw).replace("```", "").strip()

    try:

        return json.loads(cleaned)

    except json.JSONDecodeError:

        pass

    # Strategy 3: extract first [...] array  ← fixes llama3.1

    match = re.search(r"\[.*\]", cleaned, re.DOTALL)

    if match:

        try:

            return json.loads(match.group())

        except json.JSONDecodeError:

            pass

    # Strategy 4: extract first {...} object

    match = re.search(r"\{.*\}", cleaned, re.DOTALL)

    if match:

        try:

            return json.loads(match.group())

        except json.JSONDecodeError:

            pass

    # Strategy 5: last fenced code block

    blocks = re.findall(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)

    for block in reversed(blocks):

        try:

            return json.loads(block.strip())

        except json.JSONDecodeError:

            pass

    # Strategy 6: truncation recovery

    for text in [cleaned, raw.strip()]:

        for closing in ["}", "]", "}]", "]}"]:

            try:

                return json.loads(text + closing)

            except json.JSONDecodeError:

                pass
 
    # Strategy 7: find LAST [...] array — Llama often puts reasoning before JSON

    all_arrays = list(re.finditer(r'\[.*?\]', cleaned, re.DOTALL))

    for match in reversed(all_arrays):

        try:

            return json.loads(match.group())

        except json.JSONDecodeError:

            pass
 
    # Strategy 8: find all {...} objects and wrap as array

    objects = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)?\}', cleaned, re.DOTALL)

    if objects:

        try:

            return json.loads("[" + ",".join(objects) + "]")

        except json.JSONDecodeError:

            pass
 
    return None
 
 
# ── Truncation detection ───────────────────────────────────────────────────────
# repair_and_parse_json's Strategy 6 ("truncation recovery") can successfully
# parse JSON that was cut off mid-string if the truncation happened to land
# somewhere that still closes validly once a bracket is appended. That means
# a client_evidence/iso_evidence value can be silently shipped as "complete"
# when it was actually cut off by LLM_NUM_PREDICT running out mid-sentence.
# These helpers flag that after the fact so it surfaces for review instead of
# reaching the dashboard/report looking like a normal (if short) quote.

def _looks_truncated(value: str) -> bool:
    """
    Heuristic: a genuine sentence/paragraph/clause quote from either ISO or
    client text ends in terminal punctuation, a closing quote/bracket, or a
    colon (list lead-in). A string of meaningful length that ends mid-word
    or on a dangling article/preposition is a strong signal the model's
    output was cut off by the token budget, not that it finished naturally.
    """
    if not value:
        return False
    stripped = value.strip()
    if len(stripped) <= 20:
        return False  # too short for this heuristic to be reliable either way
    return stripped[-1] not in ".!?\"'’”)]}:;"


def flag_truncated_findings(findings: list[dict]) -> list[dict]:
    """
    Mark findings whose text fields look cut off mid-string so they surface
    for review (e.g. in the hallucination guard or dashboard) instead of
    silently shipping partial evidence/gap/recommendation text.

    Adds "_possibly_truncated": [field_names] to any affected finding.
    Does not modify the field values themselves — detection only.
    """
    flagged_count = 0
    for f in findings:
        truncated_fields = [
            field_name for field_name in
            ("iso_evidence", "client_evidence", "gap", "recommendation")
            if _looks_truncated(f.get(field_name, ""))
        ]
        if truncated_fields:
            f["_possibly_truncated"] = truncated_fields
            flagged_count += 1

    if flagged_count:
        logger = get_logger("auditlens.helpers")
        logger.warning(
            f"{flagged_count} finding(s) have text fields that look "
            f"truncated mid-string — consider lowering AUDIT_BATCH_SIZE "
            f"further if this recurs"
        )

    return findings


# ── Text utilities ─────────────────────────────────────────────────────────────
 
def clean_text(text: str) -> str:

    """

    Normalise whitespace and remove non-printable characters.

    Safe to call on any extracted PDF text.

    """

    if not text:

        return ""

    # normalise unicode

    text = unicodedata.normalize("NFKC", text)

    # collapse whitespace runs

    text = re.sub(r"\s+", " ", text)

    # strip leading/trailing

    return text.strip()
 
 
# ── PDF boilerplate / footer stripping ─────────────────────────────────────────

# These patterns target the junk that sits in the raw extracted text of

# standards PDFs (page footers, copyright lines, licensing stamps, bare page

# numbers) — the kind of stray content that can confuse an LLM into treating

# a footer digit as a clause number. Run this BEFORE clean_text, on each

# extracted block/element, so the junk never reaches the chunk content.
 
_BOILERPLATE_LINE_PATTERNS = [

    re.compile(r"^\s*©\s*ISO/IEC\s*\d{4}.*$", re.IGNORECASE),

    re.compile(r"^\s*ISO/IEC\s*\d{4,5}[:\-]\d{4}\(E\)\s*$", re.IGNORECASE),

    re.compile(r"^\s*SNV\s*/\s*licensed to.*$", re.IGNORECASE),

    re.compile(r"^\s*Published in \w+\s*$", re.IGNORECASE),

    re.compile(r"^\s*ICS\s+[\d.;\s]+$", re.IGNORECASE),

    re.compile(r"^\s*Price based on \d+ pages\s*$", re.IGNORECASE),

    re.compile(r"^\s*Table\s+[A-Z]?\.?\d*\s*\(continued\)\s*$", re.IGNORECASE),

    re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*$", re.IGNORECASE),

    re.compile(r"^\s*[ivxlcdm]{1,6}\s*$", re.IGNORECASE),

]
 
 
def strip_pdf_boilerplate(text: str) -> str:

    """

    Remove page-footer/header boilerplate lines from raw PDF-extracted text

    before it is chunked and fed to the LLM.
 
    Targets exactly the kind of artifacts seen in standards PDFs: copyright

    notices, licensing stamps, bare page numbers, and repeated document

    headers — content with no semantic meaning that can be mistaken by an

    LLM for a clause/section number if left adjacent to real clause text.
 
    Only removes whole lines that match a boilerplate pattern; never

    touches the substance of a line.

    """

    if not text:

        return ""
 
    lines = text.splitlines()

    kept = []

    for line in lines:

        stripped = line.strip()

        if not stripped:

            continue

        if any(pattern.match(stripped) for pattern in _BOILERPLATE_LINE_PATTERNS):

            continue

        kept.append(line)
 
    return "\n".join(kept).strip()
 
 
def chunk_id(text: str, metadata: dict) -> str:

    """

    Generate a stable, deterministic ID for a chunk based on content + metadata.

    Used as ChromaDB document ID — same content always produces same ID.

    """

    key = json.dumps(metadata, sort_keys=True) + text[:200]

    return hashlib.sha256(key.encode()).hexdigest()[:32]
 
 
def ngram_overlap(text_a: str, text_b: str, n: int = 4) -> float:

    """

    Compute the fraction of n-grams from text_a that appear in text_b.

    Used by the hallucination guard for citation verification.
 
    Returns a float in [0, 1].

    """

    if not text_a or not text_b:

        return 0.0
 
    def get_ngrams(text: str, size: int) -> set:

        words = text.lower().split()

        return {" ".join(words[i:i+size]) for i in range(len(words) - size + 1)}
 
    a_grams = get_ngrams(text_a, n)

    b_grams = get_ngrams(text_b, n)
 
    if not a_grams:

        return 0.0
 
    return len(a_grams & b_grams) / len(a_grams)
 
 
def deduplicate_texts(texts: list[str], overlap_threshold: float = 0.75) -> list[str]:

    """

    Remove near-duplicate strings from a list.

    Used when merging evidence text from multiple LLMs.

    """

    seen: list[str] = []

    unique: list[str] = []
 
    for text in texts:

        if not text or not text.strip():

            continue

        t_norm = text.lower().strip()

        words_t = set(t_norm.split())
 
        too_similar = any(

            len(words_t & set(s.split())) / max(len(words_t), 1) > overlap_threshold

            for s in seen

        )

        if not too_similar:

            unique.append(text.strip())

            seen.append(t_norm)
 
    return unique
 
 
# ── Timing decorator ──────────────────────────────────────────────────────────
 
def timed(logger_name: str = "auditlens.timing"):

    """Decorator that logs how long a function takes to run."""

    _logger = get_logger(logger_name)
 
    def decorator(fn):

        @wraps(fn)

        def wrapper(*args, **kwargs):

            start = time.perf_counter()

            result = fn(*args, **kwargs)

            elapsed = time.perf_counter() - start

            _logger.info(f"{fn.__name__} completed in {elapsed:.2f}s")

            return result

        return wrapper

    return decorator