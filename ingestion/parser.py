"""

ingestion/parser.py

--------------------

PDF parsing layer for AuditLens.
 
Primary parser:  Unstructured  — extracts structured elements (titles, text, tables)

Fallback parser: PyMuPDF (fitz) — raw page-by-page text extraction
 
Each parsed document returns a list of PageRecord dicts containing:

  - content       : extracted text for that element / page

  - document_type : "iso" or "client"

  - document_name : original filename

  - page_number   : 1-indexed page

  - element_type  : "Title", "NarrativeText", "Table", "raw" etc.

  - clause        : detected ISO clause number (if any)

  - section_title : detected section heading (if any)
 
Downstream: chunking/splitter.py consumes these PageRecords.

"""
 
import re

from pathlib import Path

from typing import Literal
 
from utils.helpers import get_logger, clean_text, strip_pdf_boilerplate
 
# Suppress MuPDF's own C-level stderr warnings (e.g. "Cannot set non-stroke

# color because expected 4 components but got [...]"). These come from

# malformed color operators in the SOURCE PDF's content stream (usually a

# quirk of whatever tool generated the PDF, e.g. an RGB value written where

# the declared color space expects CMYK) — MuPDF recovers gracefully and

# text extraction is unaffected either way. This call bypasses Python's

# logging entirely (it prints straight to process stderr from the C

# library), so no logger level or handler config can filter it — the only

# way to silence it is this MuPDF-specific switch. Safe to call once at

# import time; it's a global setting for the process, not per-document, so

# every fitz.open() call below (both the pre-check and the fallback

# parser) is covered without repeating this at each call site.

try:

    import fitz

    fitz.TOOLS.mupdf_display_errors(False)

except ImportError:

    pass  # fitz not installed yet — parse_with_unstructured's own import will surface that clearly

# pdfminer.six (the library underneath BOTH pdfplumber's table extraction
# and Unstructured's "fast" strategy) logs its own warnings via Python's
# standard `logging` module under the "pdfminer" logger name — a
# COMPLETELY different code path from the MuPDF suppression above, and one
# the fitz-specific fix has no effect on whatsoever. This is the source of
# "Cannot set non-stroke color because expected 4 components but got
# [...]" messages flooding the terminal: pdfminer.six's own color-space
# handling logging a WARNING every time a PDF's content stream sets a
# color with the "wrong" number of components for its declared color
# space (the same harmless, non-fatal PDF-authoring quirk as the MuPDF
# case, just reported by a different library). Because pdfminer logs
# through the normal logging module (unlike MuPDF's raw stderr writes),
# it CAN be filtered the standard way: raise its logger's level so
# WARNING-and-below messages are dropped, while this app's own loggers
# (all named "auditlens.*") are completely unaffected, since Python's
# logging hierarchy only applies a level to the logger it's set on (and
# that logger's children) — "pdfminer" and "auditlens.ingestion" don't
# share an ancestor below the root logger.
import logging
logging.getLogger("pdfminer").setLevel(logging.ERROR)

logger = get_logger("auditlens.ingestion")
 
# Type alias

DocumentType = Literal["iso", "client"]
 
 
# ── ISO clause detection ──────────────────────────────────────────────────────
 
_CLAUSE_RE = re.compile(

    r"""

    (?:^|\s)                        # start of string or whitespace

    (

        (?:A\.)?\d{1,2}             # e.g. 4, A.8

        (?:\.\d{1,2}){0,3}          # optional sub-clauses: .1.2.3

    )

    (?:\s|$|[:\-–\.\t])           # separator: space, end, colon, dash, tab

                                     # NOTE: no period — avoids "2.9.1something"

    """,

    re.VERBOSE | re.MULTILINE,

)
 
# Broader pattern for client document section headers

# Catches "2.9 Visitor Management", "2.9.Visitor" (no space after number)

_CLIENT_SECTION_RE = re.compile(

    r"^\s*((?:\d{1,2}\.){1,4}\d{0,2})\s*[\-–:\s]",

    re.MULTILINE,

)
 
 
# Language that shows up almost exclusively in a document's front-matter
 
# control table (Version / Date / Author / Reviewed By / Approved By) or a
 
# revision-history block — never in a real numbered policy heading. Used to
 
# stop detect_clause() from tagging a bare table-cell number (a version
 
# number, a day pulled from a date) as if it were a genuine clause/section
 
# reference — the root cause of document-control tables getting fragmented
 
# into fake numbered "sections" downstream in chunking/splitter.py.
 
_DOC_CONTROL_KEYWORDS = (
 
    "approved by", "reviewed by", "prepared by", "issued by", "document owner",
 
    "version history", "revision history", "amendment record", "effective date",
 
    "date of issue", "classification:", "document control", "document number",
 
    "document title", "author:",
 
)


def _looks_like_doc_control_text(text: str) -> bool:
 
    """True if `text` reads like a document-control table fragment rather
 
    than real section content."""
 
    text_lower = text.lower()
 
    return any(keyword in text_lower for keyword in _DOC_CONTROL_KEYWORDS)


def detect_clause(text: str) -> str:

    """

    Extract the first clause/section reference from a text string.

    Works for both ISO standard clauses (4.1, A.8.1) and

    client document sections (2.9, 2.9.1, 3.2.1).

    Returns empty string if none found.

    """

    # Document-control / revision-history table fragments (Version, Date,
 
    # Author, Reviewed By, Approved By) commonly contain short bare numbers
 
    # (a version number, a day pulled from a date) that _CLAUSE_RE would
 
    # otherwise happily match — it has no context awareness, it just looks
 
    # for a short number followed by whitespace/colon/dash. Refusing to
 
    # assign a clause to this kind of text stops these fragments from ever
 
    # being mistaken for real numbered section headings.
 
    if _looks_like_doc_control_text(text):
 
        return ""

    match = _CLAUSE_RE.search(text)

    if match:

        # FIX (chunks cutting off mid-sentence on ORDINARY narrative
        # content, not just tables): _CLAUSE_RE.search() finds a
        # clause-shaped number ANYWHERE in the text — including deep
        # inside a paragraph that merely CROSS-REFERENCES another clause,
        # e.g. "...shall be reported as per Section 4.6.9 to the Head of
        # Department..." That match has nothing to do with this record
        # being a new heading, but chunking/splitter.py's
        # group_into_sections() treats ANY change in the detected clause
        # value as a signal to start a brand-new Section right there —
        # so a single continuous paragraph got sliced in half mid-sentence
        # purely because it happened to mention another clause number
        # partway through. This is exactly the "chunk ends mid-sentence"
        # symptom reported for plain narrative sections with no table
        # involved at all.
        #
        # A genuine clause/section HEADING always has its number at (or
        # essentially at) the very start of the text — "4.6.9. Secure
        # area shall..." or "2.10.1.1 The AAI...". A cross-reference
        # buried mid-paragraph does not. Requiring the match to start
        # within the first few characters keeps real headings working
        # exactly as before while refusing to treat an inline reference
        # as a new section boundary.
        if match.start() <= 5:

            return match.group(1).strip()

        return ""

    # Try client section pattern for cases like "2.9Visitor" (no separator)

    try:

        m2 = _CLIENT_SECTION_RE.search(text)

        if m2 and m2.start() <= 5:

            return m2.group(1).rstrip(".")

    except Exception:

        pass

    return ""
 
 
def detect_section_title(elements: list[dict], current_index: int) -> str:

    """

    Look backwards in the element list to find the nearest Title element.

    Used to associate body text with its section heading.

    """

    for i in range(current_index - 1, max(current_index - 5, -1), -1):

        if elements[i].get("element_type") == "Title":

            return elements[i].get("content", "")

    return ""
 
 
# ── Primary parser: Unstructured ─────────────────────────────────────────────
 
def parse_with_unstructured(pdf_path: Path, doc_type: DocumentType) -> list[dict]:

    """

    Parse a PDF using the Unstructured library.

    Preserves document structure: titles, narrative text, tables.

    Returns a list of PageRecord dicts.

    """

    try:

        from unstructured.partition.pdf import partition_pdf
 
        logger.info(f"Parsing with Unstructured: {pdf_path.name}")
 
        # partition_pdf returns Element objects

        elements = partition_pdf(

            filename=str(pdf_path),

            strategy="fast",            # fast = pdfminer, no OCR

            include_page_breaks=True,

        )
 
        records: list[dict] = []

        element_dicts: list[dict] = []
 
        for el in elements:

            content = clean_text(strip_pdf_boilerplate(str(el)))

            if not content:

                continue

            element_dicts.append({

                "content":      content,

                "element_type": type(el).__name__,

                "page_number":  el.metadata.page_number or 1,

            })
 
        # ── Drop Bibliography / References section entirely ─────────────
        # WHY THIS EXISTS: ISO standards always end with a "Bibliography"
        # or "References" section listing related standards ("ISO/IEC
        # 27000, Information technology — Security techniques —
        # Overview..."). If that text lands in the same chunk/section as
        # real requirement text — or even just gets chunked on its own —
        # a model can quote from it as if it were substantive clause
        # content, since it reads grammatically like normal ISO prose.
        # Bibliography/References is always the FINAL section of a
        # standard, so once its heading is found, every element from that
        # point to the end of the document is dropped before it ever
        # reaches clause detection, chunking, or embedding.
        _biblio_re = re.compile(r"^\s*(bibliography|references)\s*$", re.IGNORECASE)
        for i, ed in enumerate(element_dicts):
            if ed["element_type"] == "Title" and _biblio_re.match(ed["content"]):
                dropped = len(element_dicts) - i
                logger.info(
                    f"{pdf_path.name}: dropped {dropped} element(s) from "
                    f"'{ed['content']}' section onward (bibliography/references "
                    f"content excluded from evidence)"
                )
                element_dicts = element_dicts[:i]
                break

        # Second pass: inject clause + section metadata

        for i, ed in enumerate(element_dicts):

            # Table rows must never set clause boundaries. Their short,
            # numeric-looking content (applicability flags, Yes/No, row
            # numbers, SOA table cells) is misread by detect_clause() as a
            # clause ID, which then causes chunking/splitter.py's
            # group_into_sections() to start a new section per table row —
            # scrambling multi-clause tables (e.g. clause 8 rows bleeding
            # into clause 7's section, or vice versa). Clause boundaries are
            # only ever set by Title/NarrativeText content.
            clause = (

                detect_clause(ed["content"])

                if ed["element_type"] not in ("Table",)

                else ""

            )

            section_title = (

                ed["content"] if ed["element_type"] == "Title"

                else detect_section_title(element_dicts, i)

            )

            records.append({

                "content":       ed["content"],

                "document_type": doc_type,

                "document_name": pdf_path.name,

                "page_number":   ed["page_number"],

                "element_type":  ed["element_type"],

                "clause":        clause,

                "section_title": section_title,

                "parent_section": "",   # populated by chunker

            })
 
        logger.info(f"Unstructured extracted {len(records)} elements from {pdf_path.name}")

        return records
 
    except Exception as e:

        logger.warning(f"Unstructured failed on {pdf_path.name}: {e} — falling back to PyMuPDF", exc_info=True)

        return []
 
 
# ── Fallback parser: PyMuPDF ──────────────────────────────────────────────────
 
def parse_with_pymupdf(pdf_path: Path, doc_type: DocumentType) -> list[dict]:

    """

    Fallback parser using PyMuPDF (fitz).

    Extracts text page by page — less structural awareness than Unstructured

    but robust for any PDF.

    Returns a list of PageRecord dicts.

    """

    try:

        import fitz  # PyMuPDF
 
        logger.info(f"Parsing with PyMuPDF: {pdf_path.name}")

        doc = fitz.open(str(pdf_path))
 
        records: list[dict] = []
 
        # Same reasoning as the Unstructured path's bibliography drop —
        # once a page block IS (not just mentions) "Bibliography" or
        # "References" as its own short line, everything from there to
        # the end of the document is skipped, since that section is
        # always the final one in an ISO standard.
        _biblio_re = re.compile(r"^\s*(bibliography|references)\s*$", re.IGNORECASE)
        _hit_biblio = False

        for page_num, page in enumerate(doc, start=1):

            if _hit_biblio:

                break

            text = clean_text(strip_pdf_boilerplate(page.get_text("text")))

            if not text:

                continue
 
            # Split page into logical blocks by double newline

            blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
 
            for block in blocks:

                if _biblio_re.match(block):

                    logger.info(
                        f"{pdf_path.name}: dropped page {page_num} onward "
                        f"('{block}' section — bibliography/references "
                        f"content excluded from evidence)"
                    )
                    _hit_biblio = True

                    break

                records.append({

                    "content":       block,

                    "document_type": doc_type,

                    "document_name": pdf_path.name,

                    "page_number":   page_num,

                    "element_type":  "raw",

                    # Suppress clause detection on blocks that look like
                    # table layouts (tabs or several pipe characters suggest
                    # column-separated table content, e.g. an SOA table) —
                    # same reasoning as the Unstructured path above.
                    "clause":        (

                        ""

                        if "\t" in block or block.count("|") > 3

                        else detect_clause(block)

                    ),

                    "section_title": "",

                    "parent_section": "",

                })
 
        doc.close()

        logger.info(f"PyMuPDF extracted {len(records)} blocks from {pdf_path.name}")

        return records
 
    except Exception as e:

        logger.error(f"PyMuPDF also failed on {pdf_path.name}: {e}")

        return []
 
 
# ── OCR placeholder ───────────────────────────────────────────────────────────
 
def parse_with_ocr(pdf_path: Path, doc_type: DocumentType) -> list[dict]:

    """

    Placeholder for future OCR support (e.g. Tesseract via pytesseract).

    Called when both primary and fallback parsers return empty results.

    """

    logger.warning(f"OCR not implemented — {pdf_path.name} returned no text")

    return []
 
 
# ── Layout-aware table extraction (pdfplumber) ───────────────────────────────
#
# WHY THIS EXISTS: Unstructured (strategy="fast") and the PyMuPDF fallback
# both read a page as a linear stream of text in roughly visual order —
# neither has any real concept of "this text is row 11, column 2 of a
# table." A multi-column table (Clause | Description A | Description B)
# gets flattened into one long ribbon of text per block, which causes
# three distinct, previously-reported symptoms:
#   1. detect_clause() regex-matches the FIRST number-shaped token in that
#      ribbon, which is frequently the wrong one — e.g. always resolving
#      to "8" regardless of the row's real clause number.
#   2. With no column separator, only whichever column's text happened to
#      dominate the flattened string survives — a second text column
#      effectively disappears from the chunk entirely.
#   3. Text from the END of one row and the START of the next can end up
#      concatenated together ("previous row bleeding into the next").
#
# pdfplumber's page.find_tables() detects the actual table grid (using
# ruling lines / whitespace alignment) and returns true row/column cells,
# so each row can be turned into ONE clean, unambiguous PageRecord instead
# of a scrambled ribbon of text.

_TABLE_CLAUSE_CELL_RE = re.compile(
    r"^\s*\(?[A-Za-z]?\.?\d{1,3}(\.\d{1,3}){0,4}\.?\)?\s*$"
)

# Header words that mean "this column is a plain row index, not a clause
# or section reference" — e.g. a "Statement of Applicability" table's
# "Sr.No" column. A column full of clause-shaped values (bare digits DO
# match _TABLE_CLAUSE_CELL_RE) is not automatically a real clause column:
# a plain 1..N row counter matches that same regex just as well as a real
# clause number does. Used together with the sequential-run check below.
_INDEX_COLUMN_HEADER_RE = re.compile(
    r"^\s*(sr\.?\s*no\.?|s\.?\s*no\.?|sl\.?\s*no\.?|#|no\.?|item\s*no\.?|row)\s*\.?\s*$",
    re.IGNORECASE,
)


def _is_sequential_index_column(cells: list[str]) -> bool:
    """
    True if `cells` (already filtered to non-empty, clause-shaped values)
    is a plain 1, 2, 3, ... N run — the signature of a row-index / serial-
    number column, not a real clause or section reference. Real clause
    numbering essentially never runs as an unbroken plain integer sequence
    for every single row of a table (real ISO/policy clauses look like
    "2.10", "A.8.1", skip around, repeat parents, etc.) — a table where
    EVERY row's "clause" is exactly its row position is the single
    strongest signal that column is just counting rows, not identifying
    content. Rejecting it here is what stops table rows surfacing as
    client_section "8"/"9"/"10" — labels that mean nothing to a reader and
    collide with the document's own real numbered section headings
    elsewhere in the text.
    """
    if len(cells) < 2:
        return False
    try:
        nums = [int(c.strip(" ().")) for c in cells]
    except ValueError:
        return False
    return nums == list(range(nums[0], nums[0] + len(nums)))


def _identify_clause_column(data_rows: list[list], header_row: list | None = None) -> int | None:
    """
    Return the index of whichever column's cells look like clause/item
    numbers most consistently (e.g. "10", "2.11", "A.5.1"), or None if no
    column clears a 50% match rate, the column's header reads like a row
    index ("Sr.No", "#", ...), or the column's values are a plain 1..N
    sequential run — meaning this table probably doesn't have a dedicated
    clause column at all (e.g. a pure two-column glossary table, or a
    Statement-of-Applicability table whose only "number" column is a row
    counter), so callers should fall back to detect_clause() on the row
    instead of trusting a bad guess.
    """
    if not data_rows:
        return None

    n_cols = max((len(r) for r in data_rows), default=0)
    best_col, best_ratio = None, 0.0

    for col_idx in range(n_cols):
        header_cell = ""
        if header_row is not None and col_idx < len(header_row):
            header_cell = (header_row[col_idx] or "").strip()
        if header_cell and _INDEX_COLUMN_HEADER_RE.match(header_cell):
            continue  # explicitly labeled as a row index — never a clause column

        cells = [
            (r[col_idx] or "").strip()
            for r in data_rows
            if col_idx < len(r) and (r[col_idx] or "").strip()
        ]
        if not cells:
            continue

        matches = sum(1 for c in cells if _TABLE_CLAUSE_CELL_RE.match(c))
        ratio = matches / len(cells)
        if ratio < 0.5:
            continue

        matching_cells = [c for c in cells if _TABLE_CLAUSE_CELL_RE.match(c)]
        if _is_sequential_index_column(matching_cells):
            continue  # plain row counter, not a real clause reference

        if ratio > best_ratio:
            best_ratio, best_col = ratio, col_idx

    return best_col


def _identify_sequential_index_column(data_rows: list[list]) -> int | None:
    """
    Return the index of a column whose values form a plain 1..N sequential
    run (a row-index / Sr.No column) — the same check _identify_clause_column
    uses to REJECT a column as a clause reference, exposed separately so
    parse_tables_with_pdfplumber() can still use that column for a
    synthetic, collision-proof row label instead of discarding the
    information entirely.
    """
    if not data_rows:
        return None

    n_cols = max((len(r) for r in data_rows), default=0)
    for col_idx in range(n_cols):
        cells = [
            (r[col_idx] or "").strip()
            for r in data_rows
            if col_idx < len(r) and (r[col_idx] or "").strip()
        ]
        if not cells:
            continue
        matching_cells = [c for c in cells if _TABLE_CLAUSE_CELL_RE.match(c)]
        if len(matching_cells) / len(cells) >= 0.5 and _is_sequential_index_column(matching_cells):
            return col_idx

    return None


def _looks_like_bogus_table(rows: list[list]) -> bool:
    """
    True if an extracted "table" actually looks like mis-split narrative
    prose rather than a real table.

    pdfplumber's fully text/whitespace-based strategy (vertical_strategy=
    "text") finds column boundaries by looking for consistent gaps between
    words — on a page of ordinary justified paragraph text this can and
    does hallucinate "columns" out of nothing, chopping words in half
    across adjacent cells (one cell ending "...Enviro", the next starting
    "nmental..."). Confirmed directly against this codebase's own sample
    documents: the default line-based strategy correctly found ONLY the
    document's two real tables with zero false positives, while the
    text/text fallback turned every other page into dozens of garbled
    "table rows." A real table's cells essentially never split a single
    word across a column boundary; a page of paragraph text run through a
    bad table-strategy does this constantly — so the fraction of
    adjacent-cell pairs that would rejoin into one lowercase word if
    concatenated is a reliable tell.
    """
    if not rows:
        return False

    split_word_pairs = 0
    total_pairs = 0

    for row in rows:
        cells = [(c or "").strip() for c in row]
        for a, b in zip(cells, cells[1:]):
            if not a or not b:
                continue
            total_pairs += 1
            if a[-1].isalpha() and a[-1].islower() and b[0].isalpha() and b[0].islower():
                split_word_pairs += 1

    if total_pairs < 3:
        return False

    return (split_word_pairs / total_pairs) >= 0.15


def parse_tables_with_pdfplumber(pdf_path: Path, doc_type: DocumentType) -> list[dict]:
    """
    Extract every table on every page as clean, row-accurate PageRecord
    dicts using pdfplumber's grid-aware table detection.

    Each table row becomes ONE record:
      - clause  : taken directly from whichever column was identified as
                  the clause/item-number column (see
                  _identify_clause_column) — NOT guessed by running
                  detect_clause() on flattened row text, which is what
                  produced the "always resolves to 8" bug. If no clause
                  column is found, clause is left empty and downstream
                  detect_clause() gets a chance on the joined row text
                  instead (safe fallback for non-clause tables).
      - content : every OTHER (non-clause) column's cell text, joined with
                  " | " so multiple text columns stay distinguishable
                  instead of being silently flattened together — this is
                  what fixes "only one of the two text columns shows up."
      - element_type: "Table" — this already makes chunking/splitter.py
                  use record-boundary splitting (never cuts mid-row) and
                  makes parser.py's own clause-detection skip Table
                  elements, so this function is the single source of
                  truth for a table row's clause and content.

    Cells are read directly from pdfplumber's per-cell grid, not from a
    shared text stream, so there is no possibility of one row's trailing
    text merging into the next row's leading text — the "previous row
    bleeding in" symptom cannot occur with this extraction path.
    """
    records: list[dict] = []

    try:
        import pdfplumber
    except ImportError:
        logger.warning(
            "pdfplumber not installed — table extraction skipped "
            "(pip install pdfplumber). Tables will fall back to "
            "Unstructured/PyMuPDF's flattened-text handling."
        )
        return records

    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):

                # FIX (tables still jumbled after adding pdfplumber): the
                # default find_tables() strategy detects row/column
                # boundaries from ruling LINES. Two very common real-world
                # layouts break that: (a) fully borderless, whitespace-
                # aligned tables, and (b) tables with vertical column
                # lines but NO horizontal line between every row (only an
                # outer border + header separator) — common for
                # "Statement of Applicability"-style tables with wrapped,
                # multi-line cells. Against (b), line-based row detection
                # can misjudge where one row ends and the next begins
                # whenever cell text wraps differently, shifting which
                # "Details"/"Purpose served" text pairs with which row —
                # exactly the symptom of one row's content surfacing under
                # a different row's number. Trying progressively looser
                # strategies and stopping at the first one that finds
                # anything recovers both cases without giving up the more
                # precise line-based result when it's the right parse.
                # Strategy order matters: try the safest first, and NEVER
                # accept a candidate table without validating it — testing
                # directly against this codebase's own sample documents
                # showed the default (line-based) strategy alone correctly
                # found the real tables with zero false positives, the
                # middle (column-lines + text-based rows) strategy also had
                # zero false positives, but the fully text/text strategy
                # hallucinated a "table" out of ordinary paragraph text on
                # EVERY page that had no real table — so it's tried last
                # and only kept if it passes _looks_like_bogus_table().
                accepted_tables = []
                for table_settings in (
                    None,                                                        # default: lines/lines
                    {"vertical_strategy": "lines", "horizontal_strategy": "text"},  # column lines, no row lines
                    {"vertical_strategy": "text", "horizontal_strategy": "text"},   # fully borderless — riskiest, tried last
                ):
                    try:
                        found = (
                            page.find_tables(table_settings=table_settings)
                            if table_settings
                            else page.find_tables()
                        )
                    except Exception as e:
                        logger.debug(
                            f"{pdf_path.name} p.{page_num}: table detection "
                            f"failed with settings={table_settings}: {e}"
                        )
                        found = []

                    for t in found:
                        try:
                            candidate_rows = t.extract()
                        except Exception:
                            continue
                        if candidate_rows and not _looks_like_bogus_table(candidate_rows):
                            accepted_tables.append(t)

                    if accepted_tables:
                        break   # first strategy producing valid table(s) wins

                tables = accepted_tables

                for table in tables:
                    try:
                        rows = table.extract()
                    except Exception as e:
                        logger.debug(f"{pdf_path.name} p.{page_num}: table extract failed: {e}")
                        continue

                    if not rows:
                        continue   # nothing extracted at all

                    # FIX: previously ALWAYS treated row 0 as a header and
                    # dropped it via rows[1:] — silently discarding a real
                    # data row whenever a table had no header row at all.
                    # Only drop row 0 when it actually looks like a
                    # header: the clause/index column (computed from rows
                    # 1..N) has a clause-shaped value in every later row
                    # but NOT in row 0 itself.
                    probe_col = _identify_clause_column(rows[1:] if len(rows) > 1 else rows)
                    if probe_col is None:
                        probe_col = _identify_sequential_index_column(rows[1:] if len(rows) > 1 else rows)

                    first_row_is_header = len(rows) > 1
                    if len(rows) > 1 and probe_col is not None:
                        first_cell = (rows[0][probe_col] or "").strip() if probe_col < len(rows[0]) else ""
                        first_row_is_header = not bool(_TABLE_CLAUSE_CELL_RE.match(first_cell))

                    header_row = rows[0] if first_row_is_header else None
                    data_rows  = rows[1:] if first_row_is_header else rows

                    if not data_rows:
                        continue   # header-only table — nothing to record

                    # Drop stray fragment rows before column detection — a
                    # table split across a page break can leave debris
                    # (a lone repeated title cell, an orphaned header
                    # fragment) mixed in with real data rows. A row with
                    # far fewer populated cells than the table's typical
                    # row is noise, not data, and was skewing the
                    # clause-column ratio enough to let a couple of bare
                    # digits slip through unrecognised as an index column.
                    populated_counts = [sum(1 for c in r if (c or "").strip()) for r in data_rows]
                    if populated_counts:
                        modal_count = max(set(populated_counts), key=populated_counts.count)
                        data_rows = [
                            r for r, n in zip(data_rows, populated_counts)
                            if n >= max(modal_count - 1, 1)
                        ]

                    if not data_rows:
                        continue

                    clause_col = _identify_clause_column(data_rows, header_row=header_row)
                    index_col  = None
                    if clause_col is None:
                        # No genuine clause column — check for a rejected
                        # sequential-index column (e.g. "Sr.No") to use for
                        # a synthetic, collision-proof label instead of
                        # leaving every row completely unlabeled.
                        index_col = _identify_sequential_index_column(data_rows)

                    for row_num, row in enumerate(data_rows, start=1):
                        if not row or not any((c or "").strip() for c in row):
                            continue

                        clause_val = ""
                        label_val = ""
                        text_cells: list[str] = []

                        for col_idx, cell in enumerate(row):
                            cell_text = clean_text((cell or "").replace("\n", " "))
                            if not cell_text:
                                continue
                            if clause_col is not None and col_idx == clause_col:
                                clause_val = cell_text.strip(" ().")
                            elif index_col is not None and col_idx == index_col:
                                pass  # row-index value — not used as clause or content
                            else:
                                text_cells.append(cell_text)
                                if not label_val:
                                    label_val = cell_text[:80]

                        content = " | ".join(text_cells)
                        if not content:
                            continue

                        record = {
                            "content":       content,
                            "document_type": doc_type,
                            "document_name": pdf_path.name,
                            "page_number":   page_num,
                            "element_type":  "Table",
                            "clause":        clause_val,
                            "section_title": "",
                            "parent_section": "",
                        }

                        if not clause_val and index_col is not None:
                            # Sequential index column (e.g. Sr.No) detected
                            # and correctly rejected as a real clause
                            # reference — synthesize a label that can never
                            # collide with a genuine document clause number
                            # (a bare "8" could and did collide with real
                            # heading "8." elsewhere in the same document)
                            # while still keeping each row its own distinct
                            # section instead of merging into whatever
                            # narrative section precedes the table.
                            idx_val = (row[index_col] or "").strip() if index_col < len(row) else str(row_num)
                            record["clause"] = f"SoA-Row-{idx_val or row_num}"
                            record["section_title"] = label_val
                        elif not clause_val:
                            # No clause column and no index column either —
                            # give detect_clause() a shot at the joined row
                            # text as a last-resort fallback.
                            record["clause"] = detect_clause(content)

                        records.append(record)

    except Exception as e:
        logger.warning(f"pdfplumber table extraction failed on {pdf_path.name}: {e}")
        return []

    if records:
        logger.info(
            f"pdfplumber extracted {len(records)} table row record(s) "
            f"from {pdf_path.name}"
        )

    return records


# ── Public API ────────────────────────────────────────────────────────────────
 
def parse_pdf(pdf_path: str | Path, doc_type: DocumentType) -> list[dict]:

    """

    Parse a PDF file and return a list of PageRecord dicts.
 
    Tries parsers in order:

      1. Unstructured (structured elements)

      2. PyMuPDF     (page-level text blocks)

      3. OCR         (placeholder — returns empty)
 
    Args:

        pdf_path : path to the PDF file

        doc_type : "iso" or "client"
 
    Returns:

        List of PageRecord dicts ready for the chunking layer.

    """

    pdf_path = Path(pdf_path)

    if not pdf_path.exists():

        raise FileNotFoundError(f"PDF not found: {pdf_path}")
 
    # Quick pre-check: detect image-only / password-protected PDFs

    try:

        import fitz

        _doc = fitz.open(str(pdf_path))

        _total_text = "".join(p.get_text("text") for p in _doc).strip()

        _doc.close()

        if not _total_text:

            logger.error(

                f"{pdf_path.name} contains NO extractable text. "

                "It is likely a scanned image-only PDF. "

                "AuditLens requires text-based PDFs. "

                "Please use a text-selectable version of the ISO standard."

            )

            return []

        logger.info(f"{pdf_path.name} — pre-check passed, {len(_total_text)} chars of text found")

    except Exception as _e:

        logger.warning(f"Pre-check failed for {pdf_path.name}: {_e}")
 
    records = parse_with_unstructured(pdf_path, doc_type)
 
    if not records:

        records = parse_with_pymupdf(pdf_path, doc_type)
 
    if not records:

        records = parse_with_ocr(pdf_path, doc_type)
 
    if not records:

        logger.error(f"All parsers failed for {pdf_path.name}")

        return records

    # ── Layout-aware table replacement ───────────────────────────────────
    # The narrative parser above (Unstructured or PyMuPDF) already produced
    # SOME representation of any tables on the page, but as flattened,
    # column-blind text (see parse_tables_with_pdfplumber()'s docstring for
    # why that's unreliable — wrong clause detection, missing columns, row
    # bleed). Drop those flattened "Table" records and replace them with
    # pdfplumber's row/column-accurate extraction. Non-table records
    # (Title, NarrativeText, "raw" blocks that aren't tables) are left
    # untouched — this only touches what was already tagged as tabular.
    table_records = parse_tables_with_pdfplumber(pdf_path, doc_type)

    if table_records:

        non_table_records = [r for r in records if r.get("element_type") != "Table"]

        dropped = len(records) - len(non_table_records)

        if dropped:

            logger.info(
                f"{pdf_path.name}: replaced {dropped} flattened Table record(s) "
                f"with {len(table_records)} row-accurate record(s) from pdfplumber"
            )

        # Table records are inserted in page order relative to the
        # surrounding narrative content by simple page-number sort, so a
        # table's rows still appear near the heading/paragraph that
        # introduced them rather than all being dumped at the end.
        records = sorted(
            non_table_records + table_records,
            key=lambda r: r.get("page_number", 0),
        )

    return records
 