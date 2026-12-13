from __future__ import annotations
 
import re
 
from dataclasses import dataclass, field

# FIX: Correct the import to use the standard LangChain text splitter module
 
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP, SECTION_SIZE_LIMIT, MIN_CHUNK_BODY_CHARS
 
from utils.helpers import get_logger, chunk_id, clean_text

logger = get_logger("auditlens.chunking")


# ── Data structures ───────────────────────────────────────────────────────────

@dataclass
 
class Chunk:
 
    text:         str
 
    enriched_text: str
 
    metadata:     dict
 
    chunk_id:     str = field(default="")

    def __post_init__(self):
 
        if not self.chunk_id:
 
            self.chunk_id = chunk_id(self.text, self.metadata)


@dataclass
 
class Section:
 
    title:         str
 
    parent_section: str
 
    clause:        str
 
    document_type: str
 
    document_name: str
 
    page_start:    int
 
    page_end:      int
 
    records:       list[dict] = field(default_factory=list)

    @property
 
    def full_text(self) -> str:
 
        return " ".join(r["content"] for r in self.records)

    @property
 
    def char_count(self) -> int:
 
        return len(self.full_text)
 
    @property
 
    def is_table(self) -> bool:
 
        """

        True if this section is made up of (or dominated by) table-element

        records. Used by split_section() to switch from character-window

        splitting to record-boundary splitting -- a table row extracted by

        Unstructured is one record; cutting mid-record cuts mid-row, which

        is exactly the "partial value from the previous row bleeding in"

        symptom this property exists to prevent. A section counts as a

        table if at least half its records came from a Table element --

        using "any" instead would misfire on a narrative section that

        merely follows a small table before the next Title, since

        group_into_sections() doesn't currently start a new section at

        every element_type change, only at Titles/clause changes.

        """
 
        if not self.records:
 
            return False
 
        table_records = sum(1 for r in self.records if r.get("element_type") == "Table")
 
        return table_records / len(self.records) >= 0.5


# ── Metadata injection ────────────────────────────────────────────────────────

def inject_metadata(text: str, metadata: dict) -> str:
 
    lines = []
 
    if metadata.get("document_name"):
 
        lines.append(f"Document: {metadata['document_name']}")
 
    if metadata.get("clause"):
 
        lines.append(f"Clause: {metadata['clause']}")
 
    if metadata.get("section_title"):
 
        lines.append(f"Section: {metadata['section_title']}")
 
    if metadata.get("parent_section"):
 
        lines.append(f"Parent Section: {metadata['parent_section']}")

    prefix = "\n".join(lines)
 
    return f"{prefix}\n\n{text}" if prefix else text


# ── Section detection ─────────────────────────────────────────────────────────

# Language that shows up almost exclusively in a document's front-matter
 
# control table (Version / Date / Author / Reviewed By / Approved By) or a
 
# revision-history block — never in real policy/procedure prose.
 
_DOC_CONTROL_KEYWORDS = (
 
    "approved by", "reviewed by", "prepared by", "issued by", "document owner",
 
    "version history", "revision history", "amendment record", "effective date",
 
    "date of issue", "classification:", "document control", "document number",
 
    "document title", "author:",
 
)


def _is_doc_control_section(section: "Section") -> bool:
 
    """
 
    Detect a section that is really a document-control / revision-history
 
    table row rather than assessable policy content.

    Front-matter tables (Version | Date | Author | Reviewed By | Approved
 
    By) commonly parse into a sequence of very short records, each carrying
 
    a short numeric-looking `clause` value (a version number, or a
 
    day/month fragment pulled from a date) that the start_new condition
 
    above treats as the beginning of a brand-new section — fragmenting one
 
    table into a dozen tiny sections labelled "2", "8", "30", etc. with
 
    almost no real prose, which would otherwise reach embedding, retrieval,
 
    and eventually the LLM as if they were genuine numbered policy clauses.

    Both conditions must hold: the section's clause is a bare 1-2 digit
 
    number (no decimal point, so a real clause reference like "2.11" is
 
    never caught) AND its accumulated text contains control-table language.
 
    Either alone is far too broad to use as a filter on its own — plenty of
 
    legitimate sections are just labelled "2" or "8".
 
    """
 
    clause = (section.clause or "").strip()
 
    if not re.fullmatch(r"\d{1,2}", clause):
 
        return False

    text_lower = section.full_text.lower()
 
    return any(keyword in text_lower for keyword in _DOC_CONTROL_KEYWORDS)


def _top_level_clause(clause: str) -> str:
 
    """

    Return the grouping key for a clause so that a parent clause and its

    sub-clauses stay inside the SAME Section instead of being fragmented

    into separate ones.

    4.7    → "4.7"   (parent, unchanged)

    4.7.1  → "4.7"   (child -> rolled under parent)

    4.7.2  → "4.7"   (same)

    4.8    → "4.8"   (genuinely new sibling)

    A.8.1  → "A.8.1" (Annex A controls are leaf-level, keep as-is)

    Without this, group_into_sections() started a brand-new Section every

    time the clause string changed at all, so "4.7", "4.7.1", "4.7.2" ended

    up as three separate sections/chunks. In a full audit those chunks can

    land in different batches (see api/pipeline.py:_batch_chunks), so the

    model sometimes only ever sees the bare "4.7" heading with no body and

    reports Non-Compliant even though the detail lives two batches away in

    "4.7.1"/"4.7.2". Rolling sub-clauses under their parent keeps the full

    picture together.

    """
 
    if not clause:
 
        return ""
 
    if clause.upper().startswith("A."):
 
        return clause.upper()
 
    parts = clause.split(".")
 
    if len(parts) >= 3:
 
        return ".".join(parts[:2])   # X.Y.Z → X.Y
 
    return clause


def group_into_sections(records: list[dict]) -> list[Section]:
 
    if not records:
 
        logger.warning("Chunker received an completely EMPTY records list from the parser!")
 
        return []

    sections: list[Section] = []
 
    current_section: Section | None = None
 
    current_parent: str = ""
 
    dropped_doc_control = 0

    for record in records:
 
        is_title    = record.get("element_type") == "Title"
 
        new_clause  = record.get("clause", "")

        # Table rows must never trigger a new section boundary on their own.
        # A table row (e.g. an SOA/applicability table) is one record whose
        # own short numeric content — "8", "Yes", "7" — gets misread by
        # detect_clause() as if it were a genuine clause heading. Left
        # unchecked, each row starts a brand-new Section, so row N's content
        # gets attributed to whatever clause row N happened to contain,
        # while the section that actually introduced the table (e.g. real
        # clause "8") keeps absorbing later rows that belong to a
        # completely different clause ("7") in the same table. Inheriting
        # the CURRENT section's clause instead keeps the whole table inside
        # the section that introduced it.
        if record.get("element_type") == "Table" and current_section:

            new_clause = current_section.clause
 
        content     = clean_text(record.get("content", ""))

        if not content:
 
            continue

        # FIX (Issue #1): group by TOP-LEVEL clause instead of exact-match,
        # so "4.7", "4.7.1", "4.7.2" all stay inside the same Section rather
        # than fragmenting into three separate ones that can later land in
        # different LLM batches. See _top_level_clause() docstring above.
        start_new = is_title or (
 
            new_clause
 
            and current_section
 
            and _top_level_clause(new_clause) != _top_level_clause(current_section.clause)
 
        )

        if start_new or current_section is None:
 
            if current_section and current_section.records:
 
                if _is_doc_control_section(current_section):
 
                    dropped_doc_control += 1
 
                else:
 
                    sections.append(current_section)
 
                    if current_section.title:
 
                        current_parent = current_section.title

            current_section = Section(
 
                title=         content if is_title else record.get("section_title", ""),
 
                parent_section=current_parent,
 
                clause=        new_clause or (current_section.clause if current_section else ""),
 
                document_type= record["document_type"],
 
                document_name= record["document_name"],
 
                page_start=    record["page_number"],
 
                page_end=      record["page_number"],
 
            )

            # FIX: Ensure Title text is still saved as content if nothing else exists
 
            current_section.records.append(record)
 
        else:
 
            current_section.records.append(record)
 
            current_section.page_end = record["page_number"]
 
            if new_clause and not current_section.clause:
 
                current_section.clause = new_clause

    if current_section and current_section.records:
 
        if _is_doc_control_section(current_section):
 
            dropped_doc_control += 1
 
        else:
 
            sections.append(current_section)

    if dropped_doc_control:
 
        logger.info(
 
            f"Dropped {dropped_doc_control} document-control-table section(s) "
 
            f"(version/date/approval table fragments) before chunking"
 
        )
 
    logger.info(f"Grouped {len(records)} records into {len(sections)} sections")
 
    return sections


# ── Stub chunk detection ──────────────────────────────────────────────────────

# Catches content that is structurally too short/empty to assess — bare page

# numbers, lone title lines with no body — independently of the exporter or

# prompt layer having to guess based on filename matching. This is the fix

# for "document title / page numbers showing up as findings": those chunks

# now never get created at all, so there is nothing for the LLM or reranker

# to accidentally surface later.
 
_PAGE_ARTIFACT_RE = re.compile(

    r"^\s*(page\s+\d+(\s+of\s+\d+)?|\d{1,3})\s*$", re.IGNORECASE

)
 
 
def _is_stub_chunk(text: str) -> bool:

    """

    True if text is too short or structurally empty to be an assessable

    finding: bare page numbers ("Page 3 of 6", "12"), or any fragment under

    MIN_CHUNK_BODY_CHARS (default 120) — which covers lone title lines like

    "Physical & Environmental Security Policy" that carry no procedural

    content of their own.

    """

    stripped = (text or "").strip()

    if len(stripped) < MIN_CHUNK_BODY_CHARS:

        return True

    if _PAGE_ARTIFACT_RE.match(stripped):

        return True

    return False
 
 
# FIX: Uncommented and properly assigned text splitter instance
 
_splitter = RecursiveCharacterTextSplitter(
 
    chunk_size=CHUNK_SIZE,
 
    chunk_overlap=CHUNK_OVERLAP,
 
    separators=["\n\n", "\n", ". ", " ", ""],
 
    length_function=len,
 
)


def _split_table_section_by_records(section: "Section", base_metadata: dict) -> list["Chunk"]:

    """

    Split an oversized table section on RECORD boundaries -- never inside

    a record's own text -- so a row/cell is always whole within whichever

    chunk it lands in. Greedily packs whole records into a chunk until

    adding the next one would exceed SECTION_SIZE_LIMIT, then starts a new

    chunk. A single record longer than SECTION_SIZE_LIMIT on its own (rare

    for a table cell, but possible for a wide merged row) is kept intact

    rather than force-split -- an oversized-but-whole row is still far

    better evidence than a row cut in half.

    """

    chunks: list[Chunk] = []

    current_records: list[dict] = []

    current_len = 0
 
    def _flush(index: int) -> Chunk:

        text = " ".join(clean_text(r.get("content", "")) for r in current_records)

        sub_meta = {**base_metadata, "chunk_index": str(index)}

        enriched = inject_metadata(text, sub_meta)

        return Chunk(text=text, enriched_text=enriched, metadata=sub_meta)
 
    for record in section.records:

        content = clean_text(record.get("content", ""))

        if not content:

            continue

        content_len = len(content) + 1
 
        if current_records and current_len + content_len > SECTION_SIZE_LIMIT:

            chunks.append(_flush(len(chunks)))

            current_records = []

            current_len = 0
 
        current_records.append(record)

        current_len += content_len
 
    if current_records:

        chunks.append(_flush(len(chunks)))
 
    logger.debug(

        f"Table section (clause={section.clause!r}) split into {len(chunks)} "

        f"record-boundary chunk(s) from {len(section.records)} row record(s)"

    )

    return chunks
 
 
def split_section(section: Section) -> list[Chunk]:
 
    full_text = section.full_text
 
    if _is_stub_chunk(full_text):

        # Log a preview (not just a count) so you can actually see what's

        # being dropped and confirm it's genuine junk, not real content that

        # the threshold is too aggressive for. Grep logs for "STUB DROPPED"

        # to review the full list after ingestion.

        preview = full_text.strip()[:80].replace("\n", " ")

        logger.debug(f"STUB DROPPED (clause={section.clause!r}): {preview!r}")

        return []   # never becomes a chunk — never reaches embedding/retrieval/LLM

    base_metadata = {
 
        "document_type":  section.document_type,
 
        "document_name":  section.document_name,
 
        "clause":         section.clause,
 
        "section_title":  section.title,
 
        "parent_section": section.parent_section,
 
        "page_start":     str(section.page_start),
 
        "page_end":       str(section.page_end),
 
    }

    if section.char_count <= SECTION_SIZE_LIMIT:
 
        enriched = inject_metadata(full_text, base_metadata)
 
        return [Chunk(
 
            text=full_text,
 
            enriched_text=enriched,
 
            metadata=base_metadata,
 
        )]

    # Table sections: never use the character-window splitter here --

    # RecursiveCharacterTextSplitter's separators ("\n\n", "\n", ". ", " ")

    # have no concept of a table row boundary, so an oversized table

    # routinely got cut mid-row, producing a chunk that starts mid-value

    # with a fragment from the PREVIOUS row still attached at the top --

    # exactly the "partial values from the previous row" symptom this

    # branch exists to fix. Table rows arrive as separate PageRecords (one

    # record per row/cell, from Unstructured's Table element or PyMuPDF's

    # per-block extraction), so splitting on RECORD boundaries instead of

    # character windows guarantees a row is only ever whole in the chunk

    # it lands in -- never split across two.

    if section.is_table:

        return _split_table_section_by_records(section, base_metadata)
 
    sub_texts = _splitter.split_text(full_text)
 
    chunks: list[Chunk] = []

    for i, sub in enumerate(sub_texts):
 
        sub_meta = {**base_metadata, "chunk_index": str(i)}
 
        enriched = inject_metadata(sub, sub_meta)
 
        chunks.append(Chunk(
 
            text=sub,
 
            enriched_text=enriched,
 
            metadata=sub_meta,
 
        ))

    return chunks


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_documents(records: list[dict]) -> list[Chunk]:
 
    sections = group_into_sections(records)

    all_chunks: list[Chunk] = []

    dropped_stubs = 0
 
    for section in sections:
 
        chunks = split_section(section)
 
        if not chunks:

            dropped_stubs += 1
 
        all_chunks.extend(chunks)

    logger.info(
 
        f"Chunking complete: {len(sections)} sections → {len(all_chunks)} chunks "

        f"({dropped_stubs} stub section(s) dropped — page numbers/title-only fragments)"
 
    )
 
    return all_chunks
 