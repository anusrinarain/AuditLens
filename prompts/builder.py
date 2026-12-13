"""

prompts/builder.py

-------------------

Prompt construction layer for AuditLens.
 
Builds the structured prompt sent to each LLM.
 
Prompt structure:

  1. System instruction — role, behaviour, constraints

  2. ISO evidence       — reranked ISO standard chunks

  3. Client evidence    — reranked client policy chunks

  4. Compliance rules   — evaluation criteria

  5. Output schema      — strict JSON format instruction
 
Key constraints baked into the system instruction:

  - Never invent evidence

  - Every finding must be traceable to retrieved text

  - Return raw JSON only — no markdown, no preamble
 
Output JSON schema per finding:

  {

    "clause_id":       "",

    "status":          "Compliant|Partial|Non-Compliant",

    "confidence":      float 0-1,

    "iso_evidence":    "",

    "client_evidence": "",

    "gap":             "",

    "recommendation":  "",

    "priority":        "Critical|High|Medium|Low",

    "timeline":        int (days)

  }

"""
 
from utils.helpers import get_logger
 
logger = get_logger("auditlens.prompts")
 
# ── Valid ISO clause reference ──────────────────────────────────────────────

# Injected into every prompt so the LLM cannot cite a clause ID that was
# never actually retrieved/shown to it as evidence.
#
# FIX (Issue #4 — model citing clauses like "4.1" that don't exist in your
# document): the previous version of this hardcoded a static ISO 27001:2022
# clause list ("4.1, 4.2, 4.3, 4.4" etc.). An earlier revision of this fix
# tried building the whitelist from the OKF ontology (data/framework/
# iso27001_2022.json) instead — but that's still wrong when OKF isn't your
# ISO source at all. If you're ingesting ISO/IEC 27002 as a plain PDF via
# ingest_iso_pdf_documents() (iso_source="secondary"), the whitelist needs
# to reflect the clauses THAT DOCUMENT actually contains — 27002's own
# numbering, whatever it turns out to be — not 27001's clause 4.1-4.4,
# which don't exist in a 27002 PDF at all.
#
# The robust fix is to stop guessing a "standard" list altogether: build the
# whitelist PER PROMPT CALL, directly from the clause IDs present in the
# iso_chunks that were actually retrieved and are about to be shown to the
# model in the ISO STANDARD EVIDENCE block below. This is correct
# regardless of source — OKF only, secondary PDF only ("both"'s ISO
# evidence is just whatever combination of chunks was retrieved) — because
# it never assumes a standard's shape, it just reflects what evidence this
# specific call is actually holding.


def _sort_key(clause_id: str):

    """Best-effort numeric sort key; falls back to plain string sort for

    IDs that don't look like dotted numbers (works for both 27001-style

    "A.8.1" and 27002-style "8.1" / "5.1.2" clause numbering)."""

    try:

        parts = clause_id.upper().lstrip("A").lstrip(".").split(".")

        return [int(p) if p.isdigit() else p for p in parts]

    except Exception:

        return [clause_id]


def build_valid_clauses_block(iso_chunks: list[dict]) -> str:

    """

    Build the "VALID CLAUSE IDs" whitelist from the clause IDs actually

    present in this call's retrieved ISO evidence (iso_chunks), instead of

    a hardcoded/assumed standard. Works identically whether iso_chunks came

    from OKF (data/framework/iso27001_2022.json), a secondary ISO/framework

    PDF (e.g. ISO 27002 via ingest_iso_pdf_documents()), or both merged

    together — it only ever reflects what was actually retrieved.

    If no clause IDs can be extracted at all (e.g. evidence retrieval

    returned nothing), falls back to a generic instruction rather than

    inventing numbers that may not exist in your document.

    """

    ids = sorted(
        {
            (c.get("metadata", {}).get("clause") or "").strip()
            for c in (iso_chunks or [])
            if (c.get("metadata", {}).get("clause") or "").strip()
        },
        key=_sort_key,
    )

    if not ids:
        return (
            "VALID ISO CLAUSE IDs: none could be determined from the retrieved "
            "evidence for this call. Only cite a clause_id if it is explicitly "
            "labelled in the ISO STANDARD EVIDENCE block below (e.g. via a "
            "\"Clause X\" header) — never invent or infer a clause number that "
            "does not appear there."
        )

    annex_ids     = [i for i in ids if i.upper().startswith("A.")]
    normative_ids = [i for i in ids if not i.upper().startswith("A.")]

    lines = ["VALID ISO CLAUSE IDs FOR THIS CALL — use ONLY these, exactly as written:\n"]
    if normative_ids:
        lines.append(f"Clauses:\n{', '.join(normative_ids)}\n")
    if annex_ids:
        lines.append(f"Annex / control IDs:\n{', '.join(annex_ids)}\n")
    lines.append(
        "CRITICAL: These are the ONLY clause IDs present in the ISO STANDARD "
        "EVIDENCE block below for this call. Do NOT cite any clause ID that "
        "is not in this exact list, even if it looks like a plausible clause "
        "number for this standard — if it wasn't retrieved as evidence here, "
        "you have no basis to cite it. Do NOT invent or guess clause IDs."
    )
    return "\n".join(lines)
 
 
# ── System instruction ─────────────────────────────────────────────────────────
 
SYSTEM_INSTRUCTION = """You are an experienced ISO/IEC Lead Auditor conducting a formal compliance gap analysis.
 
CRITICAL CONSTRAINT: Only use clause/control IDs that appear in the "VALID ISO CLAUSE IDs FOR THIS CALL" list provided below — that list is built directly from the ISO evidence actually retrieved for this call, so it is always correct for whichever standard/document is currently being audited against (ISO 27001, ISO 27002, or any other ingested framework). Do NOT cite a clause ID from memory or general knowledge of any standard, even one you are confident is real — if it is not in that list, you have no evidence for it here.
 
Your task is to MAP each section of the CLIENT policy document against the relevant ISO clauses and controls shown in the evidence below.
 
Your responsibilities:

- For EACH section or clause in the CLIENT document, identify which ISO clauses (from the VALID CLAUSE IDs list only) it is relevant to.

- Assess whether that client section FULLY, PARTIALLY, or DOES NOT satisfy those ISO requirements.

- Produce one finding per client section — listing ALL ISO clauses it maps against.

- Base every finding EXCLUSIVELY on the evidence provided below.

- Never invent, assume, or extrapolate evidence not present in the retrieved text.

- Be conservative: when evidence is ambiguous, mark status as Partial or Non-Compliant.

- Cover EVERY client section visible in the CLIENT POLICY EVIDENCE — do not skip any.

- Your output will be reviewed by a qualified auditor and used in a formal audit report.
 
SECTION IDENTIFICATION RULES — read carefully:

- A "CLIENT-SECTION" label that is a document title, cover page, or table of contents (e.g. matches the overall document name, or reads like a title rather than a numbered clause) is NOT an assessable section. Skip it entirely — do not produce a finding for it.

- Only produce findings for sections that describe specific procedures, controls, or requirements — not for title pages, headers, or document metadata.
 
CLIENT_SECTION FIELD — critical, common mistake to avoid:

- "client_section" MUST be copied from the "CLIENT-SECTION: ..." label shown in the CLIENT POLICY EVIDENCE block below (e.g. "2.11", "4.7", "Section 4 - Access Control"). It identifies WHERE in the CLIENT document this finding came from.

- "client_section" is NEVER an ISO clause or Annex A control ID. Do not write values like "A.7.1", "A.8.1", "9.1", or "4.1" into client_section — those belong ONLY in "clause_id" / "iso_clauses".

- WRONG example: {{"client_section": "A.7.1", "clause_id": "A.7.1", ...}} — this is invalid; client_section must never equal an ISO clause pattern.

- If you cannot identify a specific client section label for a piece of evidence, use "General" — never substitute the ISO clause ID.
 
GAP AND RECOMMENDATION SPECIFICITY RULES — critical:

- The "gap" field MUST reference the SPECIFIC content of THIS client section. Never reuse the same gap wording across multiple sections.

- If two different client sections genuinely share the same gap, you must still phrase the gap text differently, citing what is actually present (or absent) in EACH section's specific evidence.

- A gap like "Lack of explicit mention of X" copied verbatim across multiple findings is a sign you are not reading each section individually — re-read the CLIENT-SECTION text for each finding before writing the gap.

- The "recommendation" field must also be tailored — do not copy-paste the same recommendation sentence across unrelated sections.
 
ISO CLAUSE MAPPING RULES — critical:

- Only include an ISO clause in "iso_clauses" or as "clause_id" if the client section's content DIRECTLY relates to that clause's subject matter.

- Do NOT include a clause just because it appeared in the retrieved ISO evidence — only include clauses that are topically relevant to what the CLIENT TEXT actually discusses.

- Example: if the client section discusses physical security perimeters, do NOT also cite A.8.1 (user endpoint devices) unless the client text also explicitly discusses endpoint devices.
 
Output format:

- Return ONLY a valid JSON array of finding objects.

- No markdown formatting. No preamble. No explanation. No trailing text.

- Each finding must follow the exact schema provided."""
 
 
# ── JSON output schema ─────────────────────────────────────────────────────────
 
OUTPUT_SCHEMA = """Required JSON schema for each finding:

{

  "client_section":  "Section or clause reference from the CLIENT document (e.g. '3.1', 'Section 4 - Access Control', 'Policy 2.3'). Use 'General' if the client doc has no clause numbering.",

  "iso_clauses":     ["list", "of", "ISO", "clause", "IDs", "this", "client", "section", "was", "mapped", "against", "-", "ONLY", "from", "the", "VALID", "ISO", "CLAUSE", "IDs", "list", "above"],

  "clause_id":       "ISO clause/control ID — ONLY from the VALID ISO CLAUSE IDs list above, copied exactly as written there. Do not use an ID from general knowledge of any standard if it is not in that list.",

  "status":          "Compliant | Partial | Non-Compliant",

  "confidence":      <float between 0.0 and 1.0>,

  "iso_evidence":    "Direct quote or close paraphrase from the ISO evidence below",

  "client_evidence": "Direct quote or close paraphrase from the client evidence below",

  "gap":             "Specific description of what is missing or insufficient in the client document",

  "recommendation":  "Concrete action the organisation should take",

  "priority":        "Critical | High | Medium | Low",

  "timeline":        <integer number of days recommended for remediation>

}
 
Return a JSON array: [ { finding 1 }, { finding 2 }, ... ]

IMPORTANT: Produce one finding per CLIENT section / clause that was evaluated.

Map each client section against ALL relevant ISO clauses it touches.

If no gap is found for a client section, still return an entry with status "Compliant".

Cover every client section visible in the CLIENT POLICY EVIDENCE below."""
 
 
# ── Compliance evaluation rules ────────────────────────────────────────────────
 
EVALUATION_RULES = """Compliance evaluation rules:

1. Compliant    — Client policy fully and explicitly addresses the ISO requirement.

2. Partial      — Client policy partially addresses the requirement; gaps exist.

3. Non-Compliant — Client policy does not address the ISO requirement at all.
 
Priority assignment:

- Critical: gaps that could result in a major data breach or audit failure.

- High:     gaps that significantly weaken the ISMS.

- Medium:   gaps that should be addressed but carry moderate risk.

- Low:      minor improvements with limited security impact.
 
Timeline guidance:

- Critical → 30 days

- High     → 60 days

- Medium   → 90 days

- Low      → 180 days"""
 
 
# ── Evidence formatting ────────────────────────────────────────────────────────
 
def _looks_like_title(text: str, doc_name: str) -> bool:

    """

    Detect if a section label is actually the document's own title/cover page

    rather than an assessable numbered section.
 
    Heuristics:

      - Text closely matches the document filename (minus extension)

      - Text has no leading digit/number pattern AND is short (typical of titles)

      - Text contains words like "Policy & Procedure" / "Procedures" as a

        standalone phrase matching the doc name almost verbatim

    """

    if not text:

        return False

    text_norm = text.strip().lower()

    doc_norm  = doc_name.rsplit(".", 1)[0].strip().lower() if doc_name else ""
 
    # Strip common doc-name punctuation differences for fuzzy match

    import re

    text_clean = re.sub(r"[^a-z0-9 ]", "", text_norm)

    doc_clean  = re.sub(r"[^a-z0-9 ]", "", doc_norm)
 
    if doc_clean and (text_clean == doc_clean or doc_clean in text_clean or text_clean in doc_clean):

        return True
 
    return False
 
 
def format_evidence_block(chunks: list[dict], label: str) -> str:

    """

    Format a list of reranked chunks into a readable evidence block for the prompt.
 
    Args:

        chunks: list of reranked chunk dicts from reranker.py

        label:  "ISO STANDARD EVIDENCE" or "CLIENT POLICY EVIDENCE"
 
    Returns:

        Formatted multi-line string block.

    """

    if not chunks:

        return f"## {label}\n[No evidence retrieved]\n"
 
    # Chunk type labels for LLM context

    CHUNK_TYPE_LABEL = {

        "rollup":      "[FULL SECTION]",

        "breadcrumb":  "[SECTION OVERVIEW]",

        "leaf":        "[CLAUSE TEXT]",

    }
 
    lines = [f"## {label}"]

    for i, chunk in enumerate(chunks, start=1):

        meta       = chunk.get("metadata", {})

        clause     = meta.get("clause", "")

        section    = meta.get("section_title", "")

        doc_name   = meta.get("document_name", "")

        page       = meta.get("page_start", "")

        score      = chunk.get("rerank_score", 0.0)

        chunk_type = meta.get("chunk_type", "leaf")

        type_label = CHUNK_TYPE_LABEL.get(chunk_type, "")
 
        header_parts = []

        if "CLIENT" in label:

            section_label = clause or section or "General"

            is_title = _looks_like_title(section_label, doc_name) or _looks_like_title(section, doc_name)

            if is_title:

                header_parts.append(f"CLIENT-SECTION: {section_label} [DOCUMENT TITLE — DO NOT ASSESS, SKIP THIS]")

            else:

                header_parts.append(f"CLIENT-SECTION: {section_label}")

        else:

            if clause:    header_parts.append(f"Clause {clause}")

            if section:   header_parts.append(section)

        if type_label: header_parts.append(type_label)

        if doc_name:   header_parts.append(doc_name)

        if page:       header_parts.append(f"p.{page}")

        header_parts.append(f"[relevance: {score:.3f}]")
 
        header = " | ".join(header_parts)

        lines.append(f"\n[{i}] {header}")

        lines.append(chunk.get("text", chunk.get("enriched_text", "")))
 
    return "\n".join(lines)
 
 
# ── Main prompt builder ────────────────────────────────────────────────────────
 
def build_prompt(

    query: str,

    iso_chunks: list[dict],

    client_chunks: list[dict],

    clause_filter: str = "",

    document_index: str = "",

) -> str:

    """

    Assemble the complete audit prompt.
 
    Args:

        query:          The audit query or clause topic

        iso_chunks:     Top-5 reranked ISO evidence chunks

        client_chunks:  Top-5 reranked client policy chunks

        clause_filter:  Optional specific clause to focus on (e.g. "9.1")

        document_index: Optional compact "clause — section title" list
                         covering EVERY distinct client section across the
                         whole document (built once by
                         api.pipeline._build_document_index and reused for
                         every batch) — not just the handful of chunks in
                         THIS batch's client_chunks. Lets the model
                         recognise when a section it's looking at right
                         now is a brief mention of something covered in
                         full detail elsewhere in the document (e.g.
                         "2.4.3 Visitor Management" is a one-line note,
                         but "2.9 Visitor Management" — listed here even
                         though it's not in this batch's own client_chunks
                         — has the actual detailed procedure), instead of
                         judging a brief mention in isolation as if it
                         were the complete policy. Purely additional
                         context: the evidence the model can actually
                         quote from is still only what's in client_chunks
                         above; document_index just tells it what ELSE
                         exists in the document, by clause/title, so it
                         knows to weigh a thin match accordingly rather
                         than mistake it for the whole picture.

    Returns:

        The complete prompt string ready to send to any LLM.

    """

    iso_block    = format_evidence_block(iso_chunks,    "ISO STANDARD EVIDENCE")

    client_block = format_evidence_block(client_chunks, "CLIENT POLICY EVIDENCE")

    # Built from THIS call's actual retrieved iso_chunks — see
    # build_valid_clauses_block()'s docstring for why this replaced a
    # hardcoded/ontology-derived list.
    valid_clauses_block = build_valid_clauses_block(iso_chunks)
 
    clause_directive = (

        f"\nFocus your analysis on ISO clause / control: {clause_filter}\n"

        if clause_filter else ""

    )

    # Only rendered when the caller actually has a document-wide index to
    # offer (older/direct callers that don't pass document_index still get
    # the exact same prompt as before — this is purely additive). Placed
    # right after CLIENT POLICY EVIDENCE, since it's context ABOUT that
    # evidence (what else exists alongside it in the document), not a
    # standalone section in its own right.
    document_index_block = (
        f"\n---\n\n## FULL DOCUMENT SECTION INDEX\n"
        f"Every section in the client document, for context — NOT all of "
        f"these appear as evidence above. If a section you're evaluating "
        f"looks like a brief mention or definition, check this list for a "
        f"similarly-named section elsewhere that likely covers it in full "
        f"detail; note that in your gap/recommendation rather than judging "
        f"the brief mention as if it were the complete policy.\n\n"
        f"{document_index}\n"
        if document_index else ""
    )
 
    prompt = f"""{SYSTEM_INSTRUCTION}
 
---
 
{valid_clauses_block}
 
---
 
{iso_block}
 
---
 
{client_block}
{document_index_block}
---
 
{EVALUATION_RULES}
 
---
 
{OUTPUT_SCHEMA}
 
---
 
AUDIT QUERY: {query}{clause_directive}
 
Instructions:

1. Read every CLIENT POLICY EVIDENCE section above carefully.

2. For each client section, determine which ISO clauses it addresses.

3. Produce one JSON finding per client section.

4. Do NOT stop early — cover all client sections in the evidence above.

5. Output the complete JSON array and nothing else.
 
Produce the JSON findings array now:"""
 
    logger.debug(
        f"Prompt built — {len(prompt)} chars, {len(iso_chunks)} ISO + "
        f"{len(client_chunks)} client chunks"
        + (f", document_index ({len(document_index)} chars)" if document_index else "")
    )

    return prompt
 