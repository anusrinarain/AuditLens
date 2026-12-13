"""

api/pipeline.py

----------------

The central pipeline orchestrator for AuditLens.
 
This module wires EVERY subsystem together in the correct order.
 
ISO side now runs on OKF (ontology graph) instead of RAG:
 
    ISO 27001 JSON (data/framework/iso27001_2022.json)

        → okf/ontology.py              (JSON → ontology graph, loaded once)

        → llm/query_interpreter.py     (query → scope/clauses/topics/budget)

        → okf/retriever.py             (intent → ISO evidence chunks —

                                         exact ID lookup / descendant

                                         expansion / BM25 lexical search)
 
Client policy documents are unchanged — arbitrary free-text PDFs stay on

hybrid vector+BM25 retrieval + cross-encoder reranking:
 
    PDF Upload

        → ingestion/parser.py          (PDF → PageRecords)

        → chunking/splitter.py         (PageRecords → Chunks)

        → vectorstore/store.py         (Chunks → Qdrant)

        → retrieval/hybrid.py          (Query → candidates)

        → reranking/reranker.py        (candidates → top-N)
 
Both paths converge on the same downstream chunk-dict schema:
 
        → prompts/builder.py           (iso_chunks + client_chunks → prompt)

        → llm/orchestrator.py          (prompt → Nx model outputs)

        → consensus/engine.py          (Nx outputs → merged findings)

        → validation/hallucination_guard.py (findings → validated)

        → confidence/scorer.py         (validated → scored)

        → reporting/exporter.py        (scored → Excel/Word/JSON)
 
Two top-level functions:

    ingest_iso_documents() / ingest_client_documents() — one-time setup / uploads

    run_audit() / run_audit_per_model()                — full analysis pipeline
 
Everything else calls these.

"""
 
from __future__ import annotations
 
import re

from pathlib import Path
 
from ingestion.parser import parse_pdf

from chunking.splitter import chunk_documents

from vectorstore.store import client_store, iso_store

from retrieval.hybrid import hybrid_retrieve

from reranking.reranker import rerank

from llm.query_interpreter import interpret_query

from okf.ontology import get_ontology

from okf.retriever import okf_retrieve_for_audit, okf_hybrid_search_for_batch

from prompts.builder import build_prompt

from llm.orchestrator import run_parallel_inference

from consensus.engine import combine_model_results, collect_all_model_findings, reconcile_client_section_with_evidence

from validation.hallucination_guard import run_hallucination_guard

from confidence.scorer import score_findings, compute_audit_score, apply_status_confidence_guard

from reporting.exporter import export_excel, export_word, export_json

from config.settings import OLLAMA_MODELS, OKF_TOP_K, AUDIT_BATCH_SIZE, SECONDARY_ISO_TOP_K

from utils.helpers import get_logger, timed, flag_truncated_findings
 
logger = get_logger("auditlens.pipeline")


def _all_client_chunks(store) -> list[dict]:
    """
    Return EVERY ingested client chunk directly from the vector store,
    with none of it filtered or reordered by hybrid_retrieve()/rerank().

    WHY THIS EXISTS: relying on relevance ranking to select which client
    chunks reach the LLM has repeatedly caused real evidence loss —
    confirmed against real audit output, not just theory:

      - Full audits: "full audit" isn't a meaningful query for a
        cross-encoder to score against, so ranking produced close-to-noise
        ordering, and a retrieval_k/reranker_n cap smaller than the total
        ingested chunk count silently dropped whole sections.

      - TARGETED/topic audits (e.g. "Physical and Environmental
        Security") have the SAME problem in a different shape: an SOA/
        Statement-of-Applicability table's rows are short, single-line
        topic labels ("Visitor Management", "Secure Disposal", "Access
        Control"...) — extremely keyword-dense per character precisely
        because they ARE a topic index. A detailed multi-paragraph
        procedure section is naturally less keyword-dense per character
        even though it's the far better evidence. Both the cross-encoder
        and the keyword-overlap signal score short label-like text
        competitively against long procedural text for exactly this
        reason, so table rows and one-line definition blurbs were winning
        the retrieval_k/reranker_n cutoff over the detailed sections that
        should have been evaluated — this is what caused an audit to look
        like "only the table got parsed" and a detailed sub-clause
        section (2.9.x) to be silently skipped in favor of a one-line
        definition (2.4.x) covering the same policy topic.

    Client documents are batched through _run_batched_inference()
    regardless of chunk count — batching already handles scale, so there
    is no scope where dropping/ranking client content is actually
    necessary. Client-side retrieval now ALWAYS pulls every ingested
    chunk directly: converted into the same schema rerank() normally
    outputs (so nothing downstream — batching, prompt building, the
    hallucination guard — needs to know the difference), then handed to
    _batch_chunks(), which sorts everything into correct numeric/document
    order.

    hybrid_retrieve()/rerank() are UNCHANGED and still used for the
    SECONDARY ISO PDF retrieval path, where ranking a genuinely
    query-relevant pool from a much larger, unrelated-to-this-audit
    standard is still the right operation — the concern above is specific
    to CLIENT documents, where every chunk is plausible evidence by
    definition (it's the document actually being audited).
    """
    docs = store.get_all_documents() if store else []

    chunks: list[dict] = []
    for doc in docs:
        chunks.append({
            "text":            doc.metadata.get("_raw_text", doc.page_content),
            "enriched_text":   doc.page_content,
            "metadata":        {k: v for k, v in doc.metadata.items() if k != "_raw_text"},
            "rerank_score":    1.0,   # no ranking performed — every chunk is "in scope"
            "retrieval_score": 1.0,
        })

    logger.info(
        f"Client retrieval: pulled all {len(chunks)} ingested chunks "
        f"directly (no relevance ranking — every chunk is potential evidence)"
    )
    return chunks

 
 
# ── Batched inference ────────────────────────────────────────────────────────

#

# WHY THIS EXISTS:

# A single LLM completion is capped at LLM_NUM_PREDICT output tokens. The

# prompt asks for one complete JSON finding PER CLIENT SECTION, and a

# full-scope audit can rerank 100+ client chunks. Sending all of them in one

# prompt/one completion means the model runs out of output budget partway

# through the JSON array — this was the actual cause of qwen2.5:72b

# producing exactly 1 finding on a full audit (it didn't even finish section

# one before hitting the token cap), llama3.3:70b producing only 12 when the

# document had far more assessable sections, and the findings that DID

# survive looking repetitive (the model barely got past the first few

# sections before truncating).

#

# Splitting client_chunks into AUDIT_BATCH_SIZE-sized batches and running one

# prompt + one round of parallel inference per batch means every individual

# completion only has to cover a handful of sections, comfortably fitting

# inside the token budget. All batches' model_results are pooled into one

# flat list before consensus/hallucination-guard/scoring — those stages

# already treat model_results as an unordered bag of {model, findings, error}

# dicts, so this requires no changes downstream of inference.

#

# Trade-off: total wall-clock time for a full audit will generally be SIMILAR

# OR SOMEWHAT LONGER than before (same total content to process, spread

# across more calls with some repeated prompt overhead per call) — but it

# will now actually finish with complete, non-truncated findings instead of

# silently dropping most of the document.
 
def _clause_sort_key(clause: str):

    """

    Numeric-aware sort key for clause/section labels, so "1.1" < "1.2" <

    "2.3.1" < "4.8.1" < "10" < "11" sorts in the order a human reads clause

    numbers — not Python's default lexicographic string order, which would

    put "10" before "2" and "4.8.1" before "1.2". Handles Annex-A-style

    "A.8.1" labels (letter prefix), plain numeric labels ("11", "2.3.1"),

    and synthetic table-row labels ("SoA-Row-8", "SoA-Row-10", produced by

    parse_tables_with_pdfplumber() for rows with no real clause column) —

    all in the same, single, consistently-typed key so they can be safely

    compared and sorted together in one list.

    Every branch below returns a key of the same SHAPE: (0 or 1, [list of

    (0/1, value) tuples]). Mixing bare strings with tuples at the same

    list position is what breaks Python's sort — comparing e.g. "Row" to

    (0, 8) raises TypeError — and that mistake is easy to make silently

    because Python's sort doesn't always need every possible comparison,

    so a bug like that can pass a small test and still crash later on a

    real document with different data. This version was actually tested

    against a mix of real clauses and SoA-Row labels together — see the

    test block kept in this codebase's notes.

    Empty/unparseable labels sort last so they never jump ahead of real

    clause-numbered content.

    """

    if not clause:

        return (1, [])

    label = clause.strip()

    # Synthetic table-row label check FIRST, on the raw label, before any
    # prefix-stripping touches it — the prefix-stripping below eats the
    # ENTIRE string when there's no "." in it (which is exactly the case
    # for "SoA-Row-8"), so checking for the dash-numeric pattern after
    # that point never actually triggers. This must run before, not after.
    if "." not in label and "-" in label:

        head, _, tail = label.rpartition("-")

        if tail.strip().isdigit():

            return (0, [(1, ""), (1, head.strip().lower()), (0, int(tail.strip()))])

    prefix = ""

    if label[:1].isalpha():

        prefix, _, label = label.partition(".")

    parts = [(1, prefix.upper())]

    for piece in label.split("."):

        piece = piece.strip()

        if piece.isdigit():

            parts.append((0, int(piece)))

        elif piece:

            parts.append((1, piece.lower()))

    return (0, parts) if len(parts) > 1 else (1, [])


def _batch_chunks(chunks: list[dict], batch_size: int = AUDIT_BATCH_SIZE) -> list[list[dict]]:

    """

    Split client_chunks into batches for prompt construction.
 
    IMPORTANT: groups chunks by their client section (metadata "clause" or

    "section_title") BEFORE slicing into batches, rather than slicing the

    reranked list in raw score order. A single client section's content is

    often split across multiple chunks — e.g. a short overview blurb

    ("2.4.3 Visitor Management: it defines the formal process...") plus a

    separate, longer detailed-procedure chunk elsewhere (section 4.2 with

    the actual entry/exit steps). If those land in DIFFERENT batches, the

    model only ever sees the short overview chunk in isolation and — quite

    reasonably, given what it was shown — reports "no details provided"

    for a section that the client document actually documents thoroughly

    just a few pages later. This was confirmed in a production report:

    "Client Evidence: Visitor Management (no details provided)" for a

    section the source document covers in ~15 numbered sub-points.
 
    Grouping same-section chunks together before batching means a

    section's full context (however many chunks it spans) travels into

    the same prompt call, so the model's assessment is based on

    everything actually available about that section, not an arbitrary

    fragment of it.

    """

    if not chunks:

        return [[]]

    # FIX (Issue #3 — non-deterministic finding counts run to run): Qdrant
    # similarity search and the reranker don't guarantee a stable order for
    # near-tied scores, so the SAME client_chunks can arrive here in a
    # different order on different runs, producing different batch
    # boundaries and therefore different findings each time. Sorting
    # deterministically by clause/section BEFORE grouping makes batch
    # structure identical across runs regardless of upstream ordering.
    #
    # FIX (numbering out of order — batches starting at "4.8.1" instead of
    # "1.1"): the very first version of this sort used plain STRING
    # comparison on the clause label. String sort is lexicographic, not
    # numeric — "10" sorts before "2" because "1" < "2" as characters, and
    # "4.8.1" can sort before "1.2" for the same reason once section
    # numbering gets into double digits. _clause_sort_key() below parses
    # each dot-separated segment as an integer where possible so "1.1" <
    # "1.2" < "2.3.1" < "4.8.1" < "10" < "11" sorts the way a human reads
    # clause numbers, not the way Python compares strings.
    chunks = sorted(

        chunks,

        key=lambda c: _clause_sort_key(

            c.get("metadata", {}).get("clause") or

            c.get("metadata", {}).get("section_title") or ""

        ),

    )
 
    def _section_key(chunk: dict) -> str:

        # FIX (Issue #1): group by TOP-LEVEL clause, same rule as
        # chunking/splitter.py's _top_level_clause(), so "4.7", "4.7.1",
        # "4.7.2" all land in the same batch instead of a sub-clause's
        # detail ending up two batches away from its own heading — which
        # was causing the model to see a bare heading with no body and
        # report Non-Compliant even though the detail exists elsewhere in
        # the document.

        meta = chunk.get("metadata", {})

        clause = meta.get("clause") or meta.get("section_title") or ""

        if not clause:

            return ""

        if clause.upper().startswith("A."):

            return clause.upper()

        parts = clause.split(".")

        if len(parts) >= 3:

            return ".".join(parts[:2])   # group 4.7.1 under "4.7"

        return clause
 
    groups: dict[str, list[dict]] = {}

    order: list[str] = []

    for chunk in chunks:

        key = _section_key(chunk)

        if key not in groups:

            groups[key] = []

            order.append(key)

        groups[key].append(chunk)
 
    batches: list[list[dict]] = []

    current: list[dict] = []

    for key in order:

        group = groups[key]

        # A single section bigger than one batch gets its own batch(es) —

        # never split a section's chunks across a batch boundary if we can

        # help it; only split when a single section alone exceeds batch_size.

        if len(current) + len(group) > batch_size and current:

            batches.append(current)

            current = []

        if len(group) > batch_size:

            if current:

                batches.append(current)

                current = []

            for i in range(0, len(group), batch_size):

                batches.append(group[i:i + batch_size])

        else:

            current.extend(group)
 
    if current:

        batches.append(current)
 
    return batches
 
 
def _iso_chunks_for_batch(

    batch: list[dict],

    static_iso_chunks: list[dict],

    scope: str,

    iso_source: str = "both",

    top_k: int = 12,

    min_score: float = 0.40,

    query: str = "",

) -> list[dict]:

    """

    Decide which ISO evidence a given batch of client chunks should see.
 
    iso_source controls which source(s) are consulted at all:

        "okf"       — OKF ontology only, secondary PDF store never queried

        "secondary" — secondary ISO PDF only, OKF never queried

        "both"      — both, evidence merged (default / original behaviour)
 
    scope != "full" (explicit clause or topic query): the interpretation

    step already scoped ISO retrieval tightly — use the same static

    iso_chunks for every batch, unchanged. (static_iso_chunks here already

    reflects iso_source, since run_audit() built it that way before

    batching.)
 
    scope == "full": DON'T reuse the same all-123-node dump for every

    batch (see _batch_chunks' docstring and okf_hybrid_search_for_batch's

    docstring for why — a clause that's always present regardless of

    relevance becomes a default the model leans on). Instead, run a

    targeted hybrid search seeded with this batch's own client chunk text,

    so each batch only sees ISO evidence plausibly relevant to what it's

    actually about. Which source(s) get re-queried here also respects

    iso_source — e.g. iso_source="secondary" means OKF is never touched,

    even per-batch.
 
    top_k tightened from 25 to 12, and a hard min_score floor (0.40 on the

    fused BM25+semantic 0-1 scale from search_hybrid) is applied on top of

    the count cap — a batch only ever sees ISO evidence it's actually

    close to; top_k just bounds how many good matches to keep, not how

    many mediocre ones to pad out to.

    """

    # FIX (Issues #3/#5 — "7.5 mapped to nearly everything" / "physical &
    # environmental security clauses missing entirely" on a TOPIC-scoped
    # audit): this used to return static_iso_chunks unchanged for any
    # scope other than "full", on the assumption that a topic/clause query
    # already retrieves a tightly-scoped ISO set up front. That assumption
    # doesn't hold once client_chunks span more than a handful of
    # sections: static_iso_chunks is ONE small top-N list retrieved ONCE
    # for the whole broad query text (e.g. "Physical and Environmental
    # Security"), and EVERY batch — visitor management, key management,
    # secure disposal, material movement, CCTV, all of it — was being
    # shown that exact same static list regardless of what that batch's
    # client content actually says. Whichever control's title happens to
    # most closely echo the broad query text (here, control 7.5 — its
    # heading is almost verbatim "protecting against physical and
    # environmental threats") then wins the static top-N for EVERY batch,
    # crowding out the specific controls (7.1 perimeters, 7.2 entry, 7.4
    # monitoring, 6.3 awareness, 7.10 storage media, etc.) that individual
    # sections should actually have been matched to — exactly the same
    # "one clause becomes the model's constant default" failure mode the
    # full-scope fix below was written to solve, just not gated on scope.
    #
    # There is no scope value where reusing one static pool across
    # semantically different batches is actually safe, so this now always
    # re-scopes per batch. static_iso_chunks is kept only as the final
    # fallback if a batch's own search comes back empty.

    meta_parts: list[str] = []

    excerpt_parts: list[str] = []

    EXCERPT_CHARS_PER_CHUNK = 200

    for c in batch:

        meta = c.get("metadata", {})

        clause_part  = meta.get("clause") or ""

        section_part = meta.get("section_title") or ""

        if clause_part:

            meta_parts.append(clause_part)

        if section_part:

            meta_parts.append(section_part)

        # A bare clause/section_title seed is frequently too thin to be a
        # useful search query on its own — many client sections carry an
        # empty or generic section_title (parser.py's detect_section_title
        # often returns "" when no Title element precedes a block). A
        # bounded excerpt of the chunk's own text gives the semantic half
        # of search_hybrid() real wording to match against, capped short
        # enough that it can't drown the clause/section signal the way an
        # earlier, unbounded version of this seed did.
        text = c.get("text", c.get("enriched_text", ""))

        if text:

            excerpt_parts.append(text[:EXCERPT_CHARS_PER_CHUNK])

    # This is the line that actually builds the search query from what was
    # assembled above — clause/section labels first (strongest signal),
    # then the bounded text excerpts. Without this, "query_text" below is
    # never defined at all, which is exactly what crashed:
    # UnboundLocalError: cannot access local variable 'query_text'.
    query_text = " ".join(meta_parts + excerpt_parts).strip()

    # IMPROVEMENT (Issue #1 — wrong ISO clause mapped to visitor management
    # and other physical security sections): the seed query so far is built
    # only from the client chunk's own metadata + a short text excerpt.
    # For broad physical-security topic audits the chunk text itself tends
    # to be policy-procedure prose ("All visitors shall be escorted...") —
    # semantically on-topic for physical controls, but phrased in first-
    # person/imperative language that doesn't overlap well with ISO's own
    # normative-requirement phrasing ("Physical security perimeters shall be
    # defined..."). The mismatch causes the semantic half of search_hybrid()
    # to drift toward unrelated clauses whose wording happens to match the
    # document's prose style better (e.g. 8.5 privileged access rights —
    # also uses imperative phrases about restricting/controlling access).
    #
    # Prepending the AUDIT QUERY itself to the batch seed pushes the search
    # firmly into the right ISO domain ("Physical and Environmental Security"
    # → 7.x/A.7.x controls) regardless of how the client prose is worded.
    # It's not a silver bullet but it meaningfully lifts the prior toward
    # correct physical controls and away from plausible-but-wrong ones.
    if query and query_text:
        query_text = query + " " + query_text
    elif query:
        query_text = query

    if not query_text:

        return static_iso_chunks
 
    okf_result: list[dict] = []

    if iso_source in ("okf", "both"):

        candidates = okf_hybrid_search_for_batch(query_text, top_k=top_k * 2)

        filtered = [

            c for c in candidates

            if c.get("rerank_score", c.get("retrieval_score", 0.0)) >= min_score

        ]

        # Never return zero — fall back to the best 3 even if none clear the

        # floor, so a genuinely relevant-but-oddly-worded section still gets

        # something rather than an empty ISO evidence block.

        okf_result = filtered[:top_k] if filtered else candidates[:3]
 
    secondary_result: list[dict] = []

    if iso_source in ("secondary", "both"):

        # When secondary is the ONLY source, give it the full top_k budget

        # instead of the half-share it gets in "both" mode.

        sec_top_k = top_k if iso_source == "secondary" else max(top_k // 2, 3)

        secondary_result = _secondary_iso_chunks(query_text, top_k=sec_top_k, iso_source=iso_source)
 
    result = okf_result + secondary_result

    if not result:

        return static_iso_chunks

    return result
 
 
def _build_document_index(client_chunks: list[dict], max_entries: int = 200) -> str:
    """
    Compact, deduplicated "clause — section title" list covering every
    distinct client section across ALL retrieved client_chunks. Passed as
    context to each batch's prompt so the model can recognise when a brief
    definition section is elaborated in detail elsewhere in the document
    (e.g. "2.4.3 Visitor Management: [one line]" vs "2.9 Visitor Management
    [detailed procedures]") and evaluate both together rather than judging
    the brief mention as if it were the full policy.
    """
    seen: set[str] = set()
    entries: list[str] = []
    for c in client_chunks or []:
        meta = c.get("metadata", {})
        clause = (meta.get("clause") or "").strip()
        title  = (meta.get("section_title") or "").strip()
        if not clause and not title:
            continue
        key = f"{clause}|{title}".lower()
        if key in seen:
            continue
        seen.add(key)
        label = f"{clause} — {title}" if clause and title else (clause or title)
        entries.append(label)
        if len(entries) >= max_entries:
            break
    return "\n".join(f"- {e}" for e in entries) if entries else ""


def _run_batched_inference(

    query: str,

    iso_chunks: list[dict],

    client_chunks: list[dict],

    clause_filter: str,

    models: list[str],

    scope: str = "",

    iso_source: str = "both",

    log_prefix: str = "",

) -> tuple[list[dict], set[str]]:

    """

    Build one prompt per client-chunk batch and run all configured models

    against each batch, pooling every batch's model_results into one flat

    list. See module docstring above for why batching is necessary.

    iso_source is forwarded to _iso_chunks_for_batch() so full-scope

    per-batch re-scoping respects the same OKF/secondary/both choice that

    was used to build the initial (pre-batching) iso_chunks.

    Returns:

        (model_results, iso_clause_ids_used) — the second element is the
        union of every clause/control ID that actually appeared as ISO
        evidence in ANY batch's prompt, across ALL sources (OKF and/or the
        secondary ISO/framework PDF). consensus/engine.py's
        validate_clause_ids_exist() uses this to recognise a legitimately
        cited clause even when it has no OKF ontology counterpart — e.g.
        when auditing purely against a secondary ISO 27002 PDF with
        iso_source="secondary", where OKF (ISO 27001:2022) isn't even the
        standard being used. Without this, clause validation only ever
        checked against OKF, so a real 27002 clause would get wrongly
        flagged "_invalid_clause_id".

    """

    batches = _batch_chunks(client_chunks)

    logger.info(
        f"{log_prefix}Batching {len(client_chunks)} client chunks into "
        f"{len(batches)} batch(es) of up to {AUDIT_BATCH_SIZE} — "
        f"{len(batches) * len(models)} total LLM call(s)"
    )

    # Build document-wide section index ONCE — passed to every batch so the
    # model knows the full section map even when a batch only sees a few chunks.
    document_index = _build_document_index(client_chunks)

    all_results: list[dict] = []
    iso_clause_ids_used: set[str] = set()

    for i, batch in enumerate(batches, start=1):

        batch_iso_chunks = _iso_chunks_for_batch(batch, iso_chunks, scope, iso_source, query=query)

        for c in batch_iso_chunks:
            cid = (c.get("metadata", {}).get("clause") or "").strip()
            if cid:
                iso_clause_ids_used.add(cid)

        logger.info(
            f"{log_prefix}Batch {i}/{len(batches)} — {len(batch)} client chunk(s), "
            f"{len(batch_iso_chunks)} ISO chunk(s)"
            + (" (re-scoped for this batch)" if scope == "full" else "")
        )

        prompt = build_prompt(
            query=query,
            iso_chunks=batch_iso_chunks,
            client_chunks=batch,
            clause_filter=clause_filter,
            document_index=document_index,
        )

        batch_results = run_parallel_inference(prompt=prompt, models=models)

        for r in batch_results:
            r["_batch_index"] = i

        all_results.extend(batch_results)

    return all_results, iso_clause_ids_used
 
 
def _correct_iso_evidence(findings: list[dict]) -> list[dict]:

    """

    Replace a finding's "iso_evidence" with the VERBATIM requirement text

    from the OKF ontology node matching its clause_id, whenever that node

    exists and has requirement text.

    WHY THIS EXISTS (Issue #6 — ISO evidence not matching the real standard):

    "iso_evidence" as produced by the LLM is whatever the model wrote —

    frequently a paraphrase, a cherry-picked fragment, or occasionally

    fabricated text that only loosely resembles the actual clause wording.

    The OKF ontology (okf/ontology.py, built from

    data/framework/iso27001_2022.json) holds the exact, ground-truth

    requirement text for every clause/control. There's no reason to trust

    a model's paraphrase over the source document it was supposed to be

    quoting — so once a finding's clause_id is known, its iso_evidence is

    overwritten with the real text straight from the ontology.

    Findings whose clause_id doesn't resolve to an ontology node (e.g. it

    came from the secondary ISO PDF store rather than OKF) are left

    untouched — their iso_evidence stays as whatever the retrieval/LLM

    pipeline produced for that source.

    """

    try:

        graph = get_ontology()

    except Exception:

        return findings
 
    corrected = 0

    for finding in findings:

        clause_id = (finding.get("clause_id") or "").strip()

        if not clause_id:

            continue

        node = graph.get_node(clause_id)

        if node and node.requirement_text:

            finding["iso_evidence"] = node.requirement_text

            finding["_iso_evidence_corrected"] = True

            corrected += 1
 
    if corrected:

        logger.info(f"ISO evidence corrected to OKF ground truth: {corrected} finding(s)")
 
    return findings


# ── Ingestion ──────────────────────────────────────────────────────────────────
 
@timed("auditlens.pipeline")

def ingest_iso_documents(iso_pdf_paths: list[str | Path] | None = None) -> dict:

    """

    Load + validate the ISO 27001:2022 OKF ontology graph.
 
    OKF replaces PDF parsing / chunking / embedding for ISO entirely: the

    knowledge base is the fixed, already-structured

    data/framework/iso27001_2022.json, loaded once into an in-memory

    ontology graph (okf/ontology.py) — no PDFs, no vectors, no Qdrant

    collection to build.
 
    iso_pdf_paths is accepted (and ignored, with a log line) purely for

    backward compatibility with existing call sites in main.py / ui/app.py

    that still pass ISO PDF paths — ISO no longer needs them.
 
    Returns:

        { "status": "loaded" | "failed", "chunk_count": int, "node_count": int }

        ("chunk_count" is kept as the return key the UI already reads;

         it is now the ontology node count, not an embedded-vector count.)

    """

    if iso_pdf_paths:

        logger.info(

            f"OKF is active for ISO — ignoring {len(iso_pdf_paths)} PDF path(s); "

            f"ISO now loads from the structured ontology JSON, not PDFs."

        )
 
    try:

        graph = get_ontology()

    except FileNotFoundError as e:

        logger.error(f"OKF ontology load failed: {e}")

        return {"status": "failed", "chunk_count": 0, "node_count": 0}
 
    node_count = len(graph.nodes)

    if node_count == 0:

        logger.error("OKF ontology loaded but contains zero nodes — check the JSON contents.")

        return {"status": "failed", "chunk_count": 0, "node_count": 0}
 
    logger.info(f"OKF ontology validated: {node_count} nodes ({graph.standard})")

    return {"status": "loaded", "chunk_count": node_count, "node_count": node_count}
 
 
@timed("auditlens.pipeline")

def ingest_iso_pdf_documents(iso_pdf_paths: list[str | Path]) -> dict:

    """

    Ingest an ADDITIONAL ISO/framework document supplied as a plain PDF —

    e.g. ISO 27002 guidance, ISO 27017, an internal control framework, or

    any other standard that doesn't exist as a pre-structured OKF JSON.
 
    This is entirely separate from OKF. OKF (data/framework/iso27001_2022.json)

    remains the primary, always-on ISO 27001:2022 source and is untouched by

    this function. This is a SECOND, OPTIONAL evidence source that gets

    layered alongside OKF's output at audit time — see _secondary_iso_chunks()

    in run_audit()/run_audit_per_model(). If you never call this, nothing

    changes: audits behave exactly as they did with OKF alone.
 
    Reuses the exact same parse → chunk → embed → Qdrant pipeline already

    proven out for client documents (ingestion/parser.py, chunking/splitter.py,

    vectorstore/store.py's ISOVectorStore) — that store has existed since

    before OKF replaced it for the primary ISO standard, and was simply

    unused since. No new infrastructure was needed.
 
    NOTE — full replace, not accumulate: calling this again REPLACES

    whatever secondary ISO PDF was previously ingested (same "wipe and

    rebuild" semantics as ISOVectorStore.build()). If you need multiple

    secondary frameworks available simultaneously, they'd need to be

    combined into one ingestion call (pass all PDF paths together) rather

    than ingested one at a time.
 
    Args:

        iso_pdf_paths: list of paths to the secondary ISO/framework PDF(s)
 
    Returns:

        { "status": "built" | "failed", "chunk_count": int }

    """

    logger.info(f"Ingesting {len(iso_pdf_paths)} secondary ISO/framework PDF(s)")
 
    all_records = []

    for path in iso_pdf_paths:

        records = parse_pdf(path, doc_type="iso")

        all_records.extend(records)

        logger.info(f"Parsed {len(records)} records from {Path(path).name}")
 
    chunks = chunk_documents(all_records)

    logger.info(f"Generated {len(chunks)} secondary ISO chunks")
 
    if not chunks:

        logger.error(

            "Secondary ISO ingestion halted: no chunks generated — check "

            "that the PDF(s) contain readable text."

        )

        return {"status": "failed", "chunk_count": 0}
 
    iso_store.build(chunks)  # full rebuild — see NOTE in docstring above
 
    return {"status": "built", "chunk_count": iso_store.count()}
 
 
# Matches a bare Annex-A-shaped clause number with NO "A." prefix — e.g.

# "7.5", "8.12", "5.1" — the exact numbering ISO/IEC 27002 uses natively for

# its own controls (5.x organizational, 6.x people, 7.x physical, 8.x

# technological). ISO/IEC 27001 Annex A references the SAME controls but

# WITH an "A." prefix (A.7.5, A.8.12, A.5.1) — that's the only difference;

# the numbers themselves are identical between the two standards.

_BARE_ANNEX_A_CLAUSE_RE = re.compile(r"^[5-8](?:\.\d{1,2}){1,2}$")
 
 
def _normalize_secondary_iso_clause(chunk: dict) -> dict:

    """

    Prefix a bare Annex-A-shaped clause number with "A." if the secondary

    ISO PDF's own parser output didn't include one.
 
    WHY THIS IS NEEDED: ingestion/parser.py's detect_clause() is a

    general-purpose regex — it correctly extracts whatever clause number is

    literally printed in the source PDF. When that source is the actual

    ISO/IEC 27002 document, the printed numbers ARE bare ("7.5 Protecting

    against physical and environmental threats" — no "A." anywhere in

    27002's own text, since 27002 has no "Annex A" of its own). The

    downstream ontology (built from the ISO 27001 Annex A JSON) only

    recognizes these same controls WITH the "A." prefix. Without this

    normalization, every single clause detected in the secondary ISO PDF

    fails validate_clause_ids_exist() in consensus/engine.py and gets

    flagged "[INVALID CLAUSE]" — even though the content is completely

    real and correct, just numbered the way its own source document

    numbers it. Confirmed directly against a production report: a chunk

    whose text was the verbatim, correct content of Annex A control A.7.5

    was retrieved and shown to the model labeled only "Clause 7.5",

    producing exactly this false-positive flood.
 
    WHY THIS IS SAFE HERE SPECIFICALLY (and would NOT be safe to do

    globally in parser.py): everything in the secondary ISO PDF store is,

    by definition of what this ingestion path is for, ISO 27002/Annex-A

    equivalent control content — never a client document, and never one of

    ISO 27001's own normative clauses (4.x context, 5.1-5.3 leadership,

    6.1-6.3 planning, 7.1-7.5 support, 8.1-8.3 operation, 9.x performance

    evaluation, 10.x improvement — several of which numerically COLLIDE

    with Annex A's 5.x-8.x range, which is exactly why this fix is scoped

    to only this one retrieval path instead of applied as a blanket rule).

    Client document section numbers are never touched by this function.

    """

    meta = chunk.get("metadata", {})

    clause = (meta.get("clause") or "").strip()
 
    if clause and _BARE_ANNEX_A_CLAUSE_RE.match(clause):

        normalized = f"A.{clause}"

        meta["clause"] = normalized

        chunk["metadata"] = meta

        # Also fix the header baked into enriched_text (what the model

        # actually reads in the prompt) — the metadata alone isn't enough

        # since prompts/builder.py prints "Clause {clause}" straight from

        # this same field, but enriched_text was already assembled with

        # the old (bare) value by the time this function runs.

        if chunk.get("enriched_text"):

            chunk["enriched_text"] = chunk["enriched_text"].replace(

                f"Clause: {clause}", f"Clause: {normalized}"

            )

    return chunk
 
 
def _secondary_iso_chunks(
    query: str,
    top_k: int = SECONDARY_ISO_TOP_K,
    iso_source: str = "both",
) -> list[dict]:

    """

    Retrieve evidence from the secondary/optional ISO PDF store, if one has

    been ingested via ingest_iso_pdf_documents(). Uses the exact same

    hybrid-retrieval + reranking path as client documents.
 
    Returns [] (not an error) when no secondary ISO PDF has been ingested —

    this keeps run_audit()/run_audit_per_model() working unchanged for

    everyone who only uses OKF, which remains the primary/default ISO

    source. This function only ever ADDS to what OKF already returns; it

    never replaces or competes with it.

    FIX: _normalize_secondary_iso_clause() (bare "7.5" -> "A.7.5") now only
    runs when iso_source == "both" — i.e. OKF is ALSO active for this
    audit and the "A." prefix is needed so clause IDs line up with OKF's
    own Annex-A-prefixed node IDs. When iso_source == "secondary" (OKF not
    in use at all — the actual setup for anyone auditing purely against a
    standalone document like ISO 27002), there is nothing to reconcile
    against, so this rewrite was purely making the dashboard show a
    citation form ("A.7.5") that never appears anywhere in the source PDF
    ("7.5"), for no benefit. Skipping it here means clause numbers shown
    to the user always match the document they're actually reading.

    """

    if not iso_store.is_built():

        return []
 
    try:

        loaded_iso_pdf = iso_store.load()

    except Exception as e:

        logger.warning(f"Secondary ISO store failed to load, skipping: {e}")

        return []
 
    candidates = hybrid_retrieve(query, loaded_iso_pdf, top_k=top_k * 2)

    chunks = rerank(query, candidates, top_n=top_k)

    if iso_source == "both":

        chunks = [_normalize_secondary_iso_clause(c) for c in chunks]

    logger.info(f"Secondary ISO PDF retrieval: {len(chunks)} chunks for query={query!r}")

    return chunks
 
 
@timed("auditlens.pipeline")

def ingest_client_documents(client_pdf_paths: list[str | Path]) -> dict:

    """

    Append new chunks to the client vector store from uploaded client policy PDFs.

    Does not wipe existing data — ensures continuity of embeddings.
 
    Args:

        client_pdf_paths: list of paths to client policy PDF files
 
    Returns:

        { "status": "built", "chunk_count": int }

    """

    logger.info(f"Ingesting {len(client_pdf_paths)} client PDFs")
 
    all_records = []

    for path in client_pdf_paths:

        records = parse_pdf(path, doc_type="client")

        all_records.extend(records)

        logger.info(f"Parsed {len(records)} records from {Path(path).name}")
 
    chunks = chunk_documents(all_records)

    logger.info(f"Generated {len(chunks)} client chunks")

     ##most recent edit 11:45 19.06.2026

    if not chunks:

        logger.error("Ingestion halted: No chunks were generated! Check if the PDFs contain readable text.")

        return {"status": "failed", "chunk_count": 0}

    #ends here

    client_store.rebuild(chunks)
 
    return {"status": "built", "chunk_count": client_store.count()}
 
 
# ── Audit pipeline ─────────────────────────────────────────────────────────────
 
@timed("auditlens.pipeline")

def run_audit(

    query: str,

    clause_filter: str = "",

    models: list[str] | None = None,

    export: bool = True,

    iso_source: str = "both",

) -> dict:

    """

    Run a full compliance audit for a given query.
 
    Args:

        query         : audit topic or clause (e.g. "Privacy Access Control" or "9.1")

        clause_filter : optional specific clause to focus on (e.g. "A.8.1")

        models        : list of Ollama model names (defaults to config)

        export        : whether to write Excel/Word/JSON reports to disk

        iso_source    : which ISO evidence source(s) to use —

                        "okf"       — OKF ontology only (ISO 27001:2022),

                                      secondary PDF store never queried

                        "secondary" — secondary ISO/framework PDF only

                                      (see ingest_iso_pdf_documents()),

                                      OKF never queried

                        "both"      — both sources, evidence merged (default)
 
    Returns:

        {

            "findings":        list of scored+validated finding dicts,

            "summary":         audit summary dict,

            "model_results":   raw model outputs,

            "report_paths":    dict of generated file paths (if export=True),

        }

    """

    if models is None:

        models = OLLAMA_MODELS
 
    if iso_source not in ("okf", "secondary", "both"):

        logger.warning(f"Unknown iso_source={iso_source!r}, defaulting to 'both'")

        iso_source = "both"
 
    # ── Step 1: Load client vector store ─────────────────────────────────────

    # ISO no longer needs a vector store — OKF loads the ontology graph

    # directly (get_ontology() is a lazy, cached singleton).

    logger.info("Loading client vector store")

    loaded_client = client_store.load()
 
    if loaded_client is None:

        raise RuntimeError(

            "Client store not built. Call ingest_client_documents() first."

        )
 
    # ── Step 2: Interpret the query into scope/clauses/topics + budgets ─────

    logger.info(f"Interpreting query: {query}")

    interpretation = interpret_query(query, clause_filter=clause_filter)
 
    # ── Step 3a: ISO retrieval — OKF and/or secondary PDF, per iso_source ────

    iso_chunks: list[dict] = []
 
    if iso_source in ("okf", "both"):

        logger.info(f"OKF ISO retrieval — scope={interpretation['scope']}")

        iso_chunks = okf_retrieve_for_audit(interpretation, top_n=OKF_TOP_K)

    else:

        logger.info("iso_source='secondary' — skipping OKF retrieval entirely")
 
    # ── Step 3a-2: Secondary ISO/framework PDF ────────────────────────────────

    # Queried whenever iso_source is "secondary" or "both". When "secondary"

    # is exclusive, this is the ONLY ISO evidence source for the audit — OKF

    # is never called above, so there's nothing to merge with here, just a

    # straight assignment. When "both", it's appended alongside OKF's output.

    if iso_source in ("secondary", "both"):

        secondary_chunks = _secondary_iso_chunks(query, iso_source=iso_source)

        if not secondary_chunks:

            logger.warning(

                "iso_source requested secondary ISO PDF evidence but none was "

                "found — has ingest_iso_pdf_documents() been run? iso_chunks "

                "may be empty or OKF-only for this audit."

            )

        elif iso_source == "secondary":

            logger.info(f"Using {len(secondary_chunks)} secondary ISO PDF chunks (OKF excluded)")

            iso_chunks = secondary_chunks

        else:

            logger.info(f"Adding {len(secondary_chunks)} secondary ISO PDF chunks to OKF output")

            iso_chunks = iso_chunks + secondary_chunks
 
    # ── Step 3b: Client retrieval ────────────────────────────────────────────
    # FIX (Issues #1/#2/#3 on a TOPIC-scoped audit — "only the table gets
    # mapped", detailed procedure sections (2.9.x) ignored in favor of a
    # brief definition blurb (2.4.x), evidence for one client_section
    # showing up attached to a completely different client_section):
    # this used to only bypass ranking for scope == "full", leaving
    # targeted/topic queries still going through hybrid_retrieve() +
    # rerank() with a small top-N cutoff. On a real client document that
    # cutoff was repeatedly won by the WRONG content: an SOA/Statement-of-
    # Applicability table's rows are short, single-line, and — because
    # they're literally a topic INDEX ("Visitor Management", "Access
    # Control", "Secure Disposal"...) — extremely keyword-dense relative
    # to their length. A detailed multi-paragraph procedure section is
    # longer, uses full sentences, and is naturally less keyword-dense
    # per character even though it's far better evidence. Both the
    # cross-encoder and the keyword-overlap signal in reranker.py score
    # short label-like text competitively against long procedural text
    # for exactly this reason, so table rows and one-line summary
    # sections were winning the retrieval_k/reranker_n cutoff and
    # crowding out the actual detailed sections the audit needed —
    # which also explains findings whose client_section and
    # client_evidence didn't match: with unrelated chunks packed into
    # the same batch under a tight cutoff, a multi-finding JSON response
    # has more chances to cross-attach the wrong evidence to the wrong
    # label.
    #
    # Client documents are batched through _run_batched_inference()
    # regardless of how many chunks there are — batching already handles
    # scale, so there is no scope where dropping/ranking client content
    # is actually necessary. Client-side retrieval now ALWAYS pulls every
    # ingested chunk directly, for every scope, not just "full".
    # hybrid_retrieve()/rerank() are left intact and still used
    # elsewhere (secondary ISO PDF retrieval) where ranking a smaller,
    # genuinely query-relevant pool is still the right operation.
    logger.info(f"Client retrieval for '{interpretation['scope']}' scope — pulling all ingested client chunks (no ranking/filtering)")

    client_chunks = _all_client_chunks(loaded_client)
 
    # ── Step 4-5: Batched prompt construction + multi-LLM inference ─────────

    # See _run_batched_inference()'s docstring above — one prompt/completion

    # per batch of client chunks, so no single call is asked to emit more

    # findings than its output-token budget allows.

    logger.info(f"Running inference on {len(models)} models across batched client chunks")

    model_results, iso_clause_ids_used = _run_batched_inference(

        query=query,

        iso_chunks=iso_chunks,

        client_chunks=client_chunks,

        clause_filter=clause_filter,

        models=models,

        scope=interpretation["scope"],

        iso_source=iso_source,

    )
 
    # ── Step 6: Consensus merging ────────────────────────────────────────────

    logger.info("Merging model outputs")

    # known_clause_ids lets validate_clause_ids_exist() recognise legitimate
    # non-OKF clause citations (e.g. from a secondary ISO 27002 PDF) instead
    # of only trusting the OKF ontology as the sole source of truth.
    merged_findings = combine_model_results(model_results, known_clause_ids=iso_clause_ids_used)
 
    # Detect fields that look cut off mid-string (e.g. LLM_NUM_PREDICT ran

    # out before a finding finished) so they surface as "_possibly_truncated"

    # instead of silently shipping partial evidence text. See helpers.py.

    merged_findings = flag_truncated_findings(merged_findings)

    # Overwrite iso_evidence with verbatim OKF ground-truth requirement
    # text wherever the finding's clause_id resolves to an ontology node.
    merged_findings = _correct_iso_evidence(merged_findings)
    merged_findings = reconcile_client_section_with_evidence(merged_findings, client_chunks)
 
    if not merged_findings:

        logger.warning("No findings produced — check model connectivity")

        return {

            "findings":      [],

            "summary":       compute_audit_score([]),

            "model_results": model_results,

            "report_paths":  {},

        }
 
    # ── Step 7: Hallucination guard ──────────────────────────────────────────

    logger.info("Running hallucination guard")

    validated_findings = run_hallucination_guard(

        findings=merged_findings,

        iso_chunks=iso_chunks,

        client_chunks=client_chunks,

    )
 
    # ── Step 8: Confidence scoring ───────────────────────────────────────────

    logger.info("Scoring confidence")

    scored_findings = score_findings(validated_findings)
    scored_findings = apply_status_confidence_guard(scored_findings)

    audit_summary   = compute_audit_score(scored_findings)
 
    logger.info(

        f"Audit complete: {len(scored_findings)} findings, "

        f"score={audit_summary['overall_score']:.1f}/100"

    )
 
    # ── Step 9: Export reports ───────────────────────────────────────────────

    report_paths = {}

    if export:

        logger.info("Exporting reports")

        report_paths["excel"] = str(export_excel(scored_findings, audit_summary, query))

        report_paths["word"]  = str(export_word(scored_findings, audit_summary, query))

        report_paths["json"]  = str(export_json(scored_findings, audit_summary, query, model_results))
 
    return {

        "findings":      scored_findings,

        "summary":       audit_summary,

        "model_results": model_results,

        "report_paths":  report_paths,

    }
 
# ── Per-model audit pipeline (NO MERGE) ───────────────────────────────────────
 
@timed("auditlens.pipeline")

def run_audit_per_model(

    query: str,

    clause_filter: str = "",

    models: list[str] | None = None,

    export: bool = True,

    iso_source: str = "both",

) -> dict:

    """

    Run the full audit pipeline but skip consensus merging.
 
    Instead of returning one merged finding per clause, returns ALL findings

    from ALL models so the dashboard can show each model's output separately.
 
    Each finding is tagged with:

        _source_model : name of the model that produced it  (e.g. "qwen2.5:14b")

        _model_index  : int index for colour-coding in the UI
 
    Steps 1-5 are identical to run_audit(), including iso_source — see its

    docstring for the "okf" / "secondary" / "both" options.

    Step 6 uses collect_all_model_findings() instead of combine_model_results().

    Steps 7-9 (hallucination guard, confidence scoring, export) run on ALL findings.
 
    Returns:

        {

            "findings"     : flat list of all per-model findings (scored + validated),

            "summary"      : audit summary computed across all findings,

            "model_results": raw model outputs,

            "report_paths" : dict of generated file paths (if export=True),

        }

    """

    if models is None:

        models = OLLAMA_MODELS
 
    if iso_source not in ("okf", "secondary", "both"):

        logger.warning(f"[per-model] Unknown iso_source={iso_source!r}, defaulting to 'both'")

        iso_source = "both"
 
    # ── Step 1: Load client vector store ─────────────────────────────────────

    # ISO no longer needs a vector store — OKF loads the ontology graph directly.

    logger.info("[per-model] Loading client vector store")

    loaded_client = client_store.load()
 
    if loaded_client is None:

        raise RuntimeError("Client store not built. Call ingest_client_documents() first.")
 
    # ── Step 2: Interpret the query into scope/clauses/topics + budgets ─────

    logger.info(f"[per-model] Interpreting query: {query}")

    interpretation = interpret_query(query, clause_filter=clause_filter)
 
    # ── Step 3a: ISO retrieval — OKF and/or secondary PDF, per iso_source ────

    iso_chunks: list[dict] = []
 
    if iso_source in ("okf", "both"):

        logger.info(f"[per-model] OKF ISO retrieval — scope={interpretation['scope']}")

        iso_chunks = okf_retrieve_for_audit(interpretation, top_n=OKF_TOP_K)

    else:

        logger.info("[per-model] iso_source='secondary' — skipping OKF retrieval entirely")
 
    # ── Step 3a-2: Secondary ISO/framework PDF ────────────────────────────────

    if iso_source in ("secondary", "both"):

        secondary_chunks = _secondary_iso_chunks(query, iso_source=iso_source)

        if not secondary_chunks:

            logger.warning(

                "[per-model] iso_source requested secondary ISO PDF evidence but "

                "none was found — has ingest_iso_pdf_documents() been run?"

            )

        elif iso_source == "secondary":

            logger.info(f"[per-model] Using {len(secondary_chunks)} secondary ISO PDF chunks (OKF excluded)")

            iso_chunks = secondary_chunks

        else:

            logger.info(f"[per-model] Adding {len(secondary_chunks)} secondary ISO PDF chunks to OKF output")

            iso_chunks = iso_chunks + secondary_chunks
 
    # ── Step 3b: Client retrieval ────────────────────────────────────────────
    # Same fix as run_audit() above — client-side retrieval always pulls
    # every ingested chunk directly, for every scope, not just "full". See
    # the detailed comment in run_audit() for why ranking/filtering client
    # content was causing table rows and brief summary text to crowd out
    # detailed procedure sections regardless of scope.
    logger.info(f"[per-model] Client retrieval for '{interpretation['scope']}' scope — pulling all ingested client chunks (no ranking/filtering)")

    client_chunks = _all_client_chunks(loaded_client)
 
    # ── Step 4-5: Batched prompt construction + multi-LLM inference ─────────

    logger.info(f"[per-model] Running inference on {len(models)} models across batched client chunks")

    model_results, iso_clause_ids_used = _run_batched_inference(

        query=query,

        iso_chunks=iso_chunks,

        client_chunks=client_chunks,

        clause_filter=clause_filter,

        models=models,

        scope=interpretation["scope"],

        iso_source=iso_source,

        log_prefix="[per-model] ",

    )
 
    # ── Step 6: Collect ALL findings — no merging ────────────────────────────

    logger.info("[per-model] Collecting all findings (no merge)")

    all_findings = collect_all_model_findings(model_results, known_clause_ids=iso_clause_ids_used)
 
    # Same truncation detection as run_audit() — see helpers.py.

    all_findings = flag_truncated_findings(all_findings)

    # Overwrite iso_evidence with verbatim OKF ground-truth requirement
    # text wherever the finding's clause_id resolves to an ontology node.
    all_findings = _correct_iso_evidence(all_findings)
    all_findings = reconcile_client_section_with_evidence(all_findings, client_chunks)
 
    if not all_findings:

        logger.warning("[per-model] No findings produced — check model connectivity")

        return {

            "findings":      [],

            "summary":       compute_audit_score([]),

            "model_results": model_results,

            "report_paths":  {},

        }
 
    # ── Step 7: Hallucination guard (runs on every finding) ─────────────────

    logger.info(f"[per-model] Running hallucination guard on {len(all_findings)} findings")

    validated_findings = run_hallucination_guard(

        findings=all_findings,

        iso_chunks=iso_chunks,

        client_chunks=client_chunks,

    )
 
    # ── Step 8: Confidence scoring ───────────────────────────────────────────

    logger.info("[per-model] Scoring confidence")

    scored_findings = score_findings(validated_findings)
    scored_findings = apply_status_confidence_guard(scored_findings)

    audit_summary   = compute_audit_score(scored_findings)
 
    logger.info(

        f"[per-model] Complete: {len(scored_findings)} findings across "

        f"{len([r for r in model_results if not r.get('error')])} models, "

        f"score={audit_summary['overall_score']:.1f}/100"

    )
 
    # ── Step 9: Export reports ───────────────────────────────────────────────

    report_paths = {}

    if export:

        logger.info("[per-model] Exporting reports")

        report_paths["excel"] = str(export_excel(scored_findings, audit_summary, query))

        report_paths["word"]  = str(export_word(scored_findings, audit_summary, query))

        report_paths["json"]  = str(export_json(scored_findings, audit_summary, query, model_results))
 
    return {

        "findings":      scored_findings,

        "summary":       audit_summary,

        "model_results": model_results,

        "report_paths":  report_paths,

    }
 