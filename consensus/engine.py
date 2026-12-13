from __future__ import annotations

import re

from okf.ontology import get_ontology
from config.settings import NGRAM_MATCH_THRESHOLD
from utils.helpers import get_logger, deduplicate_texts, ngram_overlap

logger = get_logger("auditlens.consensus")

# Bare Annex-A-shaped clause number with no "A." prefix — e.g. "7.5", "8.1".
# ISO 27002 prints its own control numbers this way (it has no "Annex A" of
# its own), so a model reading 27002 text will often copy the bare number
# straight into clause_id/iso_clauses even when the retrieval-side text was
# already normalized to "A.7.5". See validate_clause_ids_exist().
_BARE_ANNEX_A_RE = re.compile(r"^\d{1,2}\.\d{1,2}(?:\.\d{1,2})?$")

STATUS_RANK: dict[str, int] = {
    "non-compliant": 3,
    "partial":       2,
    "compliant":     1,
}

PRIORITY_RANK: dict[str, int] = {
    "critical": 4,
    "high":     3,
    "medium":   2,
    "low":      1,
}


def _merge_status(values: list[str]) -> str:
    ranked = [STATUS_RANK.get(v.lower().strip(), 0) for v in values if v]
    if not ranked:
        return "non-compliant"
    worst = max(ranked)
    return next((s for s, r in STATUS_RANK.items() if r == worst), "non-compliant")


def _merge_priority(values: list[str]) -> str:
    ranked = [PRIORITY_RANK.get(v.lower().strip(), 0) for v in values if v]
    if not ranked:
        return "high"
    worst = max(ranked)
    return next((p for p, r in PRIORITY_RANK.items() if r == worst), "high")


def _to_days(value) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    nums = re.findall(r"\d+", str(value))
    return int(nums[0]) if nums else 90


def _merge_timeline(values: list) -> int:
    days = [_to_days(v) for v in values if v is not None]
    return min(days) if days else 90


def _merge_text(values: list[str]) -> str:
    clean = [v for v in values if v and str(v).strip()]
    unique = deduplicate_texts([str(v) for v in clean])
    return " | ".join(unique)


def _merge_confidence(values: list) -> float:
    floats = []
    for v in values:
        try:
            floats.append(float(v))
        except (TypeError, ValueError):
            pass
    return round(sum(floats) / len(floats), 3) if floats else 0.5


def _normalize_section(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "")).strip().lower()


# Matches the same clause-ID shapes the model is asked to use for clause_id /
# iso_clauses (e.g. "A.8.1", "9.1", "6.1.2"). Used to catch the model
# mistakenly copying an ISO clause ID into client_section — see
# _sanitize_client_section() below.
_ISO_CLAUSE_SHAPE_RE = re.compile(
    r"^(?:A\.\d{1,2}(?:\.\d{1,2})?|\d{1,2}(?:\.\d{1,2}){0,2})$",
    re.IGNORECASE,
)


def _sanitize_client_section(finding: dict) -> dict:
    """
    Guard against the model writing an ISO clause ID (e.g. "A.7.1", "9.1")
    into the client_section field instead of an actual client-document
    section reference. If left uncorrected, this causes combine_model_results
    to group unrelated client sections together under the same (clause_id,
    client_section) key — every real section that happened to get mislabeled
    with the same clause ID collapses into one merged row with a wall of
    unrelated "|"-joined gap/recommendation text (see prompts/builder.py's
    CLIENT_SECTION FIELD rule, which asks the model not to do this — this is
    the fallback for when it does anyway).

    A client_section is only flagged when it EXACTLY matches an ISO-clause
    shape AND equals the finding's own clause_id — a real client document
    section number that merely looks numeric (e.g. "2.11", "4.7") is left
    untouched; only the "copied the clause_id verbatim" failure mode is
    caught.
    """
    section = (finding.get("client_section") or "").strip()

    # Strip a leaked "CLIENT-SECTION: " label prefix. This exact string is
    # the internal header format prompts/builder.py prints above each
    # client evidence excerpt (format_evidence_block's "CLIENT-SECTION: X"),
    # meant to help the model FIND where a section starts — not something it
    # should copy verbatim into its own output. When it does anyway (seen in
    # production dashboards showing "CLIENT-SECTION: 4.3.7" as the section
    # value), strip the label and keep just the real identifier that follows.
    if section.upper().startswith("CLIENT-SECTION:"):
        section = section.split(":", 1)[1].strip()
        finding["client_section"] = section
        finding["_client_section_label_stripped"] = True

    clause_id = (finding.get("clause_id") or "").strip()

    if section and clause_id and _ISO_CLAUSE_SHAPE_RE.match(section) and \
            section.upper() == clause_id.upper():
        finding["_client_section_suspect"] = True
        finding["_client_section_raw"] = section
        finding["client_section"] = ""   # falls back to clause_id-only grouping below
        logger.warning(
            f"Finding for clause {clause_id}: client_section was the clause "
            f"ID itself — cleared and flagged for review"
        )
    return finding


def _union_lists(findings: list[dict], key: str) -> list[str]:
    """Union a list-valued field (e.g. iso_clauses) across findings being
    merged, preserving first-seen order and dropping duplicates/empties."""
    seen: set[str] = set()
    result: list[str] = []
    for f in findings:
        for item in (f.get(key) or []):
            if item and item not in seen:
                seen.add(item)
                result.append(item)
    return result


def merge_clause_findings(findings: list[dict]) -> dict:
    if not findings:
        return {}
    if len(findings) == 1:
        f = dict(findings[0])
        f.setdefault("client_section", f.get("client_section", ""))
        # Ensure iso_clauses is always a list, even for a single-finding group.
        f["iso_clauses"] = list(f.get("iso_clauses") or [])
        return f

    statuses   = [f.get("status", "")    for f in findings]
    priorities = [f.get("priority", "")  for f in findings]
    timelines  = [f.get("timeline", 90)  for f in findings]
    confs      = [f.get("confidence", 0) for f in findings]

    iso_evs   = [f.get("iso_evidence", "")    for f in findings]
    cli_evs   = [f.get("client_evidence", "") for f in findings]
    gaps      = [f.get("gap", "")             for f in findings]
    recs      = [f.get("recommendation", "")  for f in findings]

    merged_status = _merge_status(statuses)

    worst_rank = STATUS_RANK.get(merged_status, 0)
    most_severe_finding = next(
        (f for f in findings
         if STATUS_RANK.get(f.get("status", "").lower(), 0) == worst_rank),
        findings[0],
    )

    # Prefer a real (non-empty) client_section over "" — all findings being
    # merged here already share the SAME (clause_id, normalized client_section)
    # group key, so this is just picking whichever original casing/spacing to
    # display, not merging different sections together.
    client_section = next((f.get("client_section", "") for f in findings if f.get("client_section")), "")

    return {
        "clause_id":       findings[0].get("clause_id", ""),
        "iso_clauses":     _union_lists(findings, "iso_clauses"),
        "client_section":  client_section,
        "status":          merged_status,
        "confidence":      _merge_confidence(confs),
        "iso_evidence":    _merge_text(iso_evs),
        "client_evidence": _merge_text(cli_evs),
        "gap":             _merge_text(gaps),
        "recommendation":  _merge_text(recs),
        "priority":        _merge_priority(priorities),
        "timeline":        _merge_timeline(timelines),
        "citation_text":   most_severe_finding.get("citation_text", ""),
        "citation_page":   most_severe_finding.get("citation_page", ""),
    }


def _specificity(clause: str) -> int:
    """More dot-separated segments = more specific. '5' -> 0, '5.1' -> 1,
    'A.5.1.2' -> 2 (the leading 'A.' doesn't count as a specificity level,
    just a family marker)."""
    return (clause or "").count(".")


def reconcile_primary_clause_specificity(findings: list[dict]) -> list[dict]:
    """
    Ensure "clause_id" (the PRIMARY field the UI displays) is always at
    least as specific as the most specific matching entry already present
    in "iso_clauses" (the fuller list, currently only surfaced in Excel/
    Word exports).

    WHY THIS EXISTS: a finding's clause_id and iso_clauses are populated
    independently by the model's own JSON output — nothing previously
    guaranteed they'd agree on specificity. In practice the model
    sometimes puts a coarse top-level clause ("5") in clause_id while the
    more specific, more informative entry it actually cited evidence for
    ("5.1") only ended up in iso_clauses. Since the UI reads clause_id
    directly, the dashboard displayed the vague "5" while the Excel
    export (which lists the full iso_clauses set) showed the correct
    specific "5.1" sitting right there. This reconciles the two: whenever
    iso_clauses contains an entry that is a genuine child of clause_id
    (i.e. starts with "clause_id." — same family, more specific), promote
    the MOST specific such child to be the new clause_id. If clause_id is
    already the most specific entry, or no child entry exists, nothing
    changes.
    """
    promoted = 0
    for f in findings:
        clause_id = (f.get("clause_id") or "").strip()
        iso_clauses = f.get("iso_clauses") or []
        if not clause_id or not iso_clauses:
            continue

        candidates = [
            c for c in iso_clauses
            if c and c != clause_id and c.startswith(f"{clause_id}.")
        ]
        if not candidates:
            continue

        best = max(candidates, key=lambda c: (_specificity(c), -len(c)))
        if _specificity(best) > _specificity(clause_id):
            f["_clause_id_pre_specificity_fix"] = clause_id
            f["clause_id"] = best
            promoted += 1

    if promoted:
        logger.info(
            f"Clause specificity reconciliation: promoted {promoted} finding(s) "
            f"from a coarse clause_id to the most specific matching entry in "
            f"iso_clauses"
        )

    return findings


def combine_model_results(model_results: list[dict], known_clause_ids: set[str] | None = None) -> list[dict]:
    all_findings: list[dict] = []
    for result in model_results:
        if result.get("error") or not result.get("findings"):
            continue
        for finding in result["findings"]:
            if isinstance(finding, dict) and finding.get("clause_id"):
                finding["_source_model"] = result["model"]
                _sanitize_client_section(finding)
                all_findings.append(finding)

    if not all_findings:
        logger.warning("No valid findings from any model")
        return []

    # FIX (Issue #3 — finding count varying run to run): ThreadPoolExecutor's
    # as_completed() (llm/orchestrator.py) returns model results in whatever
    # order each model happens to finish, which is not the same from run to
    # run. That affects tie-breaking below (most_severe_finding selection,
    # text-merge ordering in merge_clause_findings) in a way that's
    # reproducible only if the input order is reproducible. Sorting here
    # gives every run the exact same input order regardless of arrival
    # order, so the same finding always "wins" any tie-break.
    all_findings = sorted(
        all_findings,
        key=lambda f: (
            f.get("clause_id", ""),
            f.get("client_section", ""),
            f.get("_source_model", ""),
        ),
    )

    # FIX: previously grouped by clause_id ALONE. Since the prompt (see
    # prompts/builder.py) asks each model for one finding PER CLIENT SECTION,
    # mapped against every relevant ISO clause it touches, it's completely
    # normal for many different client sections to all cite the same clause
    # (e.g. a dozen sections all touching A.8.1). Grouping by clause_id only
    # silently collapsed all of those genuinely distinct section-level
    # assessments into a single row — e.g. 12 real per-model findings could
    # merge down to 4 consensus rows even with no actual model disagreement,
    # and the merged row's gap/recommendation became a wall of unrelated
    # "|"-joined text from every section that happened to share that clause.
    #
    # Grouping by (clause_id, normalized client_section) instead still merges
    # what SHOULD be merged — two models both assessing the same section
    # against the same clause — while keeping distinct sections as distinct
    # rows. Findings with no client_section (empty string) fall back to
    # grouping by clause_id alone, same as before.
    clause_groups: dict[tuple[str, str], list[dict]] = {}
    for finding in all_findings:
        clause_id = finding.get("clause_id", "unknown").strip()
        section_key = _normalize_section(finding.get("client_section", ""))
        group_key = (clause_id, section_key)
        clause_groups.setdefault(group_key, []).append(finding)

    merged: list[dict] = []
    for group_key, group in clause_groups.items():
        merged_finding = merge_clause_findings(group)
        merged_finding["_model_count"] = len(group)
        merged.append(merged_finding)

    merged.sort(
        key=lambda f: PRIORITY_RANK.get(f.get("priority", "low").lower(), 0),
        reverse=True,
    )

    merged = filter_title_findings(merged)
    merged = filter_document_control_findings(merged)
    merged = flag_duplicate_gaps(merged)
    merged = validate_clause_relevance(merged)
    merged = validate_clause_ids_exist(merged, known_clause_ids=known_clause_ids)
    merged = reconcile_primary_clause_specificity(merged)
    merged = reconcile_clause_id_with_evidence(merged)
    merged = flag_overused_clauses(merged)
    merged = filter_soa_row_findings(merged)
    merged = cap_findings_per_client_section(merged)

    logger.info(
        f"Consensus: {len(all_findings)} raw findings from "
        f"{len([r for r in model_results if not r.get('error')])} models "
        f"→ {len(merged)} merged findings (post-filtering)"
    )
    return merged


def collect_all_model_findings(model_results: list[dict], known_clause_ids: set[str] | None = None) -> list[dict]:
    all_findings: list[dict] = []
    successful_models = [r for r in model_results if not r.get("error") and r.get("findings")]

    # Stable per-model colour index keyed by MODEL NAME, not by position in
    # successful_models. With batched inference (api/pipeline.py splits large
    # client-chunk sets across multiple LLM calls) the same model can appear
    # in several result dicts — one per batch — so a positional index would
    # assign a different _model_index (and therefore a different dashboard
    # colour) to the same model's findings depending on which batch produced
    # them.
    model_name_to_index: dict[str, int] = {}
    for result in successful_models:
        name = result["model"]
        if name not in model_name_to_index:
            model_name_to_index[name] = len(model_name_to_index)

    for result in successful_models:
        model_name = result["model"]
        model_idx  = model_name_to_index[model_name]
        model_findings = []

        for finding in result["findings"]:
            if not isinstance(finding, dict) or not finding.get("clause_id"):
                continue
            f = dict(finding)
            f["_source_model"] = model_name
            f["_model_index"]  = model_idx
            _sanitize_client_section(f)
            model_findings.append(f)

        model_findings.sort(
            key=lambda f: PRIORITY_RANK.get(f.get("priority", "low").lower(), 0),
            reverse=True,
        )
        all_findings.extend(model_findings)

    # Batching means findings from the same model arrive in several
    # per-batch chunks appended in sequence — re-sort once globally so the
    # dashboard still shows highest priority first across ALL batches, not
    # just within each batch.
    all_findings.sort(
        key=lambda f: PRIORITY_RANK.get(f.get("priority", "low").lower(), 0),
        reverse=True,
    )

    all_findings = filter_title_findings(all_findings)
    all_findings = filter_document_control_findings(all_findings)
    all_findings = flag_duplicate_gaps(all_findings)
    all_findings = validate_clause_relevance(all_findings)
    all_findings = validate_clause_ids_exist(all_findings, known_clause_ids=known_clause_ids)
    all_findings = reconcile_primary_clause_specificity(all_findings)
    all_findings = reconcile_clause_id_with_evidence(all_findings)
    all_findings = flag_overused_clauses(all_findings)

    logger.info(
        f"Per-model collection: {len(all_findings)} total findings from "
        f"{len(successful_models)} models (no merging, post-filtered)"
    )
    return all_findings


import difflib


def _is_title_like_section(client_section: str, doc_name: str = "") -> bool:
    if not client_section:
        return False
    text = client_section.strip().lower()
    has_number_prefix = bool(re.match(r"^\d", text))
    is_long_phrase     = len(text.split()) >= 4
    # PREVIOUSLY required BOTH "policy" AND "procedure" to be present. Real
    # document titles are often exactly "X Policy & Procedure" — but a
    # title-like client_section value doesn't always retain the full title
    # verbatim; retrieval/chunking can attach a truncated variant that only
    # kept "...Policy" (dropping "& Procedure"). Requiring both words missed
    # that truncated form entirely — confirmed in production: a finding
    # with client_section "Physical & Environmental Security Policy" (the
    # source doc's title minus "& Procedure") slipped straight through this
    # filter with a bare document-title as its "evidence." Either word
    # alone is still a strong enough signal on its own.
    has_title_words    = ("policy" in text or "procedure" in text)
    return (not has_number_prefix) and is_long_phrase and has_title_words


def filter_title_findings(findings: list[dict]) -> list[dict]:
    before = len(findings)
    clean = [
        f for f in findings
        if not _is_title_like_section(f.get("client_section", ""))
    ]
    dropped = before - len(clean)
    if dropped:
        logger.warning(f"Filtered {dropped} title-section finding(s) — not assessable sections")
    return clean


# Language that shows up almost exclusively in a document's front-matter
# control table (Version / Date / Author / Reviewed By / Approved By) or a
# revision-history block — never in real policy/procedure prose.
_DOC_CONTROL_KEYWORDS = (
    "approved by", "reviewed by", "prepared by", "issued by", "document owner",
    "version history", "revision history", "amendment record", "effective date",
    "date of issue", "classification:", "document control", "document number",
    "document title", "author:",
)


def _looks_like_doc_control_row(finding: dict) -> bool:
    """
    Detect a finding whose "client evidence" actually comes from the
    document's front-matter control table rather than real policy content.

    These tables get chunked with a bare short number as their apparent
    section label — a version number ("2", "8"), or a day-of-month pulled
    out of a date ("30/06/2024" → "30") — which slips straight past
    filter_title_findings() because it isn't a long title-like PHRASE, it's
    just a short numeric table cell. The model still produces a
    plausible-sounding finding for it anyway, even though there's no actual
    requirement being assessed — hence the same 1-2 digit "section" number
    recurring across an audit with unrelated, threadbare evidence text each
    time.

    Both conditions must hold: a bare 1-2 digit section (no decimal point,
    so a genuine clause reference like "2.11" is never caught) AND
    control-table language in the evidence text. Either alone is too broad
    — plenty of real client sections are legitimately labelled "2" or "8".
    """
    section  = (finding.get("client_section") or "").strip()
    evidence = (finding.get("client_evidence") or "").strip()

    if not re.fullmatch(r"\d{1,2}", section):
        return False

    evidence_lower = evidence.lower()
    return any(keyword in evidence_lower for keyword in _DOC_CONTROL_KEYWORDS)


def filter_document_control_findings(findings: list[dict]) -> list[dict]:
    """
    Drop findings whose evidence is really a document-control / revision-
    history table row (version numbers, dates, approver names) rather than
    assessable policy content. See _looks_like_doc_control_row for the
    detection logic and why it's needed alongside filter_title_findings.
    """
    before = len(findings)
    clean = [f for f in findings if not _looks_like_doc_control_row(f)]

    dropped = before - len(clean)
    if dropped:
        logger.warning(
            f"Filtered {dropped} document-control-table finding(s) — bare "
            f"numeric section reference with version/date/approval table "
            f"language, not an assessable policy section"
        )
    return clean


_SOA_ROW_RE = re.compile(r"^SoA-Row-\d+$", re.IGNORECASE)


def filter_soa_row_findings(findings: list[dict]) -> list[dict]:
    """
    Drop findings whose client_section is a synthetic SoA table-row label
    ("SoA-Row-8", "SoA-Row-10") produced by parse_tables_with_pdfplumber()
    for rows with no real clause column — only a plain row-index column.

    These rows exist to prevent sequential index numbers (8, 9, 10...) from
    colliding with real document section numbers — but the label itself means
    the LLM has no way to know WHICH real policy section that table row belongs
    to. Its "client_evidence" is one-line table-summary text, not the
    assessable procedural text the audit needs, and it produces the exact
    explosion seen in the xlsx: client_section "8" with 16 different ISO
    clause mappings, all spurious. The underlying real policy content exists
    in the narrative sections (2.9, 2.10, etc.) already present in the chunk
    pool, which produce correct findings of their own.
    """
    before = len(findings)
    clean = [
        f for f in findings
        if not _SOA_ROW_RE.match(str(f.get("client_section") or ""))
    ]
    dropped = before - len(clean)
    if dropped:
        logger.info(
            f"Filtered {dropped} SoA-table-row finding(s) — client_section "
            f"was a synthetic 'SoA-Row-N' label (index-only table row), not "
            f"an assessable policy section"
        )
    return clean


def cap_findings_per_client_section(
    findings: list[dict],
    max_per_section: int = 3,
) -> list[dict]:
    """
    Limit how many distinct ISO clause findings a single client section can
    contribute after all other filters have run.

    WHY: 131 findings from a 16-page doc means an average of 8+ findings per
    section — far more than an auditor can usefully act on. The long tail is
    always the same client section mapped against many slightly-different ISO
    clauses (A.7.1, A.7.2, 7.6, 7.8 all for one visitor-management paragraph).
    Capping at 3 keeps the most severe + most specific and drops the rest.

    Sort order: Non-Compliant before Partial before Compliant; ties broken by
    clause specificity (more dots = deeper clause = more actionable).
    """
    PRIORITY_ORDER = {"non-compliant": 0, "partial": 1, "compliant": 2}

    by_section: dict[str, list[dict]] = {}
    for f in findings:
        key = _normalize_section(f.get("client_section", ""))
        by_section.setdefault(key, []).append(f)

    kept: list[dict] = []
    capped = 0
    for key, group in by_section.items():
        if len(group) <= max_per_section:
            kept.extend(group)
            continue
        def _sort_key(f):
            status = f.get("status", "non-compliant").lower()
            clause = f.get("clause_id", "")
            specificity = clause.count(".")
            return (PRIORITY_ORDER.get(status, 1), -specificity)
        group_sorted = sorted(group, key=_sort_key)
        kept.extend(group_sorted[:max_per_section])
        capped += len(group) - max_per_section

    if capped:
        logger.info(
            f"cap_findings_per_client_section: dropped {capped} marginal "
            f"finding(s) — kept top {max_per_section} per client section"
        )
    return kept


def _text_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a.lower().strip(), b.lower().strip()).ratio()


def flag_duplicate_gaps(findings: list[dict], threshold: float = 0.92) -> list[dict]:
    gaps = [f.get("gap", "") for f in findings]
    for i, f in enumerate(findings):
        if not gaps[i]:
            continue
        for j in range(len(findings)):
            if i == j:
                continue
            if _text_similarity(gaps[i], gaps[j]) >= threshold:
                f["_duplicate_gap_warning"] = True
                break
    flagged = sum(1 for f in findings if f.get("_duplicate_gap_warning"))
    if flagged:
        logger.warning(
            f"{flagged} finding(s) flagged with near-identical gap text — "
            f"possible template output, recommend manual review"
        )
    return findings


def validate_clause_relevance(findings: list[dict]) -> list[dict]:
    def _domain(clause: str) -> str:
        clause = clause.strip().upper()
        if clause.startswith("A."):
            parts = clause.split(".")
            return f"A.{parts[1]}" if len(parts) > 1 else clause
        return clause.split(".")[0] if clause else ""

    for f in findings:
        primary_id = f.get("clause_id", "")
        mapped     = f.get("iso_clauses", [])
        if not primary_id or not mapped:
            continue
        primary_domain = _domain(primary_id)
        cross_domain = [
            c for c in mapped
            if _domain(c) != primary_domain and _domain(c).startswith("A.")
        ]
        if cross_domain:
            f["_cross_domain_clauses"] = cross_domain
            logger.debug(
                f"Finding for section '{f.get('client_section','')}' cites "
                f"cross-domain clauses {cross_domain} alongside primary {primary_id} — flagged"
            )

    return findings


def validate_clause_ids_exist(findings: list[dict], known_clause_ids: set[str] | None = None) -> list[dict]:
    """
    Check every clause_id and iso_clauses entry against a REAL source of
    truth — not just trusting the model's own promise (see
    prompts/builder.py's per-call VALID ISO CLAUSE IDs block) that it won't
    invent a clause number.

    A clause_id is considered valid if EITHER:
      1. It resolves to a real node in the OKF ontology (data/framework/
         iso27001_2022.json), when that ontology is available; OR
      2. It's in `known_clause_ids` — the set of clause IDs that were
         ACTUALLY present in the ISO evidence shown to the model for this
         audit (built by api/pipeline.py's _run_batched_inference from the
         real retrieved iso_chunks, across whichever source(s) were used —
         OKF and/or a secondary ISO/framework PDF like ISO 27002).

    FIX: this previously validated against the OKF ontology ONLY, calling
    get_ontology() unconditionally. That's wrong whenever OKF isn't the
    (or isn't the only) ISO source in use — e.g. auditing purely against a
    secondary ISO 27002 PDF via iso_source="secondary". A real, correctly
    cited 27002 clause has no OKF/27001 counterpart, so it was being
    wrongly flagged "_invalid_clause_id" even though it was legitimately
    retrieved and cited. It also meant this function would crash outright
    (FileNotFoundError) if no OKF ontology JSON exists on disk at all.
    Falling back to `known_clause_ids` — and tolerating a missing/failed
    OKF ontology load — fixes both problems: a clause is valid whenever it
    demonstrably came from evidence actually shown to the model, regardless
    of which source produced it.

    Format normalization runs FIRST, before the real/invalid check: when
    ISO evidence comes from a secondary ISO 27002-style PDF path
    (api/pipeline.py's ingest_iso_pdf_documents), the model reads clause
    numbers exactly as that document's own text prints them — bare, e.g.
    "7.5" — since 27002 has no "Annex A" of its own. pipeline.py already
    normalizes this on the RETRIEVAL side (the evidence text the model
    reads), but the model's own JSON OUTPUT clause_id/iso_clauses fields
    aren't guaranteed to copy an "A." prefix correctly even when the prompt
    shows it. Normalizing here, at the single point where every finding's
    clause_id is validated regardless of which ISO source produced it,
    closes that gap for good.

    - An invalid clause_id (the finding's PRIMARY clause) is flagged rather
      than silently dropped — losing an otherwise-real finding because its
      one label was wrong would hide a genuine gap from the auditor. It is
      marked "_invalid_clause_id" (internal flag, logged to terminal) and
      appended to "_review_notes" — NEVER prepended to "gap"/"recommendation".
      Those two fields are what an auditor reads in the exported report;
      corrupting them with bracketed system warnings makes the actual
      finding illegible. If the exporter/dashboard wants to surface review
      flags to a human, it should read "_review_notes" as its own column,
      not have them baked into the finding text itself.
    - Invalid entries inside the supplementary "iso_clauses" list ARE
      dropped silently (with a debug log) — that list is purely additional
      context beyond the primary clause_id, so removing a fabricated entry
      from it loses nothing the finding depends on.
    """
    known = known_clause_ids or set()

    try:
        graph = get_ontology()
    except Exception as e:
        logger.info(
            f"OKF ontology not available for clause validation ({e}) — "
            f"validating against retrieved-evidence clause IDs only"
        )
        graph = None

    def _okf_has(cid: str) -> bool:
        return bool(cid) and graph is not None and graph.get_node(cid) is not None

    def _is_valid(cid: str) -> bool:
        return bool(cid) and (_okf_has(cid) or cid in known)

    invalid_primary = 0
    dropped_secondary = 0
    normalized = 0

    for f in findings:
        clause_id = (f.get("clause_id") or "").strip()

        # Format normalization: bare Annex-A-shaped number ("7.5", "8.1")
        # with no real match, but "A." + the same number IS real (in OKF
        # or in the known-evidence set) — almost certainly a 27002-sourced
        # clause the model didn't prefix.
        if clause_id and not _is_valid(clause_id) and _BARE_ANNEX_A_RE.match(clause_id):
            candidate = f"A.{clause_id}"
            if _is_valid(candidate):
                f["_clause_id_normalized"] = True
                f["_clause_id_pre_normalize"] = clause_id
                clause_id = candidate
                f["clause_id"] = candidate
                normalized += 1

        # Same normalization for the supplementary iso_clauses list.
        mapped = f.get("iso_clauses", []) or []
        if mapped:
            fixed_mapped = []
            for c in mapped:
                c = (c or "").strip()
                if not _is_valid(c) and _BARE_ANNEX_A_RE.match(c):
                    candidate = f"A.{c}"
                    if _is_valid(candidate):
                        c = candidate
                        normalized += 1
                fixed_mapped.append(c)
            f["iso_clauses"] = fixed_mapped

        if clause_id and not _is_valid(clause_id):
            f["_invalid_clause_id"] = True
            f["_invalid_clause_id_raw"] = clause_id
            f.setdefault("_review_notes", []).append(
                f"Clause '{clause_id}' does not match any clause in the OKF "
                f"ontology or in the ISO evidence actually retrieved for this "
                f"audit (likely hallucinated)."
            )
            invalid_primary += 1
            logger.warning(
                f"Finding for client_section='{f.get('client_section','')}' cites "
                f"clause_id '{clause_id}' which does not exist in the OKF ontology "
                f"and was not part of the retrieved ISO evidence for this audit — "
                f"likely a hallucinated clause, flagged for manual review"
            )

        mapped = f.get("iso_clauses", []) or []
        if mapped:
            valid_mapped = [c for c in mapped if _is_valid(c)]
            if len(valid_mapped) != len(mapped):
                dropped_secondary += len(mapped) - len(valid_mapped)
                f["iso_clauses"] = valid_mapped

    if invalid_primary or dropped_secondary or normalized:
        logger.warning(
            f"Clause ID validation: {normalized} bare-Annex-A clause(s) normalized, "
            f"{invalid_primary} finding(s) have an invalid primary clause_id, "
            f"{dropped_secondary} invalid entrie(s) dropped from iso_clauses lists"
        )

    return findings


def reconcile_clause_id_with_evidence(findings: list[dict]) -> list[dict]:
    """
    Check whether a finding's iso_evidence text actually belongs to the
    clause_id it's labeled with — not just whether clause_id is a real ID
    (validate_clause_ids_exist already covers that), but whether the two
    actually correspond.

    This catches a failure mode distinct from a hallucinated clause ID:
    the model writes GENUINELY REAL ISO text, then attaches an unrelated
    clause number to it. Confirmed directly against a real audit export:
    55 of 95 findings were labeled "A.8.1" (real control: "Information
    stored on, processed by or accessible via user endpoint devices shall
    be protected"), but their iso_evidence text was actually the verbatim
    wording of A.8.26 (application security requirements), clause 4.4
    (the ISMS clause), clause 9.2.1 (internal audit), and others — none of
    it about endpoint devices at all. validate_clause_ids_exist() alone
    can't catch this: "A.8.1" IS a real clause ID, so it passes that check
    even though the evidence attached to it belongs somewhere else
    entirely.

    For each finding: compare iso_evidence against the REAL requirement
    text of its labeled clause_id (from the same ontology used for
    retrieval — one source of truth). If they don't overlap at all, use
    the ontology's hybrid search to check whether the evidence text
    actually matches a DIFFERENT clause well — if so, auto-correct the
    label (clearly noted, not silent) since we can identify the right
    answer with reasonable confidence. If no clause matches confidently
    either, flag it for manual review instead of guessing.
    """
    try:
        graph = get_ontology()
    except Exception as e:
        logger.info(
            f"OKF ontology not available ({e}) — skipping clause/evidence "
            f"reconciliation (this check only applies to OKF-sourced clauses)"
        )
        return findings
    corrected = 0
    flagged = 0

    for f in findings:
        clause_id    = (f.get("clause_id") or "").strip()
        iso_evidence = (f.get("iso_evidence") or "").strip()
        if not clause_id or not iso_evidence:
            continue

        node = graph.get_node(clause_id)
        if node is None:
            continue  # already handled by validate_clause_ids_exist

        real_text = node.requirement_text
        if not real_text:
            continue

        # Short real-text clauses need a smaller n-gram window — same
        # reasoning as hallucination_guard.py's leaf/breadcrumb handling:
        # a short control statement has too few possible 4-grams for the
        # threshold to ever be reachable otherwise.
        n = 2 if len(real_text.split()) < 8 else 4
        overlap = ngram_overlap(iso_evidence, real_text, n=n)

        if overlap >= NGRAM_MATCH_THRESHOLD:
            continue  # evidence genuinely matches its own label — fine

        # Evidence doesn't match its labeled clause. See if it confidently
        # matches a DIFFERENT one instead.
        best_matches = graph.search_hybrid(iso_evidence, top_k=1)
        best_node, best_score = best_matches[0] if best_matches else (None, 0.0)

        if best_node is not None and best_node.id != clause_id and best_score >= 0.35:
            original = clause_id
            f["_clause_id_corrected"] = True
            f["_clause_id_original"] = original
            f["clause_id"] = best_node.id
            f.setdefault("_review_notes", []).append(
                f"Clause label corrected: was mislabeled '{original}', the ISO "
                f"evidence text actually matches {best_node.id}; auto-relabeled, "
                f"recommend verifying this correction."
            )
            corrected += 1
            logger.warning(
                f"Relabeled finding: '{original}' → '{best_node.id}' — "
                f"iso_evidence didn't match '{original}''s real requirement text"
            )
        else:
            f["_iso_evidence_clause_mismatch"] = True
            f.setdefault("_review_notes", []).append(
                f"Evidence does not match clause {clause_id}'s actual requirement "
                f"wording, and no better match could be confidently identified; "
                f"needs manual review."
            )
            flagged += 1
            logger.warning(
                f"Finding labeled '{clause_id}' has iso_evidence that doesn't match "
                f"its real requirement text, and no confident alternative was found"
            )

    if corrected or flagged:
        logger.warning(
            f"Clause/evidence reconciliation: {corrected} finding(s) auto-corrected, "
            f"{flagged} finding(s) flagged for manual review"
        )

    return findings


def flag_overused_clauses(findings: list[dict], threshold: float = 0.4) -> list[dict]:
    """
    Flag findings whose clause_id is being used as an apparent catch-all
    across an unusually large share of the audit's findings — e.g. a single
    clause like A.8.1 (user endpoint devices) showing up on unrelated
    findings about water leakage detection, visitor logs, and document
    version control. That pattern means the model is defaulting to a
    familiar-looking clause instead of genuinely evaluating fit for each
    section (see prompts/builder.py's CLAUSE MAPPING rule, which asks it not
    to).

    This can't fix the underlying tendency algorithmically — determining
    whether a clause TRULY fits a given piece of content requires judgement
    this module doesn't have. What it CAN do is make the pattern visible:
    if one clause_id accounts for more than `threshold` of all findings in
    the audit, every finding using it gets a warning prepended directly to
    its "recommendation" text (the current exporter doesn't render any
    "_"-prefixed internal fields, so a hidden flag alone would never reach
    the actual report — see validate_clause_ids_exist for the same issue).
    Using "recommendation" rather than "gap" here means an invalid-clause
    warning and an overuse warning can both appear on the same finding
    without one overwriting the other.
    """
    if not findings:
        return findings

    counts: dict[str, int] = {}
    for f in findings:
        clause_id = (f.get("clause_id") or "").strip()
        if clause_id:
            counts[clause_id] = counts.get(clause_id, 0) + 1

    total = len(findings)
    overused = {c for c, n in counts.items() if n / total >= threshold}

    for f in findings:
        clause_id = (f.get("clause_id") or "").strip()
        if clause_id in overused:
            f["_clause_overuse_warning"] = True
            pct = counts[clause_id] / total
            f.setdefault("_review_notes", []).append(
                f"Clause {clause_id} was cited in {pct:.0%} of all findings in "
                f"this audit, an unusually high concentration; confirm this "
                f"specific mapping is topically justified, not a default."
            )

    for clause_id in overused:
        logger.warning(
            f"Clause '{clause_id}' appears in {counts[clause_id]}/{total} "
            f"findings ({counts[clause_id] / total:.0%}) — unusually "
            f"concentrated for a full audit, recommend spot-checking whether "
            f"each mapping to this clause is topically justified"
        )

    return findings


def _client_chunks_index(client_chunks: list[dict]) -> dict[str, list[dict]]:
    """Group client chunks by their metadata clause label for lookup."""
    index: dict[str, list[dict]] = {}
    for c in client_chunks or []:
        meta = c.get("metadata", {})
        key = (meta.get("clause") or meta.get("section_title") or "").strip().lower()
        if key:
            index.setdefault(key, []).append(c)
    return index


def reconcile_client_section_with_evidence(
    findings: list[dict],
    client_chunks: list[dict],
) -> list[dict]:
    """
    Verify that each finding's client_evidence text actually comes from
    the client chunk labeled with that finding's client_section. If it
    doesn't match but clearly matches a different chunk, auto-correct the
    label (flagged). If nothing matches, flag for review.

    Fixes the symptom where client_section says "2.2.2" but the evidence
    is from a table row or a completely different section.
    """
    if not client_chunks:
        return findings

    index = _client_chunks_index(client_chunks)
    corrected = 0
    flagged = 0

    for f in findings:
        client_section = (f.get("client_section") or "").strip()
        client_evidence = (f.get("client_evidence") or "").strip()
        if not client_section or not client_evidence:
            continue

        key = client_section.lower()
        own_chunks = index.get(key, [])

        own_overlap = 0.0
        for c in own_chunks:
            chunk_text = c.get("text", c.get("enriched_text", ""))
            n = 2 if len(chunk_text.split()) < 8 else 4
            own_overlap = max(own_overlap, ngram_overlap(client_evidence, chunk_text, n=n))

        if own_chunks and own_overlap >= NGRAM_MATCH_THRESHOLD:
            continue

        best_key, best_overlap = None, 0.0
        for k, chunks in index.items():
            for c in chunks:
                chunk_text = c.get("text", c.get("enriched_text", ""))
                n = 2 if len(chunk_text.split()) < 8 else 4
                overlap = ngram_overlap(client_evidence, chunk_text, n=n)
                if overlap > best_overlap:
                    best_overlap, best_key = overlap, k

        if best_key and best_key != key and best_overlap >= NGRAM_MATCH_THRESHOLD:
            original = client_section
            display_label = best_key
            for c in index.get(best_key, []):
                meta = c.get("metadata", {})
                display_label = meta.get("clause") or meta.get("section_title") or best_key
                break
            f["_client_section_corrected"] = True
            f["_client_section_original"] = original
            f["client_section"] = display_label
            f.setdefault("_review_notes", []).append(
                f"client_section corrected '{original}' → '{display_label}'"
            )
            corrected += 1
            logger.warning(
                f"Relabeled client_section '{original}' → '{display_label}' — "
                f"client_evidence matched different chunk"
            )
        elif not own_chunks or own_overlap < NGRAM_MATCH_THRESHOLD:
            f["_client_evidence_section_mismatch"] = True
            f.setdefault("_review_notes", []).append(
                f"client_evidence does not match retrieved text for "
                f"client_section '{client_section}' — needs manual review"
            )
            flagged += 1

    if corrected or flagged:
        logger.warning(
            f"Client-section reconciliation: {corrected} corrected, "
            f"{flagged} flagged"
        )
    return findings


def apply_quality_filters(findings: list[dict]) -> list[dict]:
    """
    Run the full quality-control pass over a list of findings, in order:
      1. filter_title_findings            - drop doc-title/cover-page rows
      2. filter_document_control_findings - drop version/date table rows
      3. validate_clause_ids_exist         - normalize + catch invalid clause IDs
      4. reconcile_clause_id_with_evidence - catch real-but-mislabeled evidence
      5. validate_clause_relevance         - flag cross-domain clause mixing
      6. flag_overused_clauses            - flag catch-all clause overuse
      7. flag_duplicate_gaps              - flag near-identical template gaps

    Every function here only ever writes to internal "_"-prefixed fields
    (plus the shared "_review_notes" list) and the log - never to "gap"
    or "recommendation", which are what the auditor actually reads in the
    exported report. Call this once, right after merging/collecting
    findings and before the hallucination guard, so the guard evaluates
    already-corrected clause labels rather than raw model output.
    """
    if not findings:
        return findings

    before = len(findings)
    findings = filter_title_findings(findings)
    findings = filter_document_control_findings(findings)
    findings = validate_clause_ids_exist(findings)
    findings = reconcile_clause_id_with_evidence(findings)
    findings = validate_clause_relevance(findings)
    findings = flag_overused_clauses(findings)
    findings = flag_duplicate_gaps(findings)
    findings = filter_soa_row_findings(findings)
    findings = cap_findings_per_client_section(findings)

    after = len(findings)
    if after != before:
        logger.info(f"Quality filters: {before} -> {after} findings after structural filtering")

    return findings

    return findings