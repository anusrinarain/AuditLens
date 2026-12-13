"""
validation/hallucination_guard.py
-----------------------------------
Two-signal hallucination verification for every merged finding.

Signal 1 — Citation Verification (60% weight):
    Check whether the model's iso_evidence and client_evidence text
    actually appears in the retrieved chunks using 4-gram overlap matching.
    Threshold: 15% of 4-grams must match.

Signal 2 — Semantic Similarity (40% weight):
    Embed the finding's evidence fields and compute cosine similarity
    against the retrieved chunks. Threshold: 0.35 cosine similarity.

Output per finding:
    {
        "citation_score":  float 0-1,
        "semantic_score":  float 0-1,
        "citation_passed": bool,
        "semantic_passed": bool,
        "guard_passed":    bool,   # True if at least one signal passes
        "label":           "High" | "Medium" | "Low"
    }

Labels:
    High   — both signals passed
    Medium — one signal passed
    Low    — neither passed (finding must be manually reviewed)
"""

from __future__ import annotations

import numpy as np

from config.settings import (
    NGRAM_MATCH_THRESHOLD,
    SEMANTIC_SIMILARITY_THRESHOLD,
    CITATION_WEIGHT,
    SEMANTIC_WEIGHT,
)
from embeddings.embedder import embed_texts
from utils.helpers import get_logger, ngram_overlap

logger = get_logger("auditlens.validation")


# ── Signal 1: Citation verification ───────────────────────────────────────────

def verify_citation(
    evidence_text: str,
    retrieved_chunks: list[dict],
) -> float:
    """
    Check whether the model's evidence text appears in the retrieved chunks.

    Uses 4-gram overlap for rollup chunks (large text).
    Uses 2-gram overlap for leaf/breadcrumb chunks (short text) — short chunks
    have fewer possible 4-grams so the threshold would never be reached.

    Returns:
        float: max overlap score across all chunks (0.0 to 1.0)
    """
    if not evidence_text or not retrieved_chunks:
        return 0.0

    max_overlap = 0.0
    for chunk in retrieved_chunks:
        chunk_text  = chunk.get("text", chunk.get("enriched_text", ""))
        chunk_type  = chunk.get("metadata", {}).get("chunk_type", "leaf")
        # Use smaller n-gram for short chunks to avoid zero-overlap false negatives
        n = 2 if chunk_type in ("leaf", "breadcrumb") else 4
        overlap = ngram_overlap(evidence_text, chunk_text, n=n)
        if overlap > max_overlap:
            max_overlap = overlap

    return round(max_overlap, 4)


# ── Signal 2: Semantic similarity ─────────────────────────────────────────────

def verify_semantic_similarity(
    evidence_text: str,
    retrieved_chunks: list[dict],
) -> float:
    """
    Embed the evidence text and compute cosine similarity against
    all retrieved chunk embeddings.

    Args:
        evidence_text    : the evidence field to verify
        retrieved_chunks : list of reranked chunk dicts

    Returns:
        float: max cosine similarity across all chunks (0.0 to 1.0)
    """
    if not evidence_text or not retrieved_chunks:
        return 0.0

    chunk_texts = [
        c.get("text", c.get("enriched_text", ""))
        for c in retrieved_chunks
        if c.get("text") or c.get("enriched_text")
    ]

    if not chunk_texts:
        return 0.0

    # Embed evidence + all chunks in one batch
    all_texts  = [evidence_text] + chunk_texts
    embeddings = embed_texts(all_texts)

    if not embeddings or len(embeddings) < 2:
        return 0.0

    ev_vec     = np.array(embeddings[0])
    chunk_vecs = np.array(embeddings[1:])

    # Cosine similarity — vectors are already L2-normalised (BGE with normalize=True)
    similarities = chunk_vecs @ ev_vec
    return round(float(similarities.max()), 4)


# ── Guard label ────────────────────────────────────────────────────────────────

def compute_label(citation_passed: bool, semantic_passed: bool) -> str:
    """
    Determine the confidence label based on signal results.

    High   — both signals pass
    Medium — one signal passes
    Low    — neither passes
    """
    if citation_passed and semantic_passed:
        return "High"
    if citation_passed or semantic_passed:
        return "Medium"
    return "Low"


# ── Per-finding guard ──────────────────────────────────────────────────────────

def guard_finding(
    finding: dict,
    iso_chunks: list[dict],
    client_chunks: list[dict],
) -> dict:
    """
    Run the two-signal hallucination guard on a single merged finding.

    Args:
        finding       : merged finding dict from consensus/engine.py
        iso_chunks    : top-5 reranked ISO chunks used to produce this finding
        client_chunks : top-5 reranked client chunks used to produce this finding

    Returns:
        validation_result dict with scores and label
    """
    iso_evidence    = finding.get("iso_evidence", "")
    client_evidence = finding.get("client_evidence", "")

    # FIX (Issue #6): api/pipeline.py's _correct_iso_evidence() may have
    # already overwritten iso_evidence with the VERBATIM OKF ontology
    # requirement text for this finding's clause_id. When that happened,
    # iso_evidence no longer needs to be "verified" against the retrieved
    # ISO chunks — it IS the ground-truth source text by construction, so
    # n-gram/semantic matching against retrieval chunks is redundant (and
    # could even fail to match if retrieval pulled a different node's text).
    iso_evidence_corrected = finding.get("_iso_evidence_corrected", False)

    # ── Empty client_evidence — nothing to verify on the client side ────────
    # A Non-Compliant finding CAN legitimately have no client evidence — it's
    # asserting the requirement is entirely absent from the client document,
    # so there's nothing to quote. But "the client document never mentions
    # this" is a claim citation/semantic matching cannot verify either way;
    # it can only confirm text that DOES exist, not prove an absence. The
    # previous version of this function fell through to a max()-based
    # fallback whenever only one evidence field was present, which let an
    # empty client_evidence inherit a strong ISO-side citation score and
    # display as "High" confidence — seen in production: a finding with
    # client_evidence "—" (literally nothing) still labelled High (0.38)
    # confidence, purely on the strength of the ISO citation matching well.
    # Forcing this case to "Low" doesn't mean the finding is wrong — it
    # means the absence claim needs a human to confirm, since this guard
    # has no way to verify it.
    if iso_evidence and not client_evidence.strip():
        return {
            "citation_score":      0.0,
            "semantic_score":      0.0,
            "citation_passed":     False,
            "semantic_passed":     False,
            "guard_passed":        False,
            "label":               "Low",
            "evidence_overlap":    0.0,
            "evidence_duplicated": False,
            "_no_client_evidence": True,
        }

    # ── Signal 1 — citation verification ─────────────────────────────────
    # CRITICAL: iso_evidence is checked ONLY against iso_chunks, and
    # client_evidence ONLY against client_chunks — never the union of both.
    # Checking against a combined pool (the previous behaviour) let a model
    # get away with copying ISO standard wording verbatim into the
    # client_evidence field: the copied text still "matched" something in
    # the combined pool (the very ISO chunk it was lifted from), so it
    # passed verification even though it never actually came from the
    # client document. Splitting the pools closes that loophole.
    # If iso_evidence was replaced with OKF ground truth, it IS the source
    # text — citation score is trivially perfect. Don't penalise it for not
    # matching the (possibly differently-worded) retrieved chunks.
    iso_citation_score = (
        1.0 if iso_evidence_corrected
        else verify_citation(iso_evidence, iso_chunks)
    )
    client_citation_score = verify_citation(client_evidence, client_chunks)

    # Both sides must be independently traceable — a finding is only as
    # trustworthy as its WEAKER piece of evidence. Using max() here (the
    # previous behaviour) meant a fully fabricated client_evidence could
    # still pass overall as long as iso_evidence checked out, which is
    # exactly backwards: the client side is the side actually being
    # audited. Only fall back to max() when one field is legitimately
    # empty (nothing to verify on that side).
    if iso_evidence and client_evidence:
        citation_score = min(iso_citation_score, client_citation_score)
    else:
        citation_score = max(iso_citation_score, client_citation_score)
    citation_passed = citation_score >= NGRAM_MATCH_THRESHOLD

    # ── Signal 2 — semantic similarity ───────────────────────────────────
    # Same source-pool separation as Signal 1, and same min()-not-max()
    # requirement that both sides hold up independently.
    iso_semantic_score = (
        1.0 if iso_evidence_corrected
        else (verify_semantic_similarity(iso_evidence, iso_chunks) if iso_evidence else 0.0)
    )
    client_semantic_score = (
        verify_semantic_similarity(client_evidence, client_chunks) if client_evidence else 0.0
    )
    if iso_evidence and client_evidence:
        semantic_score = min(iso_semantic_score, client_semantic_score)
    else:
        semantic_score = max(iso_semantic_score, client_semantic_score)
    semantic_passed = semantic_score >= SEMANTIC_SIMILARITY_THRESHOLD

    label = compute_label(citation_passed, semantic_passed)

    # ── Combined-score gate ──────────────────────────────────────────────
    # compute_label() only requires EITHER signal to individually clear its
    # own threshold (0.15 n-gram / 0.35 semantic) to earn "High". At small
    # sample sizes that's usually fine, but at 90-100 findings it starts
    # letting through cases where both signals barely scraped past their
    # floor (e.g. citation=0.16, semantic=0.36) — technically two passes,
    # but weak evidence in combination. Require the WEIGHTED COMBINATION
    # to also clear a higher bar before granting "High", catching exactly
    # this "just barely passed both, but still weak" pattern that becomes
    # more common as finding count grows.
    combined_score = CITATION_WEIGHT * citation_score + SEMANTIC_WEIGHT * semantic_score
    if label == "High" and combined_score < 0.55:
        label = "Medium"

    # ── Cross-contamination check ────────────────────────────────────────
    # Even with the source-pool fix above, a client document CAN legitimately
    # quote ISO wording near-verbatim (some policies are written that way).
    # Rather than silently trust that, explicitly detect when iso_evidence
    # and client_evidence are near-duplicates of EACH OTHER and cap the
    # label at "Medium" so it surfaces for manual review either way — it's
    # either a copy-paste shortcut by the model, or a genuinely notable case
    # worth a human's eye, and either way "High" confidence with zero
    # distinguishable evidence isn't warranted.
    evidence_overlap = ngram_overlap(iso_evidence, client_evidence, n=4) if (iso_evidence and client_evidence) else 0.0
    evidence_duplicated = evidence_overlap >= 0.75
    if evidence_duplicated and label == "High":
        label = "Medium"

    return {
        "citation_score":       citation_score,
        "semantic_score":       semantic_score,
        "combined_score":       round(combined_score, 4),
        "citation_passed":      citation_passed,
        "semantic_passed":      semantic_passed,
        "guard_passed":         citation_passed or semantic_passed,
        "label":                label,
        "evidence_overlap":     round(evidence_overlap, 4),
        "evidence_duplicated":  evidence_duplicated,
    }


# ── Batch guard ────────────────────────────────────────────────────────────────

def run_hallucination_guard(
    findings: list[dict],
    iso_chunks: list[dict],
    client_chunks: list[dict],
) -> list[dict]:
    """
    Run the hallucination guard on all findings and attach validation results.

    Args:
        findings      : list of merged finding dicts
        iso_chunks    : reranked ISO chunks (shared context for all findings)
        client_chunks : reranked client chunks (shared context for all findings)

    Returns:
        Same findings list, each augmented with a "_validation" key.
    """
    logger.info(f"Running hallucination guard on {len(findings)} findings")

    for finding in findings:
        validation = guard_finding(finding, iso_chunks, client_chunks)
        finding["_validation"] = validation

        if validation["label"] == "Low":
            logger.warning(
                f"Low confidence finding: clause={finding.get('clause_id')} "
                f"citation={validation['citation_score']:.2f} "
                f"semantic={validation['semantic_score']:.2f}"
            )

        if validation["evidence_duplicated"]:
            logger.warning(
                f"Duplicated evidence: clause={finding.get('clause_id')} "
                f"client_section={finding.get('client_section')} — "
                f"iso_evidence and client_evidence overlap "
                f"{validation['evidence_overlap']:.0%} — capped at Medium, "
                f"recommend manual review to confirm client_evidence is genuinely "
                f"drawn from the client document and not copied from the ISO text"
            )

    high   = sum(1 for f in findings if f["_validation"]["label"] == "High")
    medium = sum(1 for f in findings if f["_validation"]["label"] == "Medium")
    low    = sum(1 for f in findings if f["_validation"]["label"] == "Low")

    # ── Distribution sanity check ─────────────────────────────────────────
    # At 90-100 findings, a real audit's confidence labels should show a
    # natural spread — some High, some Medium, occasionally Low. If one
    # bucket swallows almost everything (e.g. 14/14 High with 0 Medium and
    # 0 Low, as seen in production), the guard's signals likely aren't
    # discriminating at this scale and the thresholds probably need
    # retuning rather than being trusted at face value. This doesn't change
    # any labels — it's a visibility flag so you notice the pattern instead
    # of assuming uniform "High" confidence means uniformly solid findings.
    total = len(findings)
    if total >= 30:
        max_bucket = max(high, medium, low)
        if max_bucket / total > 0.90:
            logger.warning(
                f"Confidence distribution suspiciously uniform: "
                f"High={high} Medium={medium} Low={low} out of {total} findings — "
                f"guard thresholds (NGRAM_MATCH_THRESHOLD, SEMANTIC_SIMILARITY_THRESHOLD) "
                f"may need retuning for this document; a real audit at this scale "
                f"should typically show more spread across confidence labels"
            )

    logger.info(f"Guard complete: High={high} Medium={medium} Low={low}")
    return findings