"""
reranking/reranker.py
----------------------
Cross-encoder reranking using BAAI/bge-reranker-base.

Takes the top-20 candidates from hybrid retrieval and re-scores each
(query, chunk) pair jointly — the model sees both together, enabling
much more accurate relevance scoring than independent vector similarity.

Pipeline:
  20 candidates from hybrid retrieval
        ↓
  bge-reranker-base scores each (query, chunk) pair
        ↓
  Top 5 chunks returned with source metadata

The reranker is a singleton — loaded once at startup.

Downstream: prompts/builder.py assembles the top-5 ISO + top-5 client chunks.
"""

from __future__ import annotations

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from config.settings import RERANKER_MODEL, RERANKER_TOP_N
from utils.helpers import get_logger

logger = get_logger("auditlens.reranking")


# ── Singleton reranker ─────────────────────────────────────────────────────────

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    """
    Return the singleton CrossEncoder reranker.
    Downloads model on first call, reuses on subsequent calls.
    """
    global _reranker
    if _reranker is None:
        logger.info(f"Loading reranker: {RERANKER_MODEL}")
        _reranker = CrossEncoder(
            RERANKER_MODEL,
            max_length=512,    # XLM-RoBERTa hard limit: 514 positions (512 + 2 special)
            device="cpu",      # switch to "cuda" if GPU available
        )
        logger.info("Reranker loaded")
    return _reranker


# ── Core reranking function ────────────────────────────────────────────────────

import math
import re


# ── Tier 1 custom fusion signals ────────────────────────────────────────────
#
# The cross-encoder alone only judges "does this text sound topically
# similar to the query" — a general-purpose signal with no awareness of
# ISO/security-audit vocabulary, no awareness of a chunk's structural
# position in its own document, and no awareness of whether it reads like
# a real procedure versus a vague summary. That gap is exactly what let a
# short, generically-worded definition chunk occasionally outrank a long,
# detailed, jargon-heavy procedural chunk that was the better evidence.
#
# These three additional signals are all computed directly from text/
# metadata already available — no training, no labeled data required —
# and are fused with the cross-encoder score in rerank() below. Each
# signal's docstring explains why it generalizes across different client
# documents rather than being tuned to any one document's specifics.

# Built from ISO 27001/27002's own official topic areas, not from any one
# client document's wording — this is what keeps it portable across
# different client PDFs. Extend this list over time as you notice terms
# that matter for your domain (e.g. airport/aviation-specific vocabulary)
# — just keep additions rooted in what the STANDARD talks about, not what
# one specific client document happens to say.
_TOPIC_KEYWORDS: dict[str, list[str]] = {
    # Verified against implementation_guidance_ISO_27002-2022-1.pdf directly
    # (all 93 controls extracted and checked) — this is no longer just a
    # generic guess, every bucket below maps to real clause headings in
    # the standard (e.g. 5.19-5.23, 8.20-8.23, 8.24-8.34 were entirely
    # unrepresented before and have been added).
    "physical_security": [
        "perimeter", "fence", "gate", "entry", "access control", "vehicle",
        "visitor", "security desk", "guard", "badge", "id card", "turnstile",
        "secure area", "clear desk", "clear screen", "equipment siting",
        "cabling", "utilities", "off-premises",
    ],
    "surveillance": [
        "cctv", "camera", "monitoring", "surveillance", "recording", "footage",
        "physical security monitoring",
    ],
    "access_management": [
        "biometric", "authentication", "authorization", "password", "credential",
        "user access", "privileged access", "role-based", "identity management",
        "access rights", "endpoint device", "source code access",
    ],
    "asset_management": [
        "asset register", "inventory", "classification", "labeling", "ownership",
        "disposal", "media disposal", "return of assets", "storage media",
        "acceptable use",
    ],
    "incident_management": [
        "incident", "breach", "anomal", "escalation", "response plan", "reporting",
        "evidence collection", "disruption", "event reporting",
    ],
    "cryptography": [
        "encryption", "cryptographic", "key management", "certificate", "hashing",
        "use of cryptography",
    ],
    "continuity": [
        "backup", "disaster recovery", "business continuity", "redundancy",
        "failover", "ict readiness",
    ],
    "hr_security": [
        "background check", "screening", "onboarding", "termination", "training",
        "awareness", "disciplinary", "confidentiality agreement",
        "non-disclosure", "remote working", "terms and conditions",
    ],
    # ── New buckets, added after verifying against the real document ──────
    "supplier_and_cloud": [
        "supplier", "third party", "cloud service", "ict supply chain",
        "supplier agreement", "outsourced", "service level",
    ],
    "legal_and_privacy": [
        "legal requirement", "statutory", "regulatory", "contractual",
        "intellectual property", "privacy", "pii", "personal data",
        "protection of records", "compliance",
    ],
    "malware_and_vulnerability": [
        "malware", "virus", "vulnerability", "patch", "technical vulnerability",
        "exploit",
    ],
    "network_security": [
        "network", "firewall", "segregation of networks", "web filtering",
        "network services",
    ],
    "secure_development": [
        "secure coding", "source code", "development life cycle",
        "application security", "system architecture", "security testing",
        "test environment", "production environment", "change management",
        "outsourced development",
    ],
    "logging_and_monitoring": [
        "log", "logging", "clock synchronization", "monitoring activities",
        "audit trail", "privileged utility",
    ],
    "data_protection": [
        "data masking", "data leakage", "information deletion",
        "capacity management", "configuration management",
    ],
    "threat_intelligence": [
        "threat intelligence", "special interest group", "contact with authorities",
    ],
    "governance": [
        "information security policy", "roles and responsibilities",
        "segregation of duties", "management responsibilities",
        "project management", "independent review",
    ],
}
_ALL_KEYWORDS: list[str] = sorted({kw for kws in _TOPIC_KEYWORDS.values() for kw in kws})

# Formal policy/procedure writing consistently uses imperative language
# regardless of company or industry — this is an English-language GENRE
# convention, not a client-specific pattern, which is why it generalizes.
# LIMITATION (stated plainly): this only works for English-language text.
# A non-English client document will score ~0 on this signal for
# everything and it should effectively be dropped (weight it to 0) rather
# than trusted for that document.
_IMPERATIVE_RE = re.compile(
    r"\b(shall|must|will be|required to|is responsible for|are required)\b",
    re.IGNORECASE,
)
_LIST_MARKER_RE = re.compile(r"(?:^|\n)\s*(?:\d{1,2}(?:\.\d{1,2}){0,4}[\.\)]|[•\-\*])\s+")


def _keyword_overlap_score(query: str, text: str) -> float:
    """
    What fraction of ISO-topic keywords relevant to the query also appear
    in this chunk. Portable across documents because the keyword list is
    built from the STANDARD's own vocabulary (see _TOPIC_KEYWORDS above),
    never from a specific client document.

    LIMITATION: only catches vocabulary already in the dictionary — an
    industry with its own specialized terms (e.g. airport-specific
    "airside"/"landside"/"apron") will under-score on this signal until
    those terms are added. This is why it's only ONE of several signals,
    not the deciding one.
    """
    query_lower = query.lower()
    text_lower = text.lower()

    # Which topic bucket(s) does the query itself belong to?
    relevant_keywords: list[str] = []
    for bucket_keywords in _TOPIC_KEYWORDS.values():
        if any(kw in query_lower for kw in bucket_keywords):
            relevant_keywords.extend(bucket_keywords)

    # Query didn't match any known bucket — fall back to checking against
    # the full keyword list rather than returning a meaningless 0 for
    # everything.
    if not relevant_keywords:
        relevant_keywords = _ALL_KEYWORDS

    relevant_keywords = list(set(relevant_keywords))
    if not relevant_keywords:
        return 0.0

    matches = sum(1 for kw in relevant_keywords if kw in text_lower)
    return min(matches / max(len(relevant_keywords) * 0.3, 1), 1.0)  # saturate — don't require ALL keywords


def _structural_richness_scores(candidates: list[tuple[Document, float]]) -> list[float]:
    """
    How many OTHER candidates in this same batch share the same top-level
    clause as this one — a chunk that's part of a large family of
    sub-clauses (e.g. 2.10.1, 2.10.2, 2.10.3...) is structurally a
    detailed procedure; a chunk that stands alone with no siblings is
    structurally a brief note. This is computed FRESH per-batch from
    whatever document was just ingested — it never hardcodes which
    specific clause numbers mean what, so it generalizes to any client
    document's own numbering scheme, unlike matching on literal clause
    numbers would.

    Chunks with no clause metadata at all get a neutral 0.5 rather than 0
    — a document with no clause numbering shouldn't be penalized purely
    for lacking structure this signal can read.
    """
    def _top_level(clause: str) -> str:
        if not clause:
            return ""
        parts = clause.split(".")
        return ".".join(parts[:2]) if len(parts) >= 3 else clause

    family_counts: dict[str, int] = {}
    families: list[str] = []
    for doc, _ in candidates:
        clause = (doc.metadata.get("clause") or "").strip()
        fam = _top_level(clause)
        families.append(fam)
        if fam:
            family_counts[fam] = family_counts.get(fam, 0) + 1

    max_count = max(family_counts.values(), default=1)
    scores = []
    for fam in families:
        if not fam:
            scores.append(0.5)
        else:
            scores.append(family_counts.get(fam, 1) / max_count)
    return scores


def _structure_marker_score(text: str) -> float:
    """
    Counts structured-list markers (numbered or bulleted sub-points) and
    imperative/obligation language ("shall", "must", ...) — both are genre
    conventions of formal procedural writing, not specific to any one
    document. Saturates rather than requiring an exact count, so a chunk
    with "enough" structure scores near 1.0 without needing to be
    unrealistically dense.

    Deliberately does NOT use raw text length as a proxy for detail —
    long text is not reliably more specific (padding/boilerplate can be
    long and say nothing), so length was dropped from this signal
    entirely rather than included as a weak, noisy component.
    """
    list_markers = len(_LIST_MARKER_RE.findall(text))
    imperatives = len(_IMPERATIVE_RE.findall(text))
    raw = (list_markers * 0.15) + (imperatives * 0.15)
    return min(raw, 1.0)


def _sigmoid(x: float) -> float:
    """Squash an unbounded cross-encoder logit into (0, 1) so it can be
    fused with the other 0-1 signals on the same scale."""
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


# Fusion weights — starting point, meant to be tuned by observation against
# real audits, not treated as a solved/final answer. Cross-encoder keeps
# the majority weight since it's the most broadly reliable single signal;
# the other three correct specific blind spots it has.
FUSION_WEIGHTS = {
    "cross_encoder": 0.5,
    "keyword_overlap": 0.2,
    "structural_richness": 0.2,
    "structure_marker": 0.1,
}


def rerank(
    query: str,
    candidates: list[tuple[Document, float]],
    top_n: int | None = RERANKER_TOP_N,
) -> list[dict]:
    """
    Rerank a list of (Document, retrieval_score) candidates using a
    weighted fusion of FOUR signals instead of the cross-encoder score
    alone (Tier 1 custom reranking — see module-level comments above each
    signal helper for what each one measures and why it generalizes
    across different client documents).

    NOTE: this is only reached for TARGETED/single-clause audits now.
    Full-scope audits bypass rerank() entirely (see
    api/pipeline.py:_all_client_chunks_for_full_audit) since "rank by
    relevance to a query" isn't a meaningful operation when the goal is
    to cover every section regardless of relevance.

    Args:
        query      : the audit query / clause text
        candidates : output from hybrid_retrieve() — list of (doc, score)
        top_n      : how many to return after reranking (default 5)

    Returns:
        list of dicts, each containing:
          {
            "text":          raw chunk text (from _raw_text metadata field)
            "enriched_text": metadata-injected text (the actual page_content)
            "metadata":      chunk metadata dict
            "rerank_score":  final FUSED score (higher = more relevant)
            "retrieval_score": original hybrid retrieval score
            "_signal_scores": breakdown of the four component signals,
                               kept for debugging/tuning — not used
                               downstream, safe to ignore.
          }
    """
    if not candidates:
        return []

    reranker = get_reranker()

    # Build (query, chunk_text) pairs for the cross-encoder.
    # Truncate chunk text to ~1800 chars before passing to reranker —
    # XLM-RoBERTa (bge-reranker-base) has a hard 514-token positional limit.
    # At ~3.5 chars/token, 1800 chars ≈ 514 tokens including the query.
    MAX_CHUNK_CHARS = 1800
    pairs = [
        (query, doc.page_content[:MAX_CHUNK_CHARS])
        for doc, _ in candidates
    ]

    # Signal 1: cross-encoder (existing behavior, now normalized to 0-1)
    raw_ce_scores = reranker.predict(pairs, show_progress_bar=False)
    ce_scores = [_sigmoid(float(s)) for s in raw_ce_scores]

    # Signal 2: keyword overlap (per-candidate)
    kw_scores = [
        _keyword_overlap_score(query, doc.page_content)
        for doc, _ in candidates
    ]

    # Signal 3: structural richness (needs the whole candidate pool at once)
    struct_scores = _structural_richness_scores(candidates)

    # Signal 4: structure markers (per-candidate)
    marker_scores = [
        _structure_marker_score(doc.page_content)
        for doc, _ in candidates
    ]

    # Fuse
    fused_scores = []
    for ce, kw, st, mk in zip(ce_scores, kw_scores, struct_scores, marker_scores):
        fused = (
            FUSION_WEIGHTS["cross_encoder"] * ce
            + FUSION_WEIGHTS["keyword_overlap"] * kw
            + FUSION_WEIGHTS["structural_richness"] * st
            + FUSION_WEIGHTS["structure_marker"] * mk
        )
        fused_scores.append((fused, ce, kw, st, mk))

    # Attach scores to candidates and sort by fused score
    scored = sorted(
        zip(candidates, fused_scores),
        key=lambda x: x[1][0],
        reverse=True,
    )

    # Build output dicts
    results: list[dict] = []
    keep = scored if top_n is None else scored[:top_n]
    for (doc, retrieval_score), (fused, ce, kw, st, mk) in keep:
        results.append({
            "text":          doc.metadata.get("_raw_text", doc.page_content),
            "enriched_text": doc.page_content,
            "metadata":      {k: v for k, v in doc.metadata.items() if k != "_raw_text"},
            "rerank_score":  float(fused),
            "retrieval_score": float(retrieval_score),
            "_signal_scores": {
                "cross_encoder": round(ce, 4),
                "keyword_overlap": round(kw, 4),
                "structural_richness": round(st, 4),
                "structure_marker": round(mk, 4),
            },
        })

    logger.debug(
        f"Reranking (Tier 1 fusion): {len(candidates)} candidates → {len(results)} top chunks"
    )
    return results


def rerank_for_audit(
    query: str,
    iso_candidates: list[tuple[Document, float]],
    client_candidates: list[tuple[Document, float]],
) -> dict[str, list[dict]]:
    """
    Rerank ISO and client candidates separately.

    Returns:
        {
          "iso":    [top-5 reranked ISO chunks],
          "client": [top-5 reranked client chunks],
        }
    """
    iso_top    = rerank(query, iso_candidates)
    client_top = rerank(query, client_candidates)

    logger.info(
        f"Reranked: {len(iso_top)} ISO + {len(client_top)} client chunks selected"
    )
    return {"iso": iso_top, "client": client_top}
