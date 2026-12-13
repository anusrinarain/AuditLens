"""
okf/retriever.py
------------------
Public OKF entry point: turns the structured intent produced by
llm/query_interpreter.interpret_query() into ISO evidence chunks, using the
ontology graph instead of a Qdrant vector store + cross-encoder reranking.

    interpret_query(query, clause_filter)
            │  {"scope", "clauses", "topics", "queries",
            │   "retrieval_k", "reranker_n", "fallback"}
            ▼
    okf_retrieve_for_audit(interpretation)
            │  ontology exact-lookup / descendant-expansion / hybrid search
            ▼
    list[dict]   ← SAME schema as reranking.reranker.rerank_for_audit()["iso"]

Because the output schema matches reranker.py's exactly (text / enriched_text
/ metadata / rerank_score / retrieval_score), prompts/builder.py and
validation/hallucination_guard.py consume it with zero changes.

Retrieval strategy by scope:
  scope == "full"  → deterministic traversal of every ontology node.
                      No cap — a full audit is meant to cover everything,
                      and the ontology is small enough (123 nodes) that
                      there's no reason to truncate it.
  scope == "clause" → each requested ID is resolved via exact O(1) lookup.
                      If the ID has children (e.g. "A.8"), the ENTIRE family
                      is returned uncapped — truncating an explicitly
                      requested clause group would silently drop controls
                      the user asked for.
  scope == "topic" (or clauses that don't resolve) → hybrid lexical (BM25)
                      + semantic (embedding) search over topic/query strings,
                      fused with the same BM25_WEIGHT/VECTOR_WEIGHT used for
                      client-document retrieval, capped to the retrieval
                      budget the interpreter computed (or OKF_TOP_K). The
                      semantic half is what lets a client section worded
                      completely differently from the ISO clause's own
                      wording still get matched — pure keyword overlap alone
                      would miss it.
"""

from __future__ import annotations

from config.settings import OKF_TOP_K
from okf.ontology import OntologyGraph, OntologyNode, get_ontology
from utils.helpers import get_logger, clean_text

logger = get_logger("auditlens.okf")


def _node_to_chunk(node: OntologyNode, score: float, standard: str) -> dict:
    """Convert one OntologyNode into the reranker-output chunk schema."""
    body_lines = []
    if node.requirement_text:
        body_lines.append(node.requirement_text)
    if node.audit_questions:
        body_lines.append("Audit questions: " + " | ".join(node.audit_questions))
    text = clean_text("\n".join(body_lines)) or node.title

    section_title = f"{node.id} — {node.title}" if node.title else node.id
    parent_section = node.parent_title or node.parent_id

    metadata = {
        "document_type":  "iso",
        "document_name":  standard,
        "clause":         node.id,
        "section_title":  section_title,
        "parent_section": parent_section,
        "parent_id":      node.parent_id,
        "parent_title":   node.parent_title,
        "entry_type":     node.type,
        "keywords":       ", ".join(node.keywords),
        "chunk_type":     "leaf",
        "page_start":     "",
    }

    header_lines = [f"Document: {standard}", f"Clause: {node.id}", f"Section: {section_title}"]
    if parent_section:
        header_lines.append(f"Parent Section: {parent_section}")
    enriched_text = "\n".join(header_lines) + "\n\n" + text

    return {
        "text":            text,
        "enriched_text":   enriched_text,
        "metadata":        metadata,
        "rerank_score":    float(score),
        "retrieval_score": float(score),
    }


def okf_hybrid_search_for_batch(
    query_text: str,
    top_k: int = 25,
    graph: OntologyGraph | None = None,
) -> list[dict]:
    """
    Run hybrid (BM25 + semantic) search over the ontology for an arbitrary
    block of text — used by api/pipeline.py to re-scope ISO evidence PER
    BATCH during a full audit, instead of sending the same static
    all-123-node dump to every single batch.

    Why this exists: for scope="full", okf_retrieve_for_audit() returns
    every ontology node deterministically (by design — a full audit is
    meant to cover everything). But when that SAME full 123-node dump is
    sent unchanged to every batch of client chunks, a clause that happens
    to be broadly-worded — e.g. A.8.1 "user endpoint devices" — ends up
    present in every batch's context regardless of whether that batch's
    client content has anything to do with it. In production this caused
    a single clause to become the model's go-to default: 55 of 95 findings
    (58%) in one real full audit cited A.8.1, even for content about
    visitor logs, CCTV, and environmental controls that A.8.1 has nothing
    to do with — because it was always sitting right there in every
    prompt, an easy fallback when nothing else in a colossal 123-node
    context felt like an obvious fit.

    Re-running a targeted hybrid search per batch, seeded with THAT
    batch's own client chunk text, means each batch only sees ISO evidence
    plausibly relevant to what it's actually about — the model has fewer,
    more relevant options instead of the entire standard every time.

    Returns the same reranker-output chunk schema as okf_retrieve_for_audit.
    """
    g = graph or get_ontology()
    results = g.search_hybrid(query_text, top_k=top_k)
    return [_node_to_chunk(node, score, g.standard) for node, score in results]


def okf_retrieve_for_audit(
    interpretation: dict,
    top_n: int | None = None,
    graph: OntologyGraph | None = None,
) -> list[dict]:
    """
    Retrieve ISO evidence chunks from the ontology graph.

    Args:
        interpretation : dict from llm.query_interpreter.interpret_query() —
                          must contain "scope"; "clauses" / "topics" /
                          "queries" / "reranker_n" are used when present.
        top_n           : explicit cap on lexical (topic) results. Falls
                          back to interpretation["reranker_n"], then
                          OKF_TOP_K. Never applied to scope="full" or to
                          explicitly requested clause families.
        graph           : optional pre-loaded OntologyGraph (for tests);
                          defaults to the process-wide singleton.

    Returns:
        list[dict] — schema-identical to
        reranking.reranker.rerank_for_audit(...)["iso"]
    """
    g = graph or get_ontology()

    scope   = interpretation.get("scope", "topic")
    clauses = interpretation.get("clauses", []) or []
    topics  = interpretation.get("topics", []) or []
    queries = interpretation.get("queries", []) or []
    budget  = top_n or interpretation.get("reranker_n") or OKF_TOP_K

    # ── Full audit: every node, deterministic order, no cap ─────────────────
    if scope == "full":
        chunks = [_node_to_chunk(n, 1.0, g.standard) for n in g.all_nodes()]
        logger.info(f"OKF full-audit traversal: {len(chunks)} ontology nodes")
        return chunks

    seen: set[str] = set()

    # ── Explicit clause / control IDs — exact lookup + descendant expansion ─
    exact_nodes: list[tuple[OntologyNode, float]] = []
    for clause_id in clauses:
        family = g.get_descendants(clause_id, include_self=True)
        if not family:
            logger.warning(f"OKF: clause '{clause_id}' not found in ontology — skipping")
            continue
        for node in family:
            if node.id not in seen:
                seen.add(node.id)
                exact_nodes.append((node, 1.0))

    # ── Topic keywords / free-text queries — hybrid lexical + semantic ──────
    # Upgraded from BM25-only search: pure keyword matching misses cases
    # where the client text and the ISO clause describe the same concept in
    # different words (e.g. "premises access control" vs "physical entry
    # controls") — zero shared tokens, but clearly the same requirement.
    # search_hybrid() adds semantic (embedding) similarity alongside BM25,
    # fused with the same weights already tuned for client-document hybrid
    # retrieval.
    lexical_nodes: list[tuple[OntologyNode, float]] = []
    search_terms = topics if topics else ([] if clauses else queries)
    if search_terms:
        remaining = max(budget - len(exact_nodes), 5)
        per_term  = max(remaining // max(len(search_terms), 1), 3)
        for term in search_terms:
            for node, score in g.search_hybrid(term, top_k=per_term):
                if node.id not in seen:
                    seen.add(node.id)
                    lexical_nodes.append((node, score))
        lexical_nodes.sort(key=lambda x: x[1], reverse=True)

    combined = exact_nodes + lexical_nodes[: max(budget - len(exact_nodes), 0)]

    # ── Nothing matched at all — last-resort hybrid pass over raw queries ───
    if not combined and queries:
        for term in queries:
            for node, score in g.search_hybrid(term, top_k=budget):
                if node.id not in seen:
                    seen.add(node.id)
                    combined.append((node, score))
        combined.sort(key=lambda x: x[1], reverse=True)
        combined = combined[:budget]

    logger.info(
        f"OKF retrieval: scope={scope} clauses={clauses} topics={topics} → "
        f"{len(exact_nodes)} exact + {max(len(combined) - len(exact_nodes), 0)} lexical "
        f"= {len(combined)} nodes (budget={budget})"
    )

    return [_node_to_chunk(node, score, g.standard) for node, score in combined]
