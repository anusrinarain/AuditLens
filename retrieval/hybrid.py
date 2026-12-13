"""
retrieval/hybrid.py
--------------------
Hybrid Retrieval combining BM25 (keyword) and Vector (semantic) search.
Works with QdrantStoreWrapper objects from vectorstore/store.py.

Change from FAISS version:
  - `build_bm25_retriever` now calls store.get_all_documents() instead of
    accessing store.docstore._dict.values() (FAISS-internal API).
  - Type hint for `store` updated from FAISS to QdrantStoreWrapper.
  - Everything else — RRF fusion, reranking interface — is unchanged.
"""

from __future__ import annotations

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from config.settings import RETRIEVAL_TOP_K, BM25_WEIGHT, VECTOR_WEIGHT
from embeddings.embedder import embed_query
from utils.helpers import get_logger

logger = get_logger("auditlens.retrieval")


def reciprocal_rank_fusion(
    bm25_results: list[Document],
    vector_results: list[tuple[Document, float]],
    k: int = 60,
) -> list[tuple[Document, float]]:
    scores:  dict[str, float]    = {}
    doc_map: dict[str, Document] = {}

    for rank, doc in enumerate(bm25_results):
        doc_id = _doc_id(doc)
        doc_map[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0.0) + BM25_WEIGHT * (1.0 / (k + rank + 1))

    for rank, (doc, _) in enumerate(vector_results):
        doc_id = _doc_id(doc)
        doc_map[doc_id] = doc
        scores[doc_id] = scores.get(doc_id, 0.0) + VECTOR_WEIGHT * (1.0 / (k + rank + 1))

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(doc_map[did], score) for did, score in ranked]


def _doc_id(doc: Document) -> str:
    return str(hash(doc.page_content[:200]))


def build_bm25_retriever(store, top_k: int) -> BM25Retriever | None:
    """
    Build a BM25Retriever from breadcrumb and leaf chunks only.

    Rollup chunks are excluded from BM25 — they are too long and would
    dominate keyword scores, crowding out precise leaf chunks.
    Breadcrumb chunks are ideal for BM25: compact, keyword-rich, one per clause.
    Leaf chunks are included for fine-grained keyword matching.
    """
    try:
        all_docs = store.get_all_documents()
        if not all_docs:
            logger.warning("BM25: no documents found in store")
            return None

        # Filter to breadcrumb + leaf only — exclude rollup chunks
        bm25_docs = [
            d for d in all_docs
            if d.metadata.get("chunk_type", "leaf") in ("breadcrumb", "leaf")
        ]

        # Fall back to all docs if no typed chunks (e.g. old flat-chunked store)
        if not bm25_docs:
            logger.debug("BM25: no typed chunks found, using all docs")
            bm25_docs = all_docs

        retriever = BM25Retriever.from_documents(bm25_docs, k=top_k)
        logger.debug(
            f"BM25 retriever built from {len(bm25_docs)}/{len(all_docs)} docs "
            f"(breadcrumb+leaf only)"
        )
        return retriever
    except Exception as e:
        logger.warning(f"BM25 retriever build failed: {e}")
        return None


def hybrid_retrieve(
    query: str,
    store,              # QdrantStoreWrapper
    top_k: int = RETRIEVAL_TOP_K,
) -> list[tuple[Document, float]]:
    if store is None:
        logger.warning("hybrid_retrieve called with None store")
        return []

    # Vector search via Qdrant
    query_vector   = embed_query(query)
    vector_results = store.similarity_search_with_score_by_vector(
        embedding=query_vector, k=top_k
    )

    # BM25 keyword search
    bm25_retriever = build_bm25_retriever(store, top_k)
    bm25_results   = bm25_retriever.invoke(query) if bm25_retriever else []

    # RRF fusion — uses rank position only, score magnitude doesn't matter
    fused = reciprocal_rank_fusion(bm25_results, vector_results)
    return fused[:top_k]

def _clause_affinity_boost(
    results: list[tuple[Document, float]],
    target_clauses: list[str],
    boost: float = 0.15,
) -> list[tuple[Document, float]]:
    """
    Boost scores of ISO chunks whose metadata clause matches the target clauses.
    Reduces ranking of off-topic fragments (e.g. 7.5.3 fragment for A.7.1 query).
    Only applied when target_clauses is non-empty.
    """
    if not target_clauses:
        return results

    def _prefixes(clause: str) -> set[str]:
        parts = clause.upper().split(".")
        return {".".join(parts[:i]) for i in range(1, len(parts) + 1)}

    target_prefixes: set[str] = set()
    for c in target_clauses:
        target_prefixes |= _prefixes(c)

    boosted = []
    for doc, score in results:
        meta_clause = doc.metadata.get("clause", "").upper()
        if meta_clause:
            if _prefixes(meta_clause) & target_prefixes:
                score = min(1.0, score + boost)
        boosted.append((doc, score))

    boosted.sort(key=lambda x: x[1], reverse=True)
    return boosted


def retrieve_for_audit(
    query: str,
    iso_store,
    client_store,
    top_k: int = RETRIEVAL_TOP_K,
    target_clauses: list[str] | None = None,
) -> dict[str, list[tuple[Document, float]]]:
    """Hybrid retrieval with optional ISO clause affinity boost."""
    iso_results    = hybrid_retrieve(query, iso_store,    top_k)
    client_results = hybrid_retrieve(query, client_store, top_k)

    if target_clauses:
        iso_results = _clause_affinity_boost(iso_results, target_clauses)
        logger.info(f"Clause affinity boost applied: {target_clauses}")

    logger.info(
        f"Retrieved {len(iso_results)} ISO + {len(client_results)} client candidates"
    )
    print("retrieve_for_audit fn called")
    return {"iso": iso_results, "client": client_results}