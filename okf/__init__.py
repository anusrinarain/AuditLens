"""
okf/
-----
Ontology Knowledge Framework (OKF) — structured, symbolic retrieval for
ISO/IEC 27001:2022, replacing embedding-based RAG for the ISO side of
AuditLens.

Why OKF instead of RAG here:
  ISO 27001 is a fixed, well-defined hierarchy (clauses -> sub-clauses ->
  Annex A controls), not arbitrary free text. A JSON-backed ontology graph
  with exact ID lookup + BM25 lexical search is more precise and fully
  deterministic for this kind of source — no embeddings, no vector store,
  no reranker required.

Client policy documents remain on hybrid vector+BM25 retrieval
(retrieval/hybrid.py + reranking/reranker.py) since they are arbitrary
free-text PDFs with no fixed ontology.

Modules:
    ontology.py  — loads the ISO JSON into a node graph (parent/child
                   traversal + BM25 lexical index over node text)
    retriever.py — okf_retrieve_for_audit(): the public entry point that
                   consumes llm/query_interpreter.py output and returns
                   chunks in the same dict schema reranking/reranker.py
                   produces, so prompts/builder.py needs no changes.
"""

from okf.ontology import OntologyGraph, OntologyNode, get_ontology
from okf.retriever import okf_retrieve_for_audit

__all__ = [
    "OntologyGraph",
    "OntologyNode",
    "get_ontology",
    "okf_retrieve_for_audit",
]
