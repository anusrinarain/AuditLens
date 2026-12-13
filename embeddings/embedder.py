"""
embeddings/embedder.py
-----------------------
Embedding generation using BAAI/bge-large-en-v1.5 (1024-dim).
 
Uses sentence-transformers directly — more reliable than langchain_huggingface
which has caused silent fallback-to-MiniLM issues.
 
Install: pip install sentence-transformers
"""
 
from __future__ import annotations
 
from config.settings import EMBEDDING_MODEL, EMBEDDING_DIM
from utils.helpers import get_logger
 
logger = get_logger("auditlens.embeddings")
 
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
 
_embedder = None
 
 
def get_embedder():
    """
    Return a LangChain-compatible embedding wrapper around SentenceTransformer.
    Always uses EMBEDDING_MODEL from settings — never falls back to a default.
    Raises ImportError with clear install instructions if sentence-transformers missing.
    """
    global _embedder
    if _embedder is not None:
        return _embedder
 
    # Fail loudly if missing — never silently fall back to MiniLM
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers is not installed.\n"
            "Run: pip install sentence-transformers\n"
            "This is required to load the BGE embedding model."
        )
 
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
        logger.info(f"Loading embedding model via langchain_huggingface: {EMBEDDING_MODEL}")
        embedder = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
    except ImportError:
        # langchain_huggingface not installed — wrap SentenceTransformer directly
        logger.warning("langchain_huggingface not found — using SentenceTransformerEmbeddings wrapper")
        from langchain_community.embeddings import HuggingFaceEmbeddings
        embedder = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
        )
 
    # Dimension sanity check — catch wrong model before touching ChromaDB
    test_vec = embedder.embed_query("dimension check")
    actual_dim = len(test_vec)
    if actual_dim != EMBEDDING_DIM:
        raise RuntimeError(
            f"WRONG EMBEDDING DIMENSION: expected {EMBEDDING_DIM}, got {actual_dim}.\n"
            f"Model loaded: {EMBEDDING_MODEL}\n"
            f"Delete data/qdrant_iso and data/qdrant_client then retry."
        )
 
    logger.info(f"Embedding model ready — model={EMBEDDING_MODEL}, dim={actual_dim}")
    _embedder = embedder
    return _embedder
 
 
def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed document texts for storage (no query prefix)."""
    if not texts:
        return []
    return get_embedder().embed_documents(texts)
 
 
def embed_query(query: str) -> list[float]:
    """Embed a retrieval query with BGE prefix."""
    return get_embedder().embed_query(BGE_QUERY_PREFIX + query)
 
 