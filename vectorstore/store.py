"""

vectorstore/store.py

---------------------

Qdrant-based vector store for AuditLens.

Replaces FAISS with Qdrant local file-based storage — no server required.
 
Two stores:

  iso_store    — ISO standard documents (built once, frozen to disk)

  client_store — Client policy documents (appended/rebuilt on each upload)
 
Persistence: QdrantClient(path=...) writes a local embedded database.

             Same data directory survives restarts; Docker volume mounts it.
 
Qdrant collection config:

  Distance   : COSINE  (BGE embeddings are L2-normalised — cosine == dot product)

  Vector size: 1024    (EMBEDDING_DIM from settings)
 
QdrantStoreWrapper

  Thin wrapper around QdrantVectorStore that exposes:

    - similarity_search_with_score_by_vector()  → used by hybrid retrieval

    - get_all_documents()                       → used by BM25 retriever

  This keeps hybrid.py independent of Qdrant internals.

"""
 
from __future__ import annotations
 
from langchain_qdrant import QdrantVectorStore

from langchain_core.documents import Document

from qdrant_client import QdrantClient

from qdrant_client import models as qmodels
 
from config.settings import (

    QDRANT_ISO_DIR,

    QDRANT_CLIENT_DIR,

    ISO_COLLECTION,

    CLIENT_COLLECTION,

    EMBEDDING_DIM,

)

from chunking.splitter import Chunk

from embeddings.embedder import get_embedder

from utils.helpers import get_logger
 
logger = get_logger("auditlens.vectorstore")
 
# Qdrant payload key names — must match what langchain_qdrant uses internally

_CONTENT_KEY  = "page_content"

_METADATA_KEY = "metadata"
 
 
# ── Document conversion ────────────────────────────────────────────────────────
 
def chunks_to_langchain_docs(chunks: list[Chunk]) -> list[Document]:

    """Convert Chunk objects to LangChain Documents for Qdrant ingestion."""

    return [

        Document(

            page_content=chunk.enriched_text,

            metadata={**chunk.metadata, "_raw_text": chunk.text},

        )

        for chunk in chunks

    ]
 
 
# ── Qdrant store wrapper ───────────────────────────────────────────────────────
 
class QdrantStoreWrapper:

    """

    Thin wrapper around QdrantVectorStore.
 
    Exposes exactly the interface that hybrid.py needs:

      - similarity_search_with_score_by_vector(embedding, k) → list[tuple[Document, float]]

      - get_all_documents()                                  → list[Document]
 
    Keeps hybrid.py free of Qdrant-specific imports.

    """
 
    def __init__(

        self,

        qdrant_store: QdrantVectorStore,

        client: QdrantClient,

        collection_name: str,

    ):

        self._store           = qdrant_store

        self._client          = client

        self._collection_name = collection_name
 
    def similarity_search_with_score_by_vector(

        self,

        embedding: list[float],

        k: int = 20,

        **kwargs,

    ) -> list[tuple[Document, float]]:

        """

        Vector similarity search.

        Returns list of (Document, score) — score is cosine similarity in [0, 1].

        Higher = more relevant (opposite of FAISS L2 distance convention).

        Ranking order is the same, so RRF in hybrid.py is unaffected.

        """

        return self._store.similarity_search_with_score_by_vector(

            embedding=embedding, k=k, **kwargs

        )
 
    def get_all_documents(self) -> list[Document]:

        """

        Scroll the entire Qdrant collection and return all Documents.

        Used by hybrid.py to build the BM25 retriever.

        Batches in pages of 200 to avoid memory spikes on large stores.

        """

        all_docs: list[Document] = []

        offset = None
 
        while True:

            results, next_offset = self._client.scroll(

                collection_name=self._collection_name,

                limit=200,

                offset=offset,

                with_payload=True,

                with_vectors=False,

            )
 
            for point in results:

                payload = point.payload or {}

                content  = payload.get(_CONTENT_KEY, "")

                metadata = payload.get(_METADATA_KEY, {})

                if content:

                    all_docs.append(Document(page_content=content, metadata=metadata))
 
            if next_offset is None:

                break

            offset = next_offset
 
        return all_docs
 
 
# ── Lock-guard wrapper ──────────────────────────────────────────────────────────
 
def _get_client_with_lock_guard(path, purpose: str) -> QdrantClient:

    """

    Wrap QdrantClient(path=...) with a clearer error when the local storage

    folder is already locked by another process.
 
    Qdrant's embedded/local mode takes an exclusive file lock on its storage

    directory — if more than one `python app.py` / gradio process is running

    against the SAME data/qdrant_client (or qdrant_iso) folder (e.g. an old

    process left running in another terminal, or two tabs each having

    started their own server), the second one fails with "already accessed

    by another instance of Qdrant client." This is a process-level conflict,

    not data corruption — stopping the duplicate process and retrying

    resolves it.

    """

    try:

        return QdrantClient(path=str(path))

    except Exception as e:

        if "already accessed by another instance" in str(e):

            raise RuntimeError(

                f"{purpose}: the storage folder at {path} is locked by another "

                f"running AuditLens process. Find and stop the duplicate process "

                f"(e.g. `ps aux | grep app.py` then `kill <pid>`, or close the "

                f"extra terminal/tab running the server) and try again — only "

                f"one AuditLens server process can use this folder at a time."

            ) from e

        raise
 
 
# ── Helpers ────────────────────────────────────────────────────────────────────
 
def _collection_exists(client: QdrantClient, name: str) -> bool:

    """Safe collection existence check across qdrant-client versions."""

    try:

        return client.collection_exists(name)

    except Exception:

        # Older clients: check via get_collections

        collections = client.get_collections().collections

        return any(c.name == name for c in collections)
 
 
def _create_collection(client: QdrantClient, name: str) -> None:

    """Create a Qdrant collection with cosine similarity and BGE vector size."""

    client.create_collection(

        collection_name=name,

        vectors_config=qmodels.VectorParams(

            size=EMBEDDING_DIM,

            distance=qmodels.Distance.COSINE,

        ),

    )

    logger.info(f"Qdrant collection created: '{name}' (dim={EMBEDDING_DIM}, cosine)")
 
 
def _build_qdrant_store(

    client: QdrantClient,

    collection_name: str,

    docs: list[Document],

) -> QdrantVectorStore:

    """

    Create a QdrantVectorStore and ingest documents in one call.

    langchain_qdrant batches the upserts internally.

    """

    store = QdrantVectorStore(

        client=client,

        collection_name=collection_name,

        embedding=get_embedder(),

        content_payload_key=_CONTENT_KEY,

        metadata_payload_key=_METADATA_KEY,

    )

    store.add_documents(docs)

    return store
 
 
# ── ISO store ──────────────────────────────────────────────────────────────────
 
class ISOVectorStore:

    """

    Persistent Qdrant store for ISO standard documents.

    Built once from ISO PDFs; frozen thereafter.

    Subsequent runs skip re-ingestion and load from disk.

    """
 
    def __init__(self):

        self._client:  QdrantClient        | None = None

        self._wrapper: QdrantStoreWrapper  | None = None

        QDRANT_ISO_DIR.mkdir(parents=True, exist_ok=True)
 
    def _get_client(self) -> QdrantClient:

        if self._client is None:

            self._client = _get_client_with_lock_guard(QDRANT_ISO_DIR, "ISO store")

        return self._client
 
    def is_built(self) -> bool:

        """True if the ISO collection exists and contains at least one vector."""

        try:

            client = self._get_client()

            if not _collection_exists(client, ISO_COLLECTION):

                return False

            return client.count(ISO_COLLECTION).count > 0

        except Exception as e:

            logger.warning(f"ISO is_built check failed: {e}")

            return False
 
    def count(self) -> int:

        """Return the number of vectors in the ISO collection."""

        try:

            return self._get_client().count(ISO_COLLECTION).count

        except Exception:

            return 0
 
    def load(self) -> QdrantStoreWrapper:

        """

        Load the ISO store from disk.

        Caches the wrapper — subsequent calls return the same instance.

        """

        if self._wrapper is not None:

            return self._wrapper
 
        client = self._get_client()

        if not _collection_exists(client, ISO_COLLECTION):

            raise RuntimeError(

                "ISO Qdrant store not built. Run `python main.py --ingest-iso` first."

            )
 
        qdrant_store = QdrantVectorStore(

            client=client,

            collection_name=ISO_COLLECTION,

            embedding=get_embedder(),

            content_payload_key=_CONTENT_KEY,

            metadata_payload_key=_METADATA_KEY,

        )

        count = client.count(ISO_COLLECTION).count

        logger.info(f"ISO Qdrant store loaded — {count} vectors")
 
        self._wrapper = QdrantStoreWrapper(qdrant_store, client, ISO_COLLECTION)

        return self._wrapper
 
    def build(self, chunks: list[Chunk]) -> QdrantStoreWrapper:

        """

        Build the ISO Qdrant store from chunks.

        Wipes any existing collection first (idempotent rebuild).

        """

        logger.info(f"Building ISO Qdrant store from {len(chunks)} chunks")
 
        # Invalidate cached wrapper and client

        self._wrapper = None

        self._client  = None
 
        client = self._get_client()
 
        # Wipe existing collection

        if _collection_exists(client, ISO_COLLECTION):

            client.delete_collection(ISO_COLLECTION)

            logger.debug(f"Dropped existing Qdrant collection: '{ISO_COLLECTION}'")
 
        _create_collection(client, ISO_COLLECTION)
 
        docs         = chunks_to_langchain_docs(chunks)

        qdrant_store = _build_qdrant_store(client, ISO_COLLECTION, docs)
 
        actual_count = client.count(ISO_COLLECTION).count

        logger.info(

            f"ISO Qdrant store built — {actual_count} vectors "

            f"persisted to {QDRANT_ISO_DIR}"

        )
 
        self._wrapper = QdrantStoreWrapper(qdrant_store, client, ISO_COLLECTION)

        return self._wrapper
 
    def get_or_build(self, chunks: list[Chunk] | None = None) -> QdrantStoreWrapper:

        if self.is_built():

            return self.load()

        if chunks is None:

            raise ValueError("ISO store not built and no chunks provided.")

        return self.build(chunks)
 
 
# ── Client store ───────────────────────────────────────────────────────────────
 
class ClientVectorStore:

    """

    Qdrant store for client policy documents.

    Supports both append (add_chunks) and full rebuild (rebuild).
 
    Default pipeline uses add_chunks — new uploads accumulate without

    wiping previous client policy embeddings.

    Call rebuild() explicitly to start fresh.

    """
 
    def __init__(self):

        self._client:  QdrantClient        | None = None

        self._wrapper: QdrantStoreWrapper  | None = None

        QDRANT_CLIENT_DIR.mkdir(parents=True, exist_ok=True)
 
    def _get_client(self) -> QdrantClient:

        if self._client is None:

            self._client = _get_client_with_lock_guard(QDRANT_CLIENT_DIR, "Client store")

        return self._client
 
    def is_built(self) -> bool:

        """True if the client collection exists and contains vectors."""

        try:

            client = self._get_client()

            if not _collection_exists(client, CLIENT_COLLECTION):

                return False

            return client.count(CLIENT_COLLECTION).count > 0

        except Exception as e:

            logger.warning(f"Client is_built check failed: {e}")

            return False
 
    def count(self) -> int:

        try:

            return self._get_client().count(CLIENT_COLLECTION).count

        except Exception:

            return 0
 
    def load(self) -> QdrantStoreWrapper | None:

        """

        Load client store if the collection exists, else return None.

        Caches the wrapper.

        """

        if self._wrapper is not None:

            return self._wrapper
 
        client = self._get_client()

        if not _collection_exists(client, CLIENT_COLLECTION):

            return None
 
        try:

            qdrant_store = QdrantVectorStore(

                client=client,

                collection_name=CLIENT_COLLECTION,

                embedding=get_embedder(),

                content_payload_key=_CONTENT_KEY,

                metadata_payload_key=_METADATA_KEY,

            )

            count = client.count(CLIENT_COLLECTION).count

            logger.info(f"Client Qdrant store loaded — {count} vectors")

            self._wrapper = QdrantStoreWrapper(qdrant_store, client, CLIENT_COLLECTION)

            return self._wrapper

        except Exception as e:

            logger.warning(f"Could not load client store: {e}")

            return None
 
    def rebuild(self, chunks: list[Chunk]) -> QdrantStoreWrapper:

        """

        Wipe and rebuild the client collection from scratch.

        Use when starting a completely fresh audit session.

        """

        logger.info(f"Rebuilding client Qdrant store from {len(chunks)} chunks")
 
        self._wrapper = None

        self._client  = None
 
        client = self._get_client()
 
        if _collection_exists(client, CLIENT_COLLECTION):

            client.delete_collection(CLIENT_COLLECTION)

            logger.debug(f"Dropped existing Qdrant collection: '{CLIENT_COLLECTION}'")
 
        _create_collection(client, CLIENT_COLLECTION)
 
        docs         = chunks_to_langchain_docs(chunks)

        qdrant_store = _build_qdrant_store(client, CLIENT_COLLECTION, docs)
 
        count = client.count(CLIENT_COLLECTION).count

        logger.info(f"Client Qdrant store rebuilt — {count} vectors")
 
        self._wrapper = QdrantStoreWrapper(qdrant_store, client, CLIENT_COLLECTION)

        return self._wrapper
 
    def add_chunks(self, chunks: list[Chunk]) -> QdrantStoreWrapper:

        """

        Append new chunks to the existing client collection.

        Creates the collection if it doesn't exist yet.

        Invalidates the cached wrapper so load() reflects new vectors.

        """

        logger.info(f"Adding {len(chunks)} chunks to client Qdrant store")
 
        # Invalidate cache — new vectors will change the store state

        self._wrapper = None
 
        client = self._get_client()

        docs   = chunks_to_langchain_docs(chunks)
 
        if not _collection_exists(client, CLIENT_COLLECTION):

            # First upload — create collection

            _create_collection(client, CLIENT_COLLECTION)

            qdrant_store = _build_qdrant_store(client, CLIENT_COLLECTION, docs)

        else:

            # Append to existing collection

            qdrant_store = QdrantVectorStore(

                client=client,

                collection_name=CLIENT_COLLECTION,

                embedding=get_embedder(),

                content_payload_key=_CONTENT_KEY,

                metadata_payload_key=_METADATA_KEY,

            )

            qdrant_store.add_documents(docs)
 
        total = client.count(CLIENT_COLLECTION).count

        logger.info(f"Client Qdrant store updated — total {total} vectors")
 
        self._wrapper = QdrantStoreWrapper(qdrant_store, client, CLIENT_COLLECTION)

        return self._wrapper
 
 
# ── Module-level singletons ────────────────────────────────────────────────────
 
iso_store    = ISOVectorStore()

client_store = ClientVectorStore()
 