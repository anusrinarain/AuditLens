"""

okf/ontology.py

-----------------

Loads data/framework/iso27001_2022.json into an in-memory ontology graph.
 
Each clause / Annex A control becomes an OntologyNode with:

  - id, type, title

  - parent_id / parent_title  (single-level hierarchy in the source JSON:

    e.g. A.8.1's parent is A.8, 6.1.1's parent is 6)

  - requirements, keywords, audit_questions

  - children — populated by a second pass once all nodes are loaded, so

    "A.8" naturally resolves to all A.8.1 .. A.8.34 controls (and likewise

    every normative parent clause resolves to its numbered sub-clauses).
 
No embeddings, no vector store. Two lookup paths:

  1. Exact ID lookup            — O(1) dict access, zero ranking uncertainty.

  2. BM25 lexical search        — rank_bm25 over id + title + requirements +

     keywords + audit_questions, tokenised with a simple lowercase word

     splitter. No new dependency: rank-bm25 is already in requirements.txt

     (it's what langchain_community.BM25Retriever uses under the hood for

     the client-document path in retrieval/hybrid.py).
 
The graph is a process-wide singleton (get_ontology()) — loaded once,

reused across every audit call, same pattern as reranking/reranker.py's

singleton CrossEncoder.

"""
 
from __future__ import annotations
 
import json

import re

from dataclasses import dataclass, field

from pathlib import Path
 
import numpy as np

from rank_bm25 import BM25Okapi
 
from config.settings import FRAMEWORK_DIR, BM25_WEIGHT, VECTOR_WEIGHT

from embeddings.embedder import embed_texts

from utils.helpers import get_logger, clean_text
 
logger = get_logger("auditlens.okf")
 
ONTOLOGY_JSON = FRAMEWORK_DIR / "iso27001_2022.json"
 
_TOKEN_RE = re.compile(r"[a-z0-9]+")
 
 
def _tokenize(text: str) -> list[str]:

    return _TOKEN_RE.findall(text.lower())
 
 
# ── Node ──────────────────────────────────────────────────────────────────────
 
@dataclass

class OntologyNode:

    id:              str

    type:            str

    title:           str

    parent_id:       str

    parent_title:    str

    requirements:    list[str] = field(default_factory=list)

    keywords:        list[str] = field(default_factory=list)

    audit_questions: list[str] = field(default_factory=list)

    children:        list[str] = field(default_factory=list)  # populated post-load
 
    @property

    def requirement_text(self) -> str:

        return clean_text(" ".join(self.requirements))
 
    @property

    def search_text(self) -> str:

        """Combined text used to build the BM25 lexical index for this node."""

        parts = [

            self.id,

            self.title,

            self.requirement_text,

            " ".join(self.keywords),

            " ".join(self.audit_questions),

        ]

        return clean_text(" ".join(p for p in parts if p))
 
 
# ── Graph ─────────────────────────────────────────────────────────────────────
 
class OntologyGraph:

    """Symbolic ISO 27001:2022 ontology: node graph + BM25 lexical index."""
 
    def __init__(self, json_path: str | Path = ONTOLOGY_JSON):

        self.json_path: Path = Path(json_path)

        self.nodes: dict[str, OntologyNode] = {}

        self.order: list[str] = []           # deterministic full-audit traversal order

        self.standard: str = "ISO/IEC 27001:2022"
 
        self._bm25: BM25Okapi | None = None

        self._bm25_ids: list[str] = []

        # Built lazily on first search_semantic/search_hybrid call, not at

        # load() time — scope="full" and scope="clause" audits never need

        # semantic search (they use exact lookup / return everything), so

        # there's no reason to pay the embedding cost for runs that never

        # touch it. See _ensure_embedding_index().

        self._node_embeddings: np.ndarray | None = None

        self._children_by_parent: dict[str, list[str]] = {}  # parent_id -> [child ids], even

                                                                # when parent_id has no node of its

                                                                # own (e.g. "A.8" groups A.8.1..A.8.34

                                                                # but is not itself an entry in the JSON)

        self._loaded = False
 
    def exists(self) -> bool:

        return self.json_path.exists()
 
    def load(self) -> "OntologyGraph":

        """Parse the JSON, build nodes, wire up parent/child links, build BM25 index."""

        if self._loaded:

            return self

        if not self.exists():

            raise FileNotFoundError(

                f"OKF ontology JSON not found: {self.json_path}\n"

                f"Expected the ISO 27001:2022 structured JSON at this path."

            )
 
        with open(self.json_path, encoding="utf-8-sig") as f:  # utf-8-sig strips BOM if present

            data = json.load(f)
 
        self.standard = data.get("standard", "ISO/IEC 27001:2022")
 
        for section in ("clauses", "annex_a"):

            for entry in data.get(section, []):

                node = self._entry_to_node(entry)

                if node.id:

                    self.nodes[node.id] = node

                    self.order.append(node.id)
 
        # Second pass: wire parent -> children now that every node exists.

        # Built from EVERY entry's parent_id, regardless of whether that

        # parent_id itself has a node — the JSON only has leaf entries like

        # "A.8.1".."A.8.34" (parent_id "A.8") and "6.1.1" (parent_id "6");

        # "A.8" and "6" are virtual group IDs with no entry of their own, but

        # users legitimately ask for "A.8" meaning "all A.8.x controls".

        for node in self.nodes.values():

            if node.parent_id and node.parent_id in self.nodes:

                self.nodes[node.parent_id].children.append(node.id)

            if node.parent_id:

                self._children_by_parent.setdefault(node.parent_id, []).append(node.id)
 
        self._build_bm25_index()

        self._loaded = True

        logger.info(

            f"OKF ontology loaded: {len(self.nodes)} nodes "

            f"({self.standard}) from {self.json_path.name}"

        )

        return self
 
    @staticmethod

    def _entry_to_node(entry: dict) -> OntologyNode:

        return OntologyNode(

            id=entry.get("id", "").strip(),

            type=entry.get("type", "clause"),

            title=entry.get("title", "").strip(),

            parent_id=entry.get("parent_id", "").strip(),

            parent_title=entry.get("parent_title", "").strip(),

            requirements=list(entry.get("requirements", []) or []),

            keywords=list(entry.get("keywords", []) or []),

            audit_questions=list(entry.get("audit_questions", []) or []),

        )
 
    def _build_bm25_index(self) -> None:

        self._bm25_ids = list(self.order)

        corpus = [_tokenize(self.nodes[nid].search_text) for nid in self._bm25_ids]

        self._bm25 = BM25Okapi(corpus) if corpus else None
 
    # ── Lookup ──────────────────────────────────────────────────────────────
 
    @staticmethod

    def normalize_id(clause_id: str) -> str:

        """'a.8.1' -> 'A.8.1', ' 4.1 ' -> '4.1'."""

        c = clause_id.strip().upper()

        if c.startswith("A") and not c.startswith("A."):

            c = "A." + c[1:].lstrip(".")

        return c
 
    def get_node(self, clause_id: str) -> OntologyNode | None:

        """Exact O(1) node lookup by clause/control ID."""

        return self.nodes.get(self.normalize_id(clause_id))
 
    def get_descendants(self, clause_id: str, include_self: bool = True) -> list[OntologyNode]:

        """

        Return a node and every descendant beneath it, breadth-first.
 
        Handles two cases:

          1. clause_id is a real node (e.g. "4.1", "A.5.1") — returns that

             node plus any of its own children (rare in this dataset, but

             supported for deeper hierarchies).

          2. clause_id is a "virtual" group ID that groups other nodes via

             their parent_id but has no entry of its own in the JSON — e.g.

             "A.8" groups A.8.1..A.8.34, "6" groups 6.1.1/6.1.2/6.1.3.

             In this case include_self is a no-op (there is no such node to

             include) and every node whose parent_id == clause_id is

             returned.
 
        e.g. get_descendants("A.8") -> [A.8.1, A.8.2, ..., A.8.34]

             get_descendants("6")   -> [6.1.1, 6.1.2, 6.1.3]
 
        This ancestor/descendant traversal is the one thing pure vector RAG

        cannot do cleanly — OKF gets it for free from the graph structure.

        """

        norm = self.normalize_id(clause_id)

        node = self.nodes.get(norm)
 
        result: list[OntologyNode] = [node] if (node and include_self) else []

        seen: set[str] = {node.id} if node else set()
 
        queue: list[str] = list(node.children) if node else []

        queue.extend(self._children_by_parent.get(norm, []))
 
        while queue:

            nid = queue.pop(0)

            if nid in seen:

                continue

            seen.add(nid)

            child = self.nodes.get(nid)

            if child:

                result.append(child)

                queue.extend(child.children)

                queue.extend(self._children_by_parent.get(child.id, []))
 
        return result
 
    def all_nodes(self) -> list[OntologyNode]:

        """Every node in deterministic (source-JSON) order — used for full audits."""

        return [self.nodes[nid] for nid in self.order]
 
    def search(self, query: str, top_k: int = 5) -> list[tuple[OntologyNode, float]]:

        """

        BM25 lexical search over all nodes' combined text.

        Returns (node, normalized_score) pairs, score in (0, 1], best first.

        """

        if not self._bm25 or not query or not query.strip():

            return []

        tokens = _tokenize(query)

        if not tokens:

            return []
 
        scores = self._bm25.get_scores(tokens)

        ranked = sorted(zip(self._bm25_ids, scores), key=lambda x: x[1], reverse=True)
 
        top = [(nid, s) for nid, s in ranked[:top_k] if s > 0]

        if not top:

            return []

        max_score = top[0][1]

        return [(self.nodes[nid], s / max_score) for nid, s in top]
 
    def _ensure_embedding_index(self) -> None:

        """

        Lazily embed every node's search_text for semantic (vector) search.

        Only built the first time search_semantic/search_hybrid is actually

        called — scope="full" audits return every node deterministically and

        scope="clause" audits use exact ID lookup, so neither ever needs

        this, and there's no reason to pay the embedding cost for runs that

        don't touch it.

        """

        if self._node_embeddings is not None:

            return

        texts = [self.nodes[nid].search_text for nid in self._bm25_ids]

        if not texts:

            self._node_embeddings = np.zeros((0, 0))

            return

        vectors = embed_texts(texts)

        self._node_embeddings = np.array(vectors)

        logger.info(f"OKF semantic index built — {len(texts)} node embeddings")
 
    def search_semantic(self, query: str, top_k: int = 5) -> list[tuple[OntologyNode, float]]:

        """

        Embedding-based semantic search over all nodes' combined text.
 
        Catches topically-relevant clauses that share no keywords with the

        query — e.g. a client section about "premises access control" has

        zero lexical overlap with an ISO node about "physical entry", but

        they describe the same concept. BM25 alone (search()) misses this

        entirely since it only matches on shared tokens.
 
        Returns (node, cosine_similarity) pairs, best first. Embeddings are

        assumed pre-normalised (same BGE convention used everywhere else in

        this codebase — see vectorstore/store.py and

        validation/hallucination_guard.py), so a plain dot product gives

        cosine similarity directly.

        """

        if not query or not query.strip():

            return []

        self._ensure_embedding_index()

        if self._node_embeddings is None or self._node_embeddings.size == 0:

            return []
 
        query_vec = np.array(embed_texts([query])[0])

        scores = self._node_embeddings @ query_vec

        ranked_idx = np.argsort(scores)[::-1][:top_k]
 
        return [

            (self.nodes[self._bm25_ids[i]], float(scores[i]))

            for i in ranked_idx if scores[i] > 0

        ]
 
    def search_hybrid(

        self,

        query: str,

        top_k: int = 5,

        bm25_weight: float = BM25_WEIGHT,

        vector_weight: float = VECTOR_WEIGHT,

    ) -> list[tuple[OntologyNode, float]]:

        """

        Combine BM25 lexical search with semantic vector search over the

        ontology — the same style of hybrid retrieval already used for

        client documents (retrieval/hybrid.py), now applied to the ISO

        side too, so keyword search and meaning-based search both get a

        chance to surface the right clause.
 
        Fused with the SAME weights already tuned for client-document

        hybrid retrieval (config.settings.BM25_WEIGHT / VECTOR_WEIGHT)

        rather than inventing new ISO-specific weights — keeps both

        retrieval paths tuned consistently instead of drifting apart.
 
        Each side is normalised to [0, 1] independently (by its own top

        score) before fusing, since BM25 scores and cosine similarities

        live on different scales and aren't directly comparable.

        """

        lexical  = self.search(query, top_k=max(top_k * 3, 10))

        semantic = self.search_semantic(query, top_k=max(top_k * 3, 10))
 
        def _normalize(pairs: list[tuple[OntologyNode, float]]) -> dict[str, float]:

            if not pairs:

                return {}

            max_score = pairs[0][1] or 1.0

            return {node.id: score / max_score for node, score in pairs}
 
        lex_scores = _normalize(lexical)

        sem_scores = _normalize(semantic)
 
        all_ids = set(lex_scores) | set(sem_scores)

        fused = {

            nid: bm25_weight * lex_scores.get(nid, 0.0) + vector_weight * sem_scores.get(nid, 0.0)

            for nid in all_ids

        }
 
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]

        return [(self.nodes[nid], score) for nid, score in ranked if score > 0]
 
 
# ── Singleton accessor ──────────────────────────────────────────────────────────
 
_graph: OntologyGraph | None = None
 
 
def get_ontology() -> OntologyGraph:

    """Process-wide OntologyGraph singleton — parsed once, reused everywhere."""

    global _graph

    if _graph is None:

        _graph = OntologyGraph()

    if not _graph._loaded:

        _graph.load()

    return _graph
 