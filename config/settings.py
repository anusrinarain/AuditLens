"""

config/settings.py

------------------

Central configuration for AuditLens.

All paths, model names, thresholds, and tuning parameters live here.

Import this everywhere — never hardcode values in other modules.

"""

import os

from pathlib import Path

# ── Project root ─────────────────────────────────────────────────────────────

ROOT_DIR = Path(__file__).resolve().parent.parent

# ── Persistent storage paths ─────────────────────────────────────────────────

DATA_DIR          = ROOT_DIR / "data"

ISO_PDF_DIR       = DATA_DIR / "iso_pdfs"

CLIENT_PDF_DIR    = DATA_DIR / "client_pdfs"

# NOTE: fixed a pre-existing path bug — this used to point at "frameworks"

# (plural), an empty directory, while the actual iso27001_2022.json has

# always lived in "framework" (singular). That mismatch meant

# ingestion/framework_loader.get_all_clause_ids() silently returned []

# and the OKF ontology JSON would never have been found either.

FRAMEWORK_DIR     = DATA_DIR / "framework"    # structured JSON knowledge bases (OKF ontology)

FRAMEWORKS_DIR    = FRAMEWORK_DIR             # alias kept for backward compatibility

QDRANT_ISO_DIR    = DATA_DIR / "qdrant_iso"      # legacy — no longer built/read once OKF is active

QDRANT_CLIENT_DIR = DATA_DIR / "qdrant_client"   # replaces chroma_client

REPORTS_DIR     = DATA_DIR / "reports"

HISTORY_DIR     = DATA_DIR / "history"

# Create all dirs on import — safe to call multiple times

for _d in [ISO_PDF_DIR, CLIENT_PDF_DIR, QDRANT_ISO_DIR,

           QDRANT_CLIENT_DIR, REPORTS_DIR, HISTORY_DIR, FRAMEWORK_DIR]:

    _d.mkdir(parents=True, exist_ok=True)

# ── Embedding model ───────────────────────────────────────────────────────────

# Do NOT change without approval — all Qdrant stores must be rebuilt if changed

EMBEDDING_MODEL = "BAAI/bge-large-en-v1.5"

EMBEDDING_DIM   = 1024   # bge-large output dimension

# ── Reranker model ────────────────────────────────────────────────────────────

# Do NOT change without approval

RERANKER_MODEL  = "BAAI/bge-reranker-base"

# ── Qdrant collection names ───────────────────────────────────────────────────

ISO_COLLECTION    = "iso_documents"

CLIENT_COLLECTION = "client_documents"

# ── Chunking parameters ───────────────────────────────────────────────────────

CHUNK_SIZE           = 2500   # max chars before sub-splitting a leaf or rollup

CHUNK_OVERLAP        = 420    # overlap chars between sub-split windows

SECTION_SIZE_LIMIT   = 4000   # rollup text <= this stays as ONE chunk (no sub-split)

# ── Stub filters (two-pass) ───────────────────────────────────────────────────

# Pass 1 — record level: drop raw PageRecords that are headers/page-numbers/stubs

MIN_RECORD_CHARS     = 40    # raw record must be >= this to enter the clause tree

# Pass 2 — chunk level: drop produced Chunks whose body text is still too short

MIN_CHUNK_BODY_CHARS = 40    # produced chunk body must be >= this to be stored
                              # LOWERED from 120 — group_into_sections() already
                              # creates a new section per sub-clause (2.9.1, 2.9.2,
                              # ...), so a real one-sentence clause is often
                              # 60-100 chars on its own. 120 was calibrated for a
                              # coarser rollup-style chunk granularity and was
                              # discarding genuine short clauses along with actual
                              # junk (page numbers, bare titles) — confirmed when
                              # chunk count dropped 201→78 on a real client doc,
                              # far more than the handful of true stubs a document
                              # this size would have. 40 chars still kills page
                              # numbers ("Page 3 of 6" = 11 chars) and bare titles
                              # ("Physical & Environmental Security Policy" is
                              # borderline but caught by the page-artifact regex
                              # or record-level checks instead) while keeping
                              # short real sentences intact.

# ── Retrieval parameters (client documents — hybrid vector+BM25) ─────────────

RETRIEVAL_TOP_K      = 35    # candidates from hybrid retrieval (default, overridden by interpreter)

RERANKER_TOP_N       = 15    # final chunks after reranking (default, overridden by interpreter)

BM25_WEIGHT          = 0.25  # weight for BM25 score in fusion

VECTOR_WEIGHT        = 0.75  # weight for vector score in fusion
 
# ── OKF parameters (ISO 27001:2022 — ontology graph retrieval) ───────────────

# ISO retrieval no longer uses embeddings/Qdrant/reranker — see okf/.

USE_OKF_FOR_ISO = True   # False would require restoring the old ISO vector-store path

OKF_TOP_K       = 15     # default cap on BM25 lexical (topic) results for ISO

                          # (ignored for scope="full" and for explicit clause

                          # families, which are always returned uncapped)

# ── Secondary ISO/framework PDF (optional) ────────────────────────────────────
# Entirely separate from OKF. OKF (data/framework/iso27001_2022.json) stays
# the primary, always-on ISO 27001:2022 source. This lets you additionally
# ingest ANY other standard/framework as a plain PDF (ISO 27002 guidance,
# ISO 27017, an internal control framework, etc.) via
# api/pipeline.py:ingest_iso_pdf_documents() — it reuses the same hybrid
# vector+BM25+reranker path already used for client documents, retrieving
# from vectorstore/store.py's (previously-unused) ISOVectorStore. Evidence
# from this store is appended alongside OKF's per audit, never replacing
# it. If you never call ingest_iso_pdf_documents(), this has zero effect —
# iso_store simply stays empty and _secondary_iso_chunks() returns [].
SECONDARY_ISO_TOP_K = 20  # RAISED from 8 — previously assumed OKF was doing
                          # the heavy lifting and secondary PDF was supplemental.
                          # With OKF bypassed (iso_source="secondary") the
                          # secondary PDF is the ONLY ISO evidence source, so 8
                          # was silently cutting relevant controls before the model
                          # ever saw them. Tune down if individual batch prompts
                          # become too long.

# Per-section finding cap — prevents one client section producing 10+ findings
MAX_FINDINGS_PER_SECTION = 3   # see engine.py:cap_findings_per_client_section

# ── Query interpreter budgets ─────────────────────────────────────────────────

CHUNKS_PER_UNIT    = 5     # retrieved chunks per clause or topic unit

RERANKER_RATIO     = 0.70  # reranker_n = ceil(retrieval_k * ratio)

MAX_FULL_AUDIT_K   = 150   # cap for full-audit retrieval (memory safety)

INTERPRETER_MODEL  = "mistral:latest"   # model used for query interpretation

# ── LLM inference ─────────────────────────────────────────────────────────────

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

OLLAMA_MODELS   = [

    "qwen2.5:72b",       # tier-1 — highest quality, ~45GB, slow

    "llama3.3:70b",      # tier-1 — strong reasoning, ~40GB, slow

    "deepseek-r1:70b",   # tier-1 — CoT reasoning, think tags stripped automatically

    "mistral:latest",    # tier-2 — fast, good instruction following

    "qwen2.5:14b",       # tier-2 — good quality/speed tradeoff

    "llama3.1:8b",       # tier-3 — fastest, lowest quality

]

# NOTE: All models must be pulled before use:

#   ollama pull qwen2.5:72b && ollama pull llama3.3:70b

#   ollama pull deepseek-r1:70b && ollama pull mistral:latest

#   ollama pull qwen2.5:14b && ollama pull llama3.1:8b

#

# To run only fast models during development, override in run_audit():

#   models=["qwen2.5:14b", "mistral:latest"]

LLM_TEMPERATURE  = 0.1   # pure greedy decoding — fully reproducible output.
                          # NOTE: this had regressed back to 0.1 in a prior
                          # branch merge while the comment still claimed 0.0
                          # — fixed here. Even near-zero temperature still
                          # has sampling variance on large models, which was
                          # one of three causes of finding counts varying
                          # between identical runs (100 -> 55). See also the
                          # deterministic sort added in api/pipeline.py's
                          # _batch_chunks() and the pre-dedup sort added in
                          # consensus/engine.py's combine_model_results().

LLM_NUM_PREDICT  = 6144  # max output tokens (raised from 4096 — see AUDIT_BATCH_SIZE

                          # note below; even batched, each call needs headroom to

                          # finish a full JSON array without truncating mid-object)
 
# ── Audit batching ─────────────────────────────────────────────────────────────

# A single LLM completion has a hard output-token ceiling (LLM_NUM_PREDICT). A

# full-scope audit can rerank 100+ client chunks, and the prompt asks for one

# complete JSON finding PER client section — that does not fit in one

# completion. Splitting client_chunks into batches and running one prompt +

# one round of parallel inference per batch (results merged before consensus)

# means every batch finishes within its token budget instead of truncating

# after 1-12 findings. This is what actually fixes "qwen only produced 1

# finding" / "findings look repetitive" — see api/pipeline.py.

AUDIT_BATCH_SIZE = 5     # client chunks per LLM call; lowered from 8 — at 8,
                          # verbose models (esp. 70B tier) were running out of
                          # LLM_NUM_PREDICT headroom mid-finding, producing
                          # truncated client_evidence/iso_evidence strings that
                          # repair_and_parse_json's truncation-recovery strategy
                          # then silently "fixed" by closing brackets, shipping
                          # the cut-off text as if it were complete. 5 gives
                          # every finding in a batch room to finish fully.
                          # tune down further if a

                          # given model still truncates its JSON array

# ── Confidence thresholds ─────────────────────────────────────────────────────

CONFIDENCE_HIGH_THRESHOLD   = 0.80

CONFIDENCE_MEDIUM_THRESHOLD = 0.50

# Weights for the two confidence signals

CITATION_WEIGHT   = 0.60   # citation verification weight

SEMANTIC_WEIGHT   = 0.40   # semantic similarity weight

# Hallucination guard thresholds

NGRAM_MATCH_THRESHOLD         = 0.25   # fraction of 4-grams that must match
                                        # RAISED from 0.15 — that bar let a
                                        # citation pass as "verified" with
                                        # only 15% of its 4-word sequences
                                        # actually overlapping the retrieved
                                        # text, which is loose enough that a
                                        # fairly free paraphrase (not a real
                                        # quote) could still clear it. 0.25
                                        # is a starting point, not a final
                                        # answer — if this starts rejecting
                                        # evidence you can see by eye is
                                        # correct (just reworded), lower it
                                        # back down in small steps (e.g.
                                        # 0.20) rather than reverting to
                                        # 0.15 outright.

SEMANTIC_SIMILARITY_THRESHOLD = 0.35   # cosine similarity floor

# ── ISO metadata sentinel ─────────────────────────────────────────────────────

ISO_VERSION_KEY = "iso_db_version"

ISO_VERSION_VAL = "ISO27001-2022-v1"

# ── Gradio UI ─────────────────────────────────────────────────────────────────

GRADIO_PORT  = 7864

GRADIO_TITLE = "AuditLens — ISO Compliance Audit Platform"

# ── Aliases for backward compatibility ────────────────────────────────────────

CHROMA_ISO_DIR    = QDRANT_ISO_DIR

CHROMA_CLIENT_DIR = QDRANT_CLIENT_DIR

FAISS_ISO_DIR     = QDRANT_ISO_DIR

FAISS_CLIENT_DIR  = QDRANT_CLIENT_DIR