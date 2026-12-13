"""
llm/query_interpreter.py
-------------------------
Interprets the user's audit query into a structured intent dict.
 
Uses a single lightweight LLM call (mistral:latest by default) to extract:
  - scope        : "full" | "topic" | "clause"
  - clauses      : list of explicit clause IDs found (e.g. ["4.1", "5.3", "A.8.1"])
  - topics       : list of topic keywords (e.g. ["physical access", "encryption"])
  - queries      : list of retrieval queries to run (one per clause/topic unit)
  - retrieval_k  : total candidate chunks to retrieve
  - reranker_n   : how many to keep after reranking (proportionate to retrieval_k)
 
Scope detection logic:
  "full"   → user wants the entire document mapped
             triggers: "full audit", "complete", "entire", "all clauses",
                       "gap analysis", "full document", "complete mapping"
  "clause" → user specified explicit clause IDs (4.1, A.8.1, 7.3 etc.)
  "topic"  → user specified domain keywords (physical access, encryption, etc.)
 
Chunk budget:
  CHUNKS_PER_UNIT = 5  (retrieved per clause/topic)
  RERANKER_RATIO  = 0.70  (reranker_n = ceil(retrieval_k * 0.70))
  Full audit caps at MAX_FULL_AUDIT_K to prevent memory issues.
 
Fallback:
  If the LLM call fails for any reason, falls back to single-query retrieval
  using RETRIEVAL_TOP_K and RERANKER_TOP_N from settings — pipeline continues.
"""
 
from __future__ import annotations
 
import re
import math
import json
import time
 
import requests
 
from config.settings import (
    OLLAMA_BASE_URL,
    OLLAMA_MODELS,
    RETRIEVAL_TOP_K,
    RERANKER_TOP_N,
    LLM_TEMPERATURE,
)
from utils.helpers import get_logger, repair_and_parse_json
from ingestion.framework_loader import get_all_clause_ids, framework_json_exists, DEFAULT_JSON
 
logger = get_logger("auditlens.interpreter")
 
 
# ── Constants ──────────────────────────────────────────────────────────────────
 
INTERPRETER_MODEL  = "mistral:latest"   # lightweight — single call, not multi-model
CHUNKS_PER_UNIT    = 5                  # retrieved chunks per clause or topic
RERANKER_RATIO     = 0.70               # reranker_n = ceil(retrieval_k * ratio)
MAX_FULL_AUDIT_K   = 150                # cap for full audit retrieval (memory safety)
INTERPRETER_TIMEOUT = 60               # seconds — fast call, short timeout
 
# All ISO 27001:2022 top-level clauses for full-audit expansion
def _load_all_iso_clauses() -> list[str]:
    """Load clause IDs from JSON if available, else use hardcoded fallback."""
    if framework_json_exists(DEFAULT_JSON):
        ids = get_all_clause_ids(DEFAULT_JSON)
        if ids:
            return ids
    # Hardcoded fallback
    return [
        "4.1","4.2","4.3","4.4",
        "5.1","5.2","5.3",
        "6.1","6.1.1","6.1.2","6.1.3","6.2","6.3",
        "7.1","7.2","7.3","7.4","7.5",
        "8.1","8.2","8.3",
        "9.1","9.2","9.3",
        "10.1","10.2",
        "A.5.1","A.5.2","A.5.3","A.5.4","A.5.5","A.5.6","A.5.7",
        "A.5.8","A.5.9","A.5.10","A.5.11","A.5.12","A.5.13","A.5.14",
        "A.5.15","A.5.16","A.5.17","A.5.18","A.5.19","A.5.20","A.5.21",
        "A.5.22","A.5.23","A.5.24","A.5.25","A.5.26","A.5.27","A.5.28",
        "A.5.29","A.5.30","A.5.31","A.5.32","A.5.33","A.5.34","A.5.35",
        "A.5.36","A.5.37",
        "A.6.1","A.6.2","A.6.3","A.6.4","A.6.5","A.6.6","A.6.7","A.6.8",
        "A.7.1","A.7.2","A.7.3","A.7.4","A.7.5","A.7.6","A.7.7",
        "A.7.8","A.7.9","A.7.10","A.7.11","A.7.12","A.7.13","A.7.14",
        "A.8.1","A.8.2","A.8.3","A.8.4","A.8.5","A.8.6","A.8.7",
        "A.8.8","A.8.9","A.8.10","A.8.11","A.8.12","A.8.13","A.8.14",
        "A.8.15","A.8.16","A.8.17","A.8.18","A.8.19","A.8.20","A.8.21",
        "A.8.22","A.8.23","A.8.24","A.8.25","A.8.26","A.8.27","A.8.28",
        "A.8.29","A.8.30","A.8.31","A.8.32","A.8.33","A.8.34",
    ]
 
ALL_ISO_CLAUSES = _load_all_iso_clauses()
 
# Keywords that signal the user wants a full document review
FULL_AUDIT_KEYWORDS = {
    "full audit", "complete audit", "full document", "entire document",
    "all clauses", "complete review", "gap analysis", "full gap",
    "complete mapping", "entire mapping", "full mapping", "map all",
    "full review", "complete compliance", "all controls", "entire iso",
    "full iso", "complete iso",
}
 
# Clause pattern — matches 4.1, A.8.1, 6.1.2, A.5.10 etc.
_CLAUSE_RE = re.compile(
    r"\b((?:A\.)?\d{1,2}(?:\.\d{1,2}){0,2})\b",
    re.IGNORECASE,
)
 
 
# ── Proportionate budget calculator ───────────────────────────────────────────
 
def compute_budget(n_units: int) -> tuple[int, int]:
    """
    Given the number of retrieval units (clauses or topics), compute:
        retrieval_k : total chunks to retrieve
        reranker_n  : chunks to keep after reranking
 
    Formula:
        retrieval_k = min(n_units * CHUNKS_PER_UNIT, MAX_FULL_AUDIT_K)
        reranker_n  = ceil(retrieval_k * RERANKER_RATIO)
 
    Example:
        10 clauses → retrieval_k=50, reranker_n=35
        20 clauses → retrieval_k=100, reranker_n=70
        30 clauses → retrieval_k=150 (capped), reranker_n=105
    """
    retrieval_k = min(n_units * CHUNKS_PER_UNIT, MAX_FULL_AUDIT_K)
    reranker_n  = math.ceil(retrieval_k * RERANKER_RATIO)
    # Never go below the configured defaults
    retrieval_k = max(retrieval_k, RETRIEVAL_TOP_K)
    reranker_n  = max(reranker_n,  RERANKER_TOP_N)
    return retrieval_k, reranker_n
 
 
# ── Regex-based clause extractor (no LLM needed) ──────────────────────────────
 
def _extract_clauses_regex(query: str) -> list[str]:
    """Fast regex extraction of clause IDs from the query string."""
    matches = _CLAUSE_RE.findall(query)
    # Normalise A.x → A.x (uppercase A)
    return list(dict.fromkeys(m.upper() if m.upper().startswith("A.") else m for m in matches))
 
 
def _is_full_audit(query: str) -> bool:
    """Check if the query signals a full document review."""
    q_lower = query.lower().strip()
    return any(kw in q_lower for kw in FULL_AUDIT_KEYWORDS)
 
 
# ── LLM interpreter call ───────────────────────────────────────────────────────
 
_INTERPRETER_PROMPT = """\
You are an ISO 27001:2022 audit assistant. Parse the user's audit query and return ONLY a JSON object.
 
User query: "{query}"
 
Extract:
1. scope: one of "full" (entire document review), "clause" (specific clauses mentioned), "topic" (domain keywords, no explicit clauses)
2. clauses: list of explicit ISO 27001 clause IDs mentioned (e.g. ["4.1", "A.8.1", "6.1.2"]). Empty list if none.
3. topics: list of domain keywords or phrases (e.g. ["physical access control", "encryption", "incident response"]). Empty list if none.
4. queries: list of retrieval search strings — one per clause or topic. For full scope, use top-level section names.
 
Examples:
- "map 4.1 and A.8.1 against my document" → scope=clause, clauses=["4.1","A.8.1"], topics=[], queries=["4.1 context of organization","A.8.1 user endpoint devices"]
- "physical access control and encryption" → scope=topic, clauses=[], topics=["physical access control","encryption"], queries=["physical access control security","encryption cryptography controls"]
- "full gap analysis" → scope=full, clauses=[], topics=[], queries=["information security management system requirements"]
 
Return ONLY valid JSON, no explanation:
{{"scope": "...", "clauses": [...], "topics": [...], "queries": [...]}}"""
 
 
def _call_interpreter(query: str) -> dict | None:
    """
    Call mistral:latest to extract structured intent from the query.
    Returns parsed dict or None on failure.
    """
    # First try the configured interpreter model; fall back to first available
    models_to_try = [INTERPRETER_MODEL]
    for m in OLLAMA_MODELS:
        if m not in models_to_try:
            models_to_try.append(m)
 
    prompt = _INTERPRETER_PROMPT.format(query=query)
 
    for model in models_to_try:
        try:
            logger.info(f"Query interpreter: calling {model}")
            start = time.perf_counter()
 
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model":  model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,      # deterministic
                        "num_predict": 512,      # short output
                    },
                },
                timeout=INTERPRETER_TIMEOUT,
            )
            resp.raise_for_status()
            raw = resp.json().get("response", "")
            elapsed = time.perf_counter() - start
 
            parsed = repair_and_parse_json(raw)
            if parsed and isinstance(parsed, dict) and "scope" in parsed:
                logger.info(
                    f"Interpreter: scope={parsed['scope']}, "
                    f"clauses={parsed.get('clauses')}, "
                    f"topics={parsed.get('topics')}, "
                    f"in {elapsed:.1f}s"
                )
                print(f"[interpreter] scope={parsed['scope']} clauses={parsed.get('clauses')} topics={parsed.get('topics')}")
                return parsed
 
            logger.warning(f"Interpreter: bad response from {model}, trying next")
 
        except Exception as e:
            logger.warning(f"Interpreter: {model} failed — {e}")
            continue
 
    return None
 
 
# ── Public API ─────────────────────────────────────────────────────────────────
 
def interpret_query(query: str, clause_filter: str = "") -> dict:
    """
    Parse the audit query and return a structured intent dict.
 
    If clause_filter is set (from the UI button), it bypasses the interpreter
    entirely — the explicit filter takes precedence.
 
    Returns:
    {
        "scope":       "full" | "clause" | "topic",
        "clauses":     list[str],   # explicit clause IDs
        "topics":      list[str],   # domain keyword phrases
        "queries":     list[str],   # retrieval search strings
        "retrieval_k": int,         # total chunks to retrieve per query
        "reranker_n":  int,         # chunks to keep after reranking
        "fallback":    bool,        # True if interpreter failed, using defaults
    }
    """
    # ── Clause filter override ──────────────────────────────────────────────
    if clause_filter and clause_filter.strip():
        clauses = [c.strip() for c in re.split(r"[,\s]+", clause_filter) if c.strip()]
        k, n = compute_budget(max(len(clauses), 1))
        logger.info(f"Interpreter: clause_filter override → {clauses}")
        return {
            "scope":       "clause",
            "clauses":     clauses,
            "topics":      [],
            "queries":     [f"{c} ISO 27001 compliance" for c in clauses],
            "retrieval_k": k,
            "reranker_n":  n,
            "fallback":    False,
        }
 
    # ── Fast path: full audit keyword ──────────────────────────────────────
    if _is_full_audit(query):
        k, n = compute_budget(len(ALL_ISO_CLAUSES))
        logger.info(f"Interpreter: full audit detected — {len(ALL_ISO_CLAUSES)} clauses, k={k}, n={n}")
        print(f"[interpreter] FULL AUDIT — retrieval_k={k}, reranker_n={n}")
        # For full audit, use section-level queries (not all 93 — group them)
        section_queries = [
            "context of organization interested parties scope ISMS",
            "leadership commitment policy roles responsibilities",
            "planning risk assessment treatment opportunities objectives",
            "support resources competence awareness communication documented information",
            "operation planning control risk assessment treatment",
            "performance evaluation monitoring measurement audit management review",
            "improvement nonconformity corrective action continual improvement",
            "Annex A organizational controls policies roles segregation",
            "Annex A people controls screening employment awareness",
            "Annex A physical controls perimeter entry secure areas equipment",
            "Annex A technological controls endpoint privileged access authentication",
            "Annex A technological controls vulnerability malware configuration backup",
            "Annex A technological controls network security cryptography development",
        ]
        return {
            "scope":       "full",
            "clauses":     ALL_ISO_CLAUSES,
            "topics":      [],
            "queries":     section_queries,
            "retrieval_k": k,
            "reranker_n":  n,
            "fallback":    False,
        }
 
    # ── Fast path: explicit clauses in query (regex, no LLM needed) ────────
    regex_clauses = _extract_clauses_regex(query)
    if regex_clauses:
        k, n = compute_budget(len(regex_clauses))
        queries = [f"{c} ISO 27001 compliance requirements" for c in regex_clauses]
        logger.info(f"Interpreter: regex found clauses={regex_clauses}, k={k}, n={n}")
        print(f"[interpreter] regex clauses={regex_clauses} retrieval_k={k} reranker_n={n}")
        return {
            "scope":       "clause",
            "clauses":     regex_clauses,
            "topics":      [],
            "queries":     queries,
            "retrieval_k": k,
            "reranker_n":  n,
            "fallback":    False,
        }
 
    # ── LLM interpreter for topic/mixed queries ─────────────────────────────
    parsed = _call_interpreter(query)
 
    if parsed:
        clauses = parsed.get("clauses", [])
        topics  = parsed.get("topics",  [])
        queries = parsed.get("queries",  [query])  # fallback to raw query
 
        # Ensure at least one query
        if not queries:
            queries = clauses + topics if (clauses or topics) else [query]
 
        n_units = max(len(clauses) + len(topics), 1)
        k, n    = compute_budget(n_units)
 
        return {
            "scope":       parsed.get("scope", "topic"),
            "clauses":     clauses,
            "topics":      topics,
            "queries":     queries,
            "retrieval_k": k,
            "reranker_n":  n,
            "fallback":    False,
        }
 
    # ── Fallback: LLM failed, use raw query with default settings ──────────
    logger.warning("Interpreter: all strategies failed — using fallback defaults")
    print("[interpreter] FALLBACK — using default retrieval settings")
    return {
        "scope":       "topic",
        "clauses":     [],
        "topics":      [query],
        "queries":     [query],
        "retrieval_k": RETRIEVAL_TOP_K,
        "reranker_n":  RERANKER_TOP_N,
        "fallback":    True,
    }
 