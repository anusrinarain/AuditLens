"""
chat/chatbot.py
----------------
AuditLens Chatbot — Tab 6 of the Gradio UI.

The chatbot is powered by one of your already-running Ollama models (no new
dependencies). It answers questions about:

  • The current in-memory audit run (findings, summary, gaps, recommendations)
  • Any past audit loaded from HISTORY_DIR (JSON files)
  • Cross-report comparisons (e.g. "how did last month's score compare?")

Architecture
------------
  1. build_system_prompt()   — injects the full audit context as a rich
                               system prompt so the LLM "knows" the report
  2. ChatSession             — holds message history and the active audit context
  3. chat()                  — one-shot Q&A with streaming-compatible output
  4. load_report_context()   — loads any past JSON report into context
  5. compare_reports()       — builds a diff summary between two JSON reports

The chatbot deliberately does NOT re-run the pipeline. It reads from the
scored + validated findings that are already in Gradio `state` or on disk.

Ollama endpoint: uses the same config as the rest of AuditLens.
Model priority : first available from OLLAMA_MODELS (falls back down the list).
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Generator

import requests

from config.settings import OLLAMA_BASE_URL, OLLAMA_MODELS, HISTORY_DIR
from utils.helpers import get_logger

logger = get_logger("auditlens.chatbot")

# ── Constants ──────────────────────────────────────────────────────────────────

_OLLAMA_CHAT_ENDPOINT  = f"{OLLAMA_BASE_URL}/api/chat"
_MAX_HISTORY_TURNS     = 8              # keep last N turns — smaller = faster re-processing per turn
_MAX_CONTEXT_FINDINGS  = 50             # cap findings sent to LLM
_KEEP_ALIVE            = "30m"          # keep the chat model resident in Ollama between turns


def _model_size_b(name: str) -> float:
    """
    Best-effort parameter-count extractor from an Ollama tag, e.g.
    'qwen2.5:72b' -> 72, 'llama3.1:8b' -> 8.

    Tags with no explicit size suffix (e.g. 'mistral:latest') can't be
    measured this way — but in AuditLens's actual model list that's exactly
    the tier-2 "fast, good instruction following" model per config/settings.py,
    not the biggest one. Defaulting an unmeasured tag to "largest" would
    wrongly rank it behind the 70B/72B tier-1 models. Instead default to a
    small-ish placeholder (20) so untagged models land with the tier-2/tier-3
    fast models rather than dead last behind confirmed 70B+ giants.
    """
    m = re.search(r"(\d+(?:\.\d+)?)\s*b\b", name.lower())
    return float(m.group(1)) if m else 20.0


# The chatbot answers short Q&A about already-computed findings — it does not
# need the biggest/most-thorough audit model, just a fast, competent one.
# Sort the configured model list smallest-first so the chatbot automatically
# picks the lightest available model rather than defaulting to a 70B+ model
# (which is what made responses slow), while the heavy models stay available,
# in their original order, for the actual audit run in api/pipeline.py.
_CHAT_MODEL_PREFERENCE = sorted(OLLAMA_MODELS, key=_model_size_b)

SYSTEM_PROMPT_TEMPLATE = """\
You are AuditLens Assistant, an expert ISO/IEC 27001:2022 compliance analyst embedded \
inside AuditLens, an automated audit platform.

You have been given the full results of a compliance audit. Your job is to answer \
questions about these results accurately, concisely, and helpfully. You must:

- Only answer based on the audit data provided below. Do not hallucinate clauses,
  findings, or scores that are not in the data.
- If asked for recommendations, pull them directly from the "recommendation" field
  of the relevant finding(s).
- If asked to compare with another report, use the comparison data provided.
- Format numerical scores clearly (e.g. "72.4 / 100").
- When referencing a finding, always cite its clause_id (e.g. "Clause A.8.1").
- Use plain, professional language. Avoid jargon unless the user uses it first.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CURRENT AUDIT CONTEXT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{audit_context}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

If the user asks about a past report or comparison, use the comparison data below \
(empty if none loaded):

{comparison_context}

If no audit data is available yet, politely inform the user to run an audit first \
or load a past report from the dropdown.
"""


# ── Audit context builder ──────────────────────────────────────────────────────

def _format_finding(f: dict, idx: int) -> str:
    """Render one finding as a compact text block for the system prompt."""
    conf = f.get("_confidence") or {}
    conf_label = conf.get("label") or f.get("confidence_label", "?")
    conf_score = conf.get("score") or f.get("confidence_score", 0.0)

    return (
        f"[{idx}] Clause {f.get('clause_id', 'N/A')} | "
        f"Status: {f.get('status', '?').upper()} | "
        f"Priority: {f.get('priority', '?').upper()} | "
        f"Confidence: {conf_label} ({float(conf_score):.2f})\n"
        f"    Gap: {f.get('gap', 'N/A')}\n"
        f"    ISO Evidence: {f.get('iso_evidence', 'N/A')}\n"
        f"    Client Evidence: {f.get('client_evidence', 'N/A')}\n"
        f"    Recommendation: {f.get('recommendation', 'N/A')}\n"
        f"    Timeline: {f.get('timeline', '?')} days\n"
        f"    Citation passed: {f.get('citation_passed', '?')} | "
        f"Semantic passed: {f.get('semantic_passed', '?')}"
    )


def build_audit_context(findings: list[dict], summary: dict, query: str = "") -> str:
    """
    Build a rich text representation of the audit for injection into the
    system prompt. Caps at _MAX_CONTEXT_FINDINGS to avoid token overflow.
    """
    if not findings and not summary:
        return "No audit data loaded yet."

    lines = []

    # Summary block
    lines.append(f"Audit Query        : {query or 'N/A'}")
    lines.append(f"Overall Score      : {summary.get('overall_score', 0):.1f} / 100")
    lines.append(f"Total Findings     : {summary.get('total_findings', 0)}")
    lines.append(f"  Compliant        : {summary.get('compliant_count', 0)}")
    lines.append(f"  Partial          : {summary.get('partial_count', 0)}")
    lines.append(f"  Non-Compliant    : {summary.get('noncompliant_count', 0)}")
    lines.append(f"  High Confidence  : {summary.get('high_confidence', 0)}")
    lines.append(f"  Medium Confidence: {summary.get('medium_confidence', 0)}")
    lines.append(f"  Low Confidence   : {summary.get('low_confidence', 0)}")
    lines.append("")

    # Findings — sorted by severity for easier LLM reasoning
    capped = findings[:_MAX_CONTEXT_FINDINGS]
    lines.append(f"FINDINGS ({len(capped)} of {len(findings)} shown):")
    lines.append("─" * 60)
    for i, f in enumerate(capped, 1):
        lines.append(_format_finding(f, i))
        lines.append("")

    return "\n".join(lines)


def build_comparison_context(report_a: dict | None, report_b: dict | None) -> str:
    """
    Build a side-by-side comparison block for two historical JSON reports.
    Returns empty string if neither report is provided.
    """
    if not report_a and not report_b:
        return "No comparison data loaded."

    if report_a and not report_b:
        return "Only one report loaded for comparison. Load a second report to compare."

    def _label(r: dict) -> str:
        ts = r.get("timestamp", "?")
        q  = r.get("query", "?")
        return f"'{q}' at {ts[:16]}"

    s_a = report_a.get("summary", {})
    s_b = report_b.get("summary", {})

    score_delta = s_b.get("overall_score", 0) - s_a.get("overall_score", 0)
    direction   = "▲ improved" if score_delta > 0 else ("▼ declined" if score_delta < 0 else "no change")

    lines = [
        f"Report A: {_label(report_a)}",
        f"Report B: {_label(report_b)}",
        "",
        f"Score A  : {s_a.get('overall_score', 0):.1f} / 100",
        f"Score B  : {s_b.get('overall_score', 0):.1f} / 100",
        f"Delta    : {score_delta:+.1f} ({direction})",
        "",
        f"Non-compliant A : {s_a.get('noncompliant_count', 0)}",
        f"Non-compliant B : {s_b.get('noncompliant_count', 0)}",
        "",
    ]

    # Clauses that worsened
    clauses_a = {f["clause_id"]: f["status"] for f in report_a.get("findings", []) if "clause_id" in f}
    clauses_b = {f["clause_id"]: f["status"] for f in report_b.get("findings", []) if "clause_id" in f}

    STATUS_RANK = {"compliant": 1, "partial": 2, "non-compliant": 3}
    worsened = []
    improved = []
    for clause in set(clauses_a) | set(clauses_b):
        rank_a = STATUS_RANK.get(clauses_a.get(clause, "").lower(), 0)
        rank_b = STATUS_RANK.get(clauses_b.get(clause, "").lower(), 0)
        if rank_b > rank_a:
            worsened.append(f"  {clause}: {clauses_a.get(clause, 'N/A')} → {clauses_b.get(clause, 'N/A')}")
        elif rank_b < rank_a:
            improved.append(f"  {clause}: {clauses_a.get(clause, 'N/A')} → {clauses_b.get(clause, 'N/A')}")

    lines.append("Clauses that worsened:")
    lines.extend(worsened or ["  None"])
    lines.append("")
    lines.append("Clauses that improved:")
    lines.extend(improved or ["  None"])

    return "\n".join(lines)


# ── Ollama connectivity ────────────────────────────────────────────────────────

def _pick_model() -> str | None:
    """Return the first Ollama model that responds to a health check."""
    try:
        resp = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=3,
        )
        if resp.status_code == 200:
            available = {m["name"] for m in resp.json().get("models", [])}
            for preferred in _CHAT_MODEL_PREFERENCE:
                # Match on prefix so "qwen2.5:14b" matches "qwen2.5"
                for avail in available:
                    if avail.lower().startswith(preferred.lower().split(":")[0]):
                        logger.info(f"Chatbot using model: {avail}")
                        return avail
    except Exception as e:
        logger.warning(f"Could not reach Ollama: {e}")
    return None


def _call_ollama_streaming(
    model: str,
    messages: list[dict],
) -> Generator[str, None, None]:
    """
    Stream tokens from Ollama /api/chat.
    Yields text chunks as they arrive.
    """
    payload = {
        "model":      model,
        "messages":   messages,
        "stream":     True,
        "keep_alive": _KEEP_ALIVE,   # avoid a full model reload on every message
        "options":  {
            "temperature": 0.2,   # low temp for factual accuracy
            "top_p":       0.9,
            "num_ctx":     8192,
        },
    }
    try:
        with requests.post(
            _OLLAMA_CHAT_ENDPOINT,
            json=payload,
            stream=True,
            timeout=120,
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    token = chunk.get("message", {}).get("content", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break
                except json.JSONDecodeError:
                    continue
    except requests.exceptions.ConnectionError:
        yield (
            "Cannot reach Ollama. Make sure Ollama is running "
            f"(`ollama serve`) and the model `{model}` is pulled."
        )
    except Exception as e:
        yield f"Error: {str(e)}"


def _call_ollama_blocking(model: str, messages: list[dict]) -> str:
    """Non-streaming fallback — returns full response as a string."""
    return "".join(_call_ollama_streaming(model, messages))


# ── ChatSession ────────────────────────────────────────────────────────────────

class ChatSession:
    """
    Holds conversation history and audit context for one Gradio session.

    This is serialisable to a plain dict so it can live in gr.State.
    """

    def __init__(self) -> None:
        self.history:            list[dict]  = []   # [{role, content}, ...]
        self.audit_context:      str         = ""
        self.comparison_context: str         = ""
        self.active_model:       str | None  = None
        self.loaded_reports:     list[dict]  = []   # up to 2 for comparison

    def update_audit_context(
        self,
        findings: list[dict],
        summary:  dict,
        query:    str = "",
    ) -> None:
        self.audit_context = build_audit_context(findings, summary, query)
        self.active_model  = self.active_model or _pick_model()

    def load_report(self, path: str | Path) -> str:
        """Load a JSON report file into comparison context. Returns status message."""
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
            self.loaded_reports.append(data)
            if len(self.loaded_reports) > 2:
                self.loaded_reports = self.loaded_reports[-2:]
            if len(self.loaded_reports) == 2:
                self.comparison_context = build_comparison_context(
                    self.loaded_reports[0], self.loaded_reports[1]
                )
            elif len(self.loaded_reports) == 1:
                # Use the single loaded report as the audit context
                d = self.loaded_reports[0]
                findings = d.get("findings", [])
                # Reattach _confidence for rendering
                for f in findings:
                    if "_confidence" not in f:
                        f["_confidence"] = {
                            "score": f.get("confidence_score", 0.5),
                            "label": f.get("confidence_label", "Medium"),
                        }
                self.update_audit_context(
                    findings, d.get("summary", {}), d.get("query", "")
                )
                self.comparison_context = build_comparison_context(None, None)
            return f"Loaded: {Path(path).name}"
        except Exception as e:
            return f"Failed to load report: {e}"

    def build_messages(self, user_message: str) -> list[dict]:
        """Assemble the full message list for Ollama including system prompt."""
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            audit_context      = self.audit_context or "No audit data loaded yet.",
            comparison_context = self.comparison_context or "None.",
        )
        messages = [{"role": "system", "content": system_prompt}]

        # Recent history only (avoid token overflow)
        recent = self.history[-_MAX_HISTORY_TURNS:]
        messages.extend(recent)
        messages.append({"role": "user", "content": user_message})
        return messages

    def add_turn(self, user_message: str, assistant_reply: str) -> None:
        self.history.append({"role": "user",      "content": user_message})
        self.history.append({"role": "assistant",  "content": assistant_reply})

    def clear(self) -> None:
        self.history.clear()

    def to_dict(self) -> dict:
        return {
            "history":            self.history,
            "audit_context":      self.audit_context,
            "comparison_context": self.comparison_context,
            "active_model":       self.active_model,
            "loaded_reports":     self.loaded_reports,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ChatSession":
        sess = cls()
        sess.history            = d.get("history", [])
        sess.audit_context      = d.get("audit_context", "")
        sess.comparison_context = d.get("comparison_context", "")
        sess.active_model       = d.get("active_model")
        sess.loaded_reports     = d.get("loaded_reports", [])
        return sess


# ── Public API ─────────────────────────────────────────────────────────────────

def chat(
    user_message: str,
    session_dict: dict,
    stream: bool = False,
) -> tuple[str, dict]:
    """
    Main chat entry point called from the Gradio handler.

    Args:
        user_message : the user's question
        session_dict : serialised ChatSession from gr.State
        stream       : if True, yields chunks (not used in Gradio chatbot mode)

    Returns:
        (assistant_reply, updated_session_dict)
    """
    if not user_message.strip():
        return "", session_dict

    session = ChatSession.from_dict(session_dict)

    # Lazy model pick
    if not session.active_model:
        session.active_model = _pick_model()

    if not session.active_model:
        reply = (
            "No Ollama model available. "
            "Please start Ollama (`ollama serve`) and ensure at least one model is pulled."
        )
        session.add_turn(user_message, reply)
        return reply, session.to_dict()

    messages = session.build_messages(user_message)
    reply    = _call_ollama_blocking(session.active_model, messages)

    session.add_turn(user_message, reply)
    return reply, session.to_dict()


def chat_stream(
    user_message: str,
    session_dict: dict,
) -> Generator[tuple[str, dict], None, None]:
    """
    Streaming counterpart to chat(). Yields (partial_reply_so_far, session_dict)
    repeatedly as tokens arrive from Ollama, so the UI can render text as it's
    generated instead of blocking until the full reply is ready. The final
    yield contains the complete reply and the session with the turn recorded.
    """
    if not user_message.strip():
        yield "", session_dict
        return

    session = ChatSession.from_dict(session_dict)

    if not session.active_model:
        session.active_model = _pick_model()

    if not session.active_model:
        reply = (
            "No Ollama model available. "
            "Please start Ollama (`ollama serve`) and ensure at least one model is pulled."
        )
        session.add_turn(user_message, reply)
        yield reply, session.to_dict()
        return

    messages = session.build_messages(user_message)
    accumulated = ""
    for token in _call_ollama_streaming(session.active_model, messages):
        accumulated += token
        # Session isn't finalised yet (turn not added) — only yield the dict
        # as-is so the UI can display progress; it's updated for real below.
        yield accumulated, session.to_dict()

    session.add_turn(user_message, accumulated)
    yield accumulated, session.to_dict()


def sync_session_from_state(
    audit_state:  dict,
    session_dict: dict,
) -> dict:
    """
    Called whenever the audit state changes (new audit run, history load).
    Updates the ChatSession's audit context from the latest gr.State.

    Args:
        audit_state  : the main AuditLens gr.State dict
        session_dict : serialised ChatSession

    Returns:
        updated session_dict
    """
    session  = ChatSession.from_dict(session_dict)
    findings = audit_state.get("findings", [])
    summary  = audit_state.get("summary",  {})
    query    = audit_state.get("query",    "")

    if findings or summary:
        session.update_audit_context(findings, summary, query)

    return session.to_dict()


def load_history_into_session(
    filename:     str,
    session_dict: dict,
) -> tuple[str, dict]:
    """
    Load a named history JSON file into the chat session.
    If two reports are loaded, comparison context is built automatically.

    Returns:
        (status_message, updated_session_dict)
    """
    if not filename:
        return "No file selected.", session_dict

    path    = Path(HISTORY_DIR) / filename
    session = ChatSession.from_dict(session_dict)
    msg     = session.load_report(path)
    return msg, session.to_dict()


def list_history_files() -> list[str]:
    """Return sorted list of audit JSON files from HISTORY_DIR."""
    files = sorted(Path(HISTORY_DIR).glob("audit_*.json"), reverse=True)[:30]
    return [f.name for f in files]


def get_session_status(session_dict: dict) -> str:
    """Return a one-line status string shown in the UI."""
    session = ChatSession.from_dict(session_dict)
    parts   = []

    if session.active_model:
        parts.append(f"🤖 Model: `{session.active_model}`")
    else:
        parts.append("No model connected")

    if session.audit_context and session.audit_context != "No audit data loaded yet.":
        parts.append("📋 Audit context: loaded")
    else:
        parts.append("📋 Audit context: empty — run an audit or load a report")

    if session.comparison_context and "None" not in session.comparison_context:
        parts.append("Comparison: 2 reports loaded")
    elif len(session.loaded_reports) == 1:
        parts.append("Comparison: 1 report loaded (load another to compare)")

    turns = len(session.history) // 2
    if turns:
        parts.append(f"{turns} turn(s) in history")

    return "  |  ".join(parts)