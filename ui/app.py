"""
ui/app.py
----------
Full Gradio UI for AuditLens.

Sections:
    1. Document Manager   — validate the OKF ISO ontology, upload client policy PDFs
    2. Run Audit          — configure and trigger compliance analysis
    3. Findings Dashboard — live results, score gauge, findings table
    4. Human Review       — approve / flag / reject individual findings
    5. Export & History   — download reports, reload past runs
    6. AI Assistant       — floating chat widget, available from any tab

All state is held in Gradio's gr.State — no global mutable variables.
The UI communicates with the pipeline exclusively through api/pipeline.py.
The chatbot communicates with audit results through chat/chatbot.py.

UI-ONLY MODULE — presentation layer only. No pipeline/business logic lives
here; every handler below is a thin wrapper around api/pipeline.py or
chat/chatbot.py.
"""

from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime

import gradio as gr

from api.pipeline import (
    ingest_iso_documents,
    ingest_iso_pdf_documents,
    ingest_client_documents,
    run_audit,
    run_audit_per_model,
)
from chat.chatbot import (
    chat,
    chat_stream,
    sync_session_from_state,
    load_history_into_session,
    list_history_files,
    get_session_status,
)
from config.settings import (
    GRADIO_PORT,
    GRADIO_TITLE,
    OLLAMA_MODELS,
    FRAMEWORK_DIR,
    HISTORY_DIR,
)
from utils.helpers import get_logger

logger = get_logger("auditlens.ui")


# ── Theme palette ────────────────────────────────────────────────────────────
# Single source of truth for every colour used in generated HTML below and
# in the global CSS. Keep the two in sync if a colour ever changes.

BG            = "#0A0F1E"   # page background
BG_ALT        = "#0D1526"
SURFACE       = "#131B2E"   # cards / panels
SURFACE_2     = "#1A2438"   # table headers, nested surfaces
SURFACE_3     = "#1E2A47"   # badges, chips
BORDER        = "#253352"
TEXT          = "#E6EBF5"
TEXT_DIM      = "#8B96B0"
ACCENT        = "#4F7CFF"   # primary blue
ACCENT_2      = "#8B5CF6"   # violet
ACCENT_GRAD   = f"linear-gradient(135deg,{ACCENT},{ACCENT_2})"
SUCCESS       = "#16C784"
WARNING       = "#F5A623"
DANGER        = "#FF4757"
GAP_COLOUR    = "#F5A623"   # amber — draws the eye to risk/attention fields
REC_COLOUR    = "#22D3EE"   # cyan  — draws the eye to action/solution fields

STATUS_COLOURS = {
    "compliant":     SUCCESS,
    "partial":       WARNING,
    "non-compliant": DANGER,
}
PRIORITY_COLOURS = {
    "critical": "#FF3860",
    "high":     "#FF8A00",
    "medium":   "#E6B800",
    "low":      "#34D399",
}
CONFIDENCE_COLOURS = {
    "High":   SUCCESS,
    "Medium": WARNING,
    "Low":    DANGER,
}

# ── Pastel accent palette (Run Audit tab — score gauge + summary cards) ───────
# Softer, more varied hues than the base STATUS/PRIORITY colours above, used
# only for the "at a glance" cards on the Run Audit tab so that tab feels
# lighter and more colourful without changing the working dark theme used
# for tables/badges elsewhere (Findings Dashboard, Human Review, etc.)
PASTEL_BLUE   = "#7CA8FF"
PASTEL_VIOLET = "#B79CFF"
PASTEL_GREEN  = "#6EE7B7"
PASTEL_AMBER  = "#FFD180"
PASTEL_RED    = "#FF9EA8"
PASTEL_CYAN   = "#7DE0F0"


def _hex_to_rgb(hex_colour: str) -> tuple[int, int, int]:
    h = hex_colour.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _tint(hex_colour: str, alpha: float) -> str:
    """Return an rgba() string — a soft translucent wash of `hex_colour`,
    used as a pastel card background over the dark theme."""
    r, g, b = _hex_to_rgb(hex_colour)
    return f"rgba({r},{g},{b},{alpha})"



# ── Global CSS ────────────────────────────────────────────────────────────────
# Forces a consistent dark, professional look regardless of the browser's
# light/dark preference or the base Gradio theme — every colour is set
# explicitly rather than relying on Gradio's own dark-mode toggle.

CUSTOM_CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');

:root, .dark {{
  --body-background-fill: {BG};
  --background-fill-primary: {BG};
  --background-fill-secondary: {SURFACE};
  --block-background-fill: {SURFACE};
  --block-border-color: {BORDER};
  --block-label-background-fill: {SURFACE_2};
  --block-label-text-color: {TEXT_DIM};
  --body-text-color: {TEXT};
  --body-text-color-subdued: {TEXT_DIM};
  --border-color-primary: {BORDER};
  --border-color-accent: {ACCENT};
  --input-background-fill: {SURFACE_2};
  --input-border-color: {BORDER};
  --input-placeholder-color: {TEXT_DIM};
  --button-primary-background-fill: {ACCENT};
  --button-primary-background-fill-hover: {ACCENT_2};
  --button-primary-text-color: #FFFFFF;
  --button-secondary-background-fill: {SURFACE_2};
  --button-secondary-text-color: {TEXT};
  --button-secondary-border-color: {BORDER};
  --panel-background-fill: {SURFACE};
  --checkbox-background-color: {SURFACE_2};
  --checkbox-border-color: {BORDER};
  --checkbox-background-color-selected: {ACCENT};
  --slider-color: {ACCENT};
  --link-text-color: {ACCENT};
}}

* {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important; }}
code, pre, .mono {{ font-family: 'JetBrains Mono', monospace !important; }}

html, body, .gradio-container {{
  background: {BG} !important;
  color: {TEXT} !important;
}}

/* Centre the whole app in the viewport — previously the container had a
   max-width but no auto margins, so on any screen wider than 1440px
   everything hugged the left edge with a large dead zone on the right. */
body {{
  display: flex !important;
  justify-content: center !important;
}}
.gradio-container {{
  max-width: 1440px !important;
  width: 100% !important;
  margin: 0 auto !important;
}}

/* ── Document Manager cards ─────────────────────────────────────────────── */
.doc-card {{
  position: relative;
  padding: 26px 26px !important;
  display: flex !important;
  flex-direction: column !important;
  gap: 16px !important;
  min-height: 288px !important;
  margin: 0 8px !important;
  background: linear-gradient(180deg, {SURFACE_2} 0%, {SURFACE} 100%) !important;
  border: 1px solid {BORDER} !important;
  border-radius: 16px !important;
  box-shadow: 0 1px 0 rgba(255,255,255,.03) inset, 0 14px 28px -18px rgba(0,0,0,.55) !important;
  transition: transform .18s ease, border-color .18s ease, box-shadow .18s ease !important;
  overflow: hidden;
}}
.doc-card::before {{
  content: "";
  position: absolute; top: 0; left: 0; right: 0; height: 2px;
  background: {ACCENT_GRAD};
  opacity: 0; transform: scaleX(.4); transform-origin: left;
  transition: opacity .2s ease, transform .3s ease;
}}
.doc-card:hover {{
  transform: translateY(-3px);
  border-color: rgba(139,92,246,.45) !important;
  box-shadow: 0 1px 0 rgba(255,255,255,.04) inset, 0 22px 40px -18px rgba(0,0,0,.6) !important;
}}
.doc-card:hover::before {{ opacity: 1; transform: scaleX(1); }}
.doc-card-header {{
  display: flex; align-items: center; gap: 13px;
}}
.doc-card-icon {{
  width: 44px; height: 44px; border-radius: 12px;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
  box-shadow: 0 8px 18px -4px rgba(79,124,255,.4), 0 0 0 1px rgba(255,255,255,.08) inset;
}}
.doc-card-title {{ font-size: 15.5px; font-weight: 650; color: {TEXT}; letter-spacing: -0.01em; }}
.doc-card-sub   {{
  font-size: 10.5px; font-weight: 700; color: {ACCENT_2};
  text-transform: uppercase; letter-spacing: .06em; margin-top: 3px;
}}
.doc-card-body  {{ flex: 1; }}
.doc-card-desc  {{ font-size: 13.5px; color: {TEXT_DIM}; line-height: 1.6; margin: 0 0 16px; }}
.doc-card button {{
  width: 100%; min-height: 42px !important;
  transition: transform .15s ease, box-shadow .15s ease !important;
}}
.doc-card button:hover {{
  transform: translateY(-1px);
  box-shadow: 0 10px 22px -8px rgba(139,92,246,.55) !important;
}}

/* Upload dropzone — scoped to Document Manager cards only */
.doc-card [data-testid="file-upload"],
.doc-card .upload-container,
.doc-card .wrap {{
  border-radius: 12px !important;
  border: 1px dashed {BORDER} !important;
  background: {SURFACE} !important;
  transition: border-color .15s ease, background .15s ease !important;
}}
.doc-card [data-testid="file-upload"]:hover,
.doc-card .upload-container:hover {{
  border-color: {ACCENT_2} !important;
  background: rgba(139,92,246,.06) !important;
}}

h1, h2, h3, h4 {{ color: {TEXT} !important; font-weight: 700 !important; letter-spacing: -0.01em; }}
p, span, label {{ color: {TEXT_DIM}; }}

/* ── Blocks / cards ─────────────────────────────────────────────────────── */
.block, .form {{
  background: {SURFACE} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 14px !important;
}}

/* ── Tab navigation ─────────────────────────────────────────────────────── */
.tab-nav {{
  background: {BG_ALT} !important;
  border: none !important;
  border-bottom: 1px solid {BORDER} !important;
  border-radius: 14px 14px 0 0 !important;
  padding: 6px 10px 0 !important;
  gap: 4px;
}}
.tab-nav button {{
  color: {TEXT_DIM} !important;
  font-weight: 600 !important;
  font-size: 13.5px !important;
  border: none !important;
  background: transparent !important;
  border-radius: 10px 10px 0 0 !important;
  padding: 10px 18px !important;
  transition: color .15s ease, background .15s ease;
}}
.tab-nav button:hover {{ color: {TEXT} !important; background: {SURFACE} !important; }}
.tab-nav button.selected {{
  color: {TEXT} !important;
  background: {SURFACE} !important;
  box-shadow: inset 0 -3px 0 {ACCENT} !important;
}}

/* ── Buttons ─────────────────────────────────────────────────────────────── */
button.primary {{
  background: {ACCENT_GRAD} !important;
  border: none !important;
  color: white !important;
  font-weight: 600 !important;
  box-shadow: 0 4px 16px rgba(79,124,255,.28);
  transition: transform .12s ease, box-shadow .12s ease;
}}
button.primary:hover {{ transform: translateY(-1px); box-shadow: 0 6px 22px rgba(79,124,255,.4); }}
button.secondary {{
  background: {SURFACE_2} !important;
  border: 1px solid {BORDER} !important;
  color: {TEXT} !important;
  font-weight: 600 !important;
}}
button.secondary:hover {{ border-color: {ACCENT} !important; color: {TEXT} !important; }}
button.stop {{
  background: rgba(255,71,87,.12) !important;
  border: 1px solid rgba(255,71,87,.35) !important;
  color: {DANGER} !important;
  font-weight: 600 !important;
}}

/* ── Inputs ──────────────────────────────────────────────────────────────── */
textarea, input[type="text"], input[type="number"], select {{
  background: {SURFACE_2} !important;
  color: {TEXT} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 8px !important;
}}
textarea:focus, input:focus, select:focus {{
  border-color: {ACCENT} !important;
  box-shadow: 0 0 0 3px rgba(79,124,255,.18) !important;
}}

/* ── Scrollbars ──────────────────────────────────────────────────────────── */
::-webkit-scrollbar {{ width: 8px; height: 8px; }}
::-webkit-scrollbar-track {{ background: transparent; }}
::-webkit-scrollbar-thumb {{ background: {BORDER}; border-radius: 8px; }}
::-webkit-scrollbar-thumb:hover {{ background: {ACCENT}; }}

/* ── App header ──────────────────────────────────────────────────────────── */
.auditlens-header {{
  position: relative;
  overflow: hidden;
  background: linear-gradient(180deg, {SURFACE_2} 0%, {SURFACE} 100%);
  border: 1px solid {BORDER};
  border-radius: 18px;
  padding: 26px 30px;
  margin-bottom: 22px;
  display: flex;
  align-items: center;
  gap: 18px;
  box-shadow: 0 1px 0 rgba(255,255,255,.03) inset, 0 20px 40px -24px rgba(0,0,0,.55);
}}
.auditlens-header::before {{
  content: "";
  position: absolute;
  top: -60%; left: -10%;
  width: 340px; height: 340px;
  background: radial-gradient(circle, rgba(139,92,246,.16) 0%, rgba(139,92,246,0) 70%);
  pointer-events: none;
}}
.auditlens-header .logo-mark {{
  position: relative;
  width: 46px; height: 46px; border-radius: 13px;
  background: {ACCENT_GRAD};
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
  box-shadow: 0 8px 20px -4px rgba(79,124,255,.45), 0 0 0 1px rgba(255,255,255,.08) inset;
}}

/* ── Findings dashboard filter bar ──────────────────────────────────────── */
#dash-filter-row {{
  background: {SURFACE_2} !important;
  border-radius: 0 !important;
  padding: 6px 16px 10px !important;
  margin: 0 !important;
  gap: 10px !important;
  border-bottom: 2px solid {ACCENT} !important;
}}
#dash-filter-row .dash-filter select,
#dash-filter-row .dash-filter input {{
  background: {BG_ALT} !important;
  color: {TEXT} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 6px !important;
  font-size: 12px !important;
}}
#dash-filter-row > .wrap, #dash-filter-row > div {{
  margin-top: 0 !important; padding-top: 0 !important;
}}

/* ── Findings dashboard: fullscreen centering fix ─────────────────────────
   Gradio's built-in fullscreen toggle (the expand icon on the HTML block)
   wraps the block in a fixed-position layer but does not reliably reset the
   width/margin the block had in the normal grid layout, which can leave the
   table looking shifted left with empty space on the right. Force it to
   truly fill and center whenever fullscreen is active, regardless of which
   internal class name this Gradio version uses for it. */
#findings-table:fullscreen,
#findings-table.fullscreen,
#findings-table[data-fullscreen="true"] {{
  width: 100vw !important;
  max-width: 100vw !important;
  height: 100vh !important;
  max-height: 100vh !important;
  margin: 0 !important;
  left: 0 !important;
  right: 0 !important;
  top: 0 !important;
  display: flex !important;
  flex-direction: column !important;
  align-items: stretch !important;
  justify-content: flex-start !important;
  background: {BG} !important;
  overflow: auto !important;
}}
#findings-table:fullscreen > div,
#findings-table.fullscreen > div {{
  width: 100% !important;
  max-width: 100% !important;
  margin: 0 auto !important;
}}

/* ── Floating chat widget ───────────────────────────────────────────────── */
/* Targets both #aiq-chat-toggle-btn itself AND #aiq-chat-toggle-btn button —
   different Gradio versions put elem_id on the component's outer wrapper div
   vs. directly on the inner <button>, so we cover both to be safe. */
#aiq-chat-toggle-btn {{
  position: fixed !important;
  bottom: 24px !important;
  right: 26px !important;
  width: 58px !important;
  height: 58px !important;
  min-width: 58px !important;
  z-index: 10001 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}}
#aiq-chat-toggle-btn button,
#aiq-chat-toggle-btn.aiq-active {{
  width: 58px !important;
  height: 58px !important;
  border-radius: 50% !important;
  background: {ACCENT_GRAD} !important;
  border: none !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  cursor: pointer !important;
  box-shadow: 0 10px 30px rgba(79,124,255,.45) !important;
  transition: transform .15s ease, box-shadow .15s ease !important;
  user-select: none !important;
  font-size: 24px !important;
  line-height: 1 !important;
  padding: 0 !important;
}}
#aiq-chat-toggle-btn:hover button {{ transform: scale(1.07); box-shadow: 0 12px 36px rgba(79,124,255,.55); }}
#aiq-chat-toggle-btn.aiq-active button {{ background: {SURFACE_2} !important; }}

#aiq-chat-panel {{
  display: none;
  position: fixed !important;
  bottom: 96px;
  right: 24px;
  width: 420px;
  max-width: calc(100vw - 32px);
  height: 640px;
  max-height: calc(100vh - 140px);
  background: {SURFACE} !important;
  border: 1px solid {BORDER} !important;
  border-radius: 18px !important;
  box-shadow: 0 24px 70px rgba(0,0,0,.6);
  z-index: 10000;
  overflow-y: auto;
  padding: 16px !important;
}}
#aiq-chat-panel.aiq-open {{ display: block; }}

#aiq-chat-header {{
  display: flex; align-items: center; justify-content: space-between;
  padding-bottom: 10px; margin-bottom: 10px;
  border-bottom: 1px solid {BORDER};
}}
#aiq-chat-close-btn, #aiq-chat-close-btn button {{
  cursor: pointer !important;
  color: {TEXT_DIM} !important;
  font-size: 16px !important;
  line-height: 1 !important;
  width: 28px !important;
  height: 28px !important;
  min-width: 28px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  border-radius: 8px !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  padding: 0 !important;
}}
#aiq-chat-close-btn button:hover {{ background: {SURFACE_2} !important; color: {TEXT} !important; }}

.status-bar {{
  background: {SURFACE_2}; border: 1px solid {BORDER}; border-radius: 10px;
  padding: 8px 12px; font-size: 12px; color: {TEXT_DIM}; margin-bottom: 8px;
}}
"""


# ── Floating chat toggle button + open/close script ─────────────────────────
# PREVIOUS APPROACH (didn't work): a raw <div onclick="...— stripped by
# gr.HTML()'s sanitizer, then a delegated document click-listener registered
# via gr.Blocks(js=...) — still didn't fire reliably, most likely because the
# Blocks-constructor-level `js` parameter is not consistently supported/timed
# the same way across Gradio versions (unlike per-component event JS, which
# is a core, guaranteed part of Gradio's own click-handling code).
#
# CURRENT APPROACH: the toggle/close controls are now REAL gr.Button()
# components (see build_ui() below), wired with `.click(fn=None, js="...")`.
# fn=None means no server round-trip — the click is handled entirely by the
# small JS snippet, so it's just as instant as the old div hack, but the
# click itself is captured by Gradio's own framework-level button handler
# instead of depending on a raw onclick attribute or a delegated listener
# surviving HTML sanitization / constructor-JS timing. This is the same
# mechanism every other button in this file already uses successfully
# (iso_btn.click, client_btn.click, etc.) — just with js= instead of fn=.
CHAT_TOGGLE_JS = """
() => {
  var panel  = document.getElementById('aiq-chat-panel');
  var toggle = document.getElementById('aiq-chat-toggle-btn');
  if (panel)  { panel.classList.toggle('aiq-open'); }
  if (toggle) {
    toggle.classList.toggle('aiq-active');
    var btn = toggle.querySelector('button') || toggle;
    var isOpen = toggle.classList.contains('aiq-active');
    btn.textContent = isOpen ? '✕' : '💬';
  }
}
"""

CHAT_CLOSE_JS = """
() => {
  var panel  = document.getElementById('aiq-chat-panel');
  var toggle = document.getElementById('aiq-chat-toggle-btn');
  if (panel)  { panel.classList.remove('aiq-open'); }
  if (toggle) {
    toggle.classList.remove('aiq-active');
    var btn = toggle.querySelector('button') || toggle;
    btn.textContent = '💬';
  }
}
"""

# Suggested-question chips still live inside a gr.HTML() block (they're a
# generated list, not worth being individual gr.Button components), so they
# still need the onclick-attribute-was-stripped workaround: a delegated
# listener. Registered via app.load(..., js=...) (see build_ui()) rather than
# the Blocks(js=...) constructor — .load() is a normal Gradio event, so it
# fires through the same reliable event pipeline as every button below,
# after the page has actually mounted. Guarded with a flag so it only
# attaches once even if .load() fires more than once.
SUGGESTED_QUESTION_DELEGATION_JS = """
() => {
  if (window.__aiqSuggestionListenerAttached) { return; }
  window.__aiqSuggestionListenerAttached = true;
  document.addEventListener('click', function (e) {
    var suggestion = e.target.closest('[data-suggested-question]');
    if (suggestion) {
      var textarea = document.querySelector('#chat-input textarea');
      if (textarea) {
        textarea.value = suggestion.getAttribute('data-suggested-question');
        textarea.dispatchEvent(new Event('input', { bubbles: true }));
        textarea.focus();
      }
    }
  });
}
"""


# ── Badges ────────────────────────────────────────────────────────────────────

def _status_badge(status: str) -> str:
    colour = STATUS_COLOURS.get(status.lower(), "#5B6785")
    return (
        f'<span style="background:{colour};color:white;padding:3px 10px;'
        f'border-radius:12px;font-size:12px;font-weight:700;letter-spacing:.02em">'
        f'{status.upper()}</span>'
    )


def _priority_badge(priority: str) -> str:
    colour = PRIORITY_COLOURS.get(priority.lower(), "#5B6785")
    return (
        f'<span style="background:{colour};color:white;padding:2px 8px;'
        f'border-radius:8px;font-size:11px;font-weight:700">{priority.upper()}</span>'
    )


def _confidence_badge(label: str, score: float) -> str:
    colour = CONFIDENCE_COLOURS.get(label, "#5B6785")
    return (
        f'<span style="background:{colour};color:white;padding:2px 8px;'
        f'border-radius:8px;font-size:11px;font-weight:700">{label} ({score:.2f})</span>'
    )


def _iso_clause_badges(iso_clauses) -> str:
    """Render ISO clause IDs as small dark chips."""
    if not iso_clauses:
        return f"<span style='color:{TEXT_DIM};font-size:11px'>&mdash;</span>"
    if isinstance(iso_clauses, str):
        iso_clauses = [c.strip() for c in iso_clauses.replace(",", " ").split() if c.strip()]
    return " ".join(
        f'<span style="background:{SURFACE_3};border:1px solid {BORDER};color:{ACCENT};'
        f'padding:1px 7px;border-radius:6px;font-size:10px;font-weight:600;'
        f'margin:1px;display:inline-block">{c}</span>'
        for c in iso_clauses
    )


# ── Result cards (Document Manager) ──────────────────────────────────────────

def _result_card(success: bool, title: str, detail: str, count: int | None = None) -> str:
    """
    Styled status card for ingestion results — replaces plain emoji textboxes.
    Shows a large count number when available (chunks / ontology nodes).
    Shows a green check icon next to the title on success.
    """
    colour = SUCCESS if success else DANGER
    count_html = (
        f'<div style="font-size:34px;font-weight:800;color:{colour};line-height:1;margin-bottom:2px">'
        f'{count}</div>'
        if count is not None else ""
    )
    check_html = (
        f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="{SUCCESS}" '
        f'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex-shrink:0"><circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/></svg>'
        if success else ""
    )
    return f"""
    <div style="background:{SURFACE_2};border:1px solid {BORDER};border-left:4px solid {colour};
                border-radius:10px;padding:16px 18px;display:flex;align-items:center;gap:16px">
      {count_html}
      <div>
        <div style="font-size:14px;font-weight:700;color:{TEXT};margin-bottom:2px;
                    display:flex;align-items:center;gap:6px">{check_html}{title}</div>
        <div style="font-size:12.5px;color:{TEXT_DIM}">{detail}</div>
      </div>
    </div>
    """


def _idle_card(text: str) -> str:
    return (
        f'<div style="background:{SURFACE_2};border:1px dashed {BORDER};border-radius:10px;'
        f'padding:16px 18px;color:{TEXT_DIM};font-size:12.5px">{text}</div>'
    )


# ── Score gauge HTML ──────────────────────────────────────────────────────────

def render_score_gauge(score: float) -> str:
    """Render an SVG circular gauge showing the compliance score, on a soft
    pastel gradient card so it reads as lighter/friendlier than a flat dark tile."""
    clamped = max(0.0, min(100.0, score))
    if clamped >= 75:
        colour = PASTEL_GREEN
    elif clamped >= 50:
        colour = PASTEL_AMBER
    else:
        colour = PASTEL_RED

    circumference = 339.3
    offset = circumference * (1 - clamped / 100)

    return f"""
    <div style="text-align:center;padding:20px;
                background:radial-gradient(circle at 50% 30%,{_tint(colour, .22)},{_tint(colour, .05)} 70%);
                border:1px solid {_tint(colour, .45)};
                border-radius:16px;box-shadow:0 8px 24px {_tint(colour, .14)}">
      <svg width="160" height="160" viewBox="0 0 120 120">
        <circle cx="60" cy="60" r="54" fill="none" stroke="{_tint(colour, .18)}" stroke-width="12"/>
        <circle cx="60" cy="60" r="54" fill="none" stroke="{colour}" stroke-width="12"
                stroke-dasharray="{circumference}" stroke-dashoffset="{offset}"
                stroke-linecap="round"
                transform="rotate(-90 60 60)"/>
        <text x="60" y="55" text-anchor="middle" font-size="22" font-weight="800"
              fill="{colour}">{clamped:.0f}</text>
        <text x="60" y="72" text-anchor="middle" font-size="11"
              fill="{TEXT_DIM}">out of 100</text>
      </svg>
      <p style="font-size:14px;color:{TEXT};font-weight:700;margin:0">Compliance Score</p>
    </div>
    """


# ── Findings dashboard HTML ──────────────────────────────────────────────────

def render_summary_cards(summary: dict) -> str:
    """Render summary stat cards above the findings table — soft pastel-tinted
    'glass' cards (translucent colour wash + solid accent border) rather than
    flat dark tiles, so the Run Audit tab reads as lighter and more colourful."""
    cards = [
        ("Total Findings",  summary.get("total_findings", 0),      PASTEL_BLUE),
        ("Compliant",       summary.get("compliant_count", 0),      PASTEL_GREEN),
        ("Partial",         summary.get("partial_count", 0),        PASTEL_AMBER),
        ("Non-Compliant",   summary.get("noncompliant_count", 0),   PASTEL_RED),
        ("High Confidence", summary.get("high_confidence", 0),      PASTEL_VIOLET),
        ("Low Confidence",  summary.get("low_confidence", 0),       PASTEL_CYAN),
    ]
    card_html = "".join([
        f"""<div style="background:linear-gradient(160deg,{_tint(c, .20)},{_tint(c, .06)});
                border:1px solid {_tint(c, .45)};border-top:3px solid {c};
                color:white;padding:14px 20px;border-radius:14px;
                text-align:center;flex:1;min-width:100px;
                box-shadow:0 6px 18px {_tint(c, .12)}">
              <div style="font-size:26px;font-weight:800;color:{c}">{v}</div>
              <div style="font-size:11px;color:{TEXT_DIM};margin-top:4px;font-weight:600;
                          letter-spacing:.02em;text-transform:uppercase">{label}</div>
            </div>"""
        for label, v, c in cards
    ])
    return f'<div style="display:flex;gap:10px;flex-wrap:wrap;margin-bottom:16px">{card_html}</div>'


# Model colour palette — one distinct colour per model slot
MODEL_COLOURS = [ACCENT, ACCENT_2, "#16C784", "#F5A623", "#FF4757"]

def _model_colour(model_idx: int) -> str:
    return MODEL_COLOURS[model_idx % len(MODEL_COLOURS)]


def _findings_table_head(border_colour: str) -> str:
    """Shared <thead> for both dashboard renderers — Gap/Recommendation bold + coloured."""
    return f"""
      <thead>
        <tr style="background:{SURFACE_2};border-bottom:2px solid {border_colour}">
          <th style="padding:10px;text-align:left;border-right:2px solid {border_colour};
                     background:{SURFACE_3};color:{TEXT};font-weight:700">Client Section</th>
          <th style="padding:10px;text-align:left;background:{SURFACE_3};color:{TEXT};
                     font-weight:700">ISO Clauses</th>
          <th style="padding:10px;text-align:left;color:{TEXT};font-weight:700">Status</th>
          <th style="padding:10px;text-align:left;color:{TEXT};font-weight:700">Priority</th>
          <th style="padding:10px;text-align:left;color:{TEXT};font-weight:700">Confidence</th>
          <th style="padding:10px;text-align:left;color:{GAP_COLOUR};font-weight:800">Gap</th>
          <th style="padding:10px;text-align:left;color:{REC_COLOUR};font-weight:800">Recommendation</th>
          <th style="padding:10px;text-align:left;color:{TEXT};font-weight:700">ISO Evidence</th>
          <th style="padding:10px;text-align:left;color:{TEXT};font-weight:700">Client Evidence</th>
          <th style="padding:10px;text-align:left;color:{TEXT};font-weight:700">Timeline</th>
        </tr>
      </thead>"""


def _expandable_cell(text: str, preview_chars: int = 240) -> str:
    """
    Render a table cell's text so the FULL value is always reachable,
    regardless of column width.

    FIX (findings dashboard — ISO/client evidence "not fully visible"):
    the previous cells were capped at max-width:160px with only
    word-wrap:break-word. That's not literal CSS truncation, but at
    160px a normal evidence paragraph (often 200-500+ characters) wraps
    into a very tall, narrow, awkward sliver of text that's genuinely
    hard to read in full — which is what was being reported as
    "not fully visible" even though no character data was actually being
    dropped anywhere in the pipeline.

    Short text (<= preview_chars) renders directly, no interaction
    needed. Longer text renders a truncated preview inside a native
    HTML <details> element with a "show full text" toggle — clicking it
    reveals the COMPLETE untruncated string. This uses plain HTML/CSS
    only (no JS), so it works inside Gradio's gr.HTML() the same as the
    rest of this dashboard.
    """
    text = (text or "").strip() or "—"

    if len(text) <= preview_chars:
        return f'<div style="white-space:normal;word-wrap:break-word">{text}</div>'

    preview = text[:preview_chars].rsplit(" ", 1)[0] + "…"

    return f"""<details>
      <summary style="white-space:normal;word-wrap:break-word;cursor:pointer;list-style:none">
        {preview}
        <span style="color:{ACCENT};font-size:11px;font-weight:700;white-space:nowrap"> [show full text]</span>
      </summary>
      <div style="white-space:normal;word-wrap:break-word;margin-top:6px;padding-top:6px;
                  border-top:1px dashed {BORDER}">{text}</div>
    </details>"""


def _findings_row(f: dict, border_colour: str) -> str:
    conf       = f.get("_confidence", {})
    conf_label = conf.get("label", "Low")
    conf_score = conf.get("score", 0.0)
    client_sec = f.get("client_section") or f.get("clause_id", "—")
    iso_cls    = f.get("iso_clauses") or [f.get("clause_id", "")]

    return f"""
    <tr style="border-bottom:1px solid {BORDER}">
      <td style="padding:10px;font-weight:700;white-space:nowrap;
                 border-right:2px solid {border_colour};color:{TEXT}">{client_sec}</td>
      <td style="padding:10px;min-width:120px">{_iso_clause_badges(iso_cls)}</td>
      <td style="padding:10px">{_status_badge(f.get("status",""))}</td>
      <td style="padding:10px">{_priority_badge(f.get("priority",""))}</td>
      <td style="padding:10px">{_confidence_badge(conf_label, conf_score)}</td>
      <td style="padding:10px;min-width:220px;max-width:320px;font-size:12px;
                 color:{TEXT};border-left:2px solid {GAP_COLOUR}22">{_expandable_cell(f.get("gap",""))}</td>
      <td style="padding:10px;min-width:220px;max-width:320px;font-size:12px;
                 color:{TEXT};border-left:2px solid {REC_COLOUR}22">{_expandable_cell(f.get("recommendation",""))}</td>
      <td style="padding:10px;min-width:220px;max-width:320px;font-size:12px;color:{TEXT_DIM}">{_expandable_cell(f.get("iso_evidence",""))}</td>
      <td style="padding:10px;min-width:220px;max-width:320px;font-size:12px;color:{TEXT_DIM}">{_expandable_cell(f.get("client_evidence",""))}</td>
      <td style="padding:10px;white-space:nowrap;color:{TEXT}">{f.get("timeline","")} days</td>
    </tr>"""


def render_dashboard(findings: list[dict], summary: dict) -> str:
    """Render consensus dashboard — clean static HTML table, no JS."""
    if not findings:
        return (
            f"<p style='color:{TEXT_DIM};text-align:center;padding:40px'>"
            "No findings yet. Run an audit first.</p>"
        )

    nc   = sum(1 for f in findings if f.get("status","").lower() == "non-compliant")
    part = sum(1 for f in findings if f.get("status","").lower() == "partial")
    comp = sum(1 for f in findings if f.get("status","").lower() == "compliant")

    rows = [_findings_row(f, ACCENT) for f in findings]

    return f"""
    <div style="font-family:'Inter',sans-serif">
      <div style="background:{SURFACE_2};color:{TEXT};padding:10px 18px;border-radius:10px 10px 0 0;
                  display:flex;align-items:center;justify-content:space-between;
                  border:1px solid {BORDER};border-bottom:none">
        <span style="font-size:14px;font-weight:700">Consensus Findings</span>
        <span style="font-size:12px;color:{TEXT_DIM}">
          {len(findings)} total &nbsp;|&nbsp;
          <span style="color:{SUCCESS};font-weight:700">{comp} compliant</span> &nbsp;
          <span style="color:{WARNING};font-weight:700">{part} partial</span> &nbsp;
          <span style="color:{DANGER};font-weight:700">{nc} non-compliant</span>
        </span>
      </div>
      <div style="overflow-x:auto;border:1px solid {BORDER};border-top:none;border-radius:0 0 10px 10px">
        <table style="width:100%;border-collapse:collapse;font-size:13px">
          {_findings_table_head(ACCENT)}
          <tbody>{"".join(rows)}</tbody>
        </table>
      </div>
    </div>"""


def render_dashboard_per_model(findings: list[dict], summary: dict) -> str:
    """
    Render per-model dashboard — findings grouped by model, each with colour header.
    Pure static HTML, no JS. Filtering is done server-side before calling this.
    """
    if not findings:
        return (
            f"<p style='color:{TEXT_DIM};text-align:center;padding:40px'>"
            "No findings yet. Run an audit first.</p>"
        )

    from collections import OrderedDict
    groups: OrderedDict = OrderedDict()
    for f in findings:
        model = f.get("_source_model", "Unknown")
        groups.setdefault(model, []).append(f)

    sections = []
    for model_idx, (model_name, model_findings) in enumerate(groups.items()):
        colour = MODEL_COLOURS[model_idx % len(MODEL_COLOURS)]
        nc   = sum(1 for f in model_findings if f.get("status","").lower() == "non-compliant")
        part = sum(1 for f in model_findings if f.get("status","").lower() == "partial")
        comp = sum(1 for f in model_findings if f.get("status","").lower() == "compliant")

        rows = [_findings_row(f, colour) for f in model_findings]

        sections.append(f"""
        <div style="margin-bottom:28px">
          <div style="background:{colour};color:white;padding:12px 18px;border-radius:10px 10px 0 0;
                      display:flex;align-items:center;justify-content:space-between">
            <span style="font-size:14px;font-weight:700">Model: {model_name}</span>
            <span style="font-size:12px;opacity:0.9">
              {len(model_findings)} findings &nbsp;|&nbsp;
              {comp} compliant &nbsp; {part} partial &nbsp; {nc} non-compliant
            </span>
          </div>
          <div style="overflow-x:auto;border:1px solid {BORDER};border-top:none;border-radius:0 0 10px 10px">
            <table style="width:100%;border-collapse:collapse;font-size:13px">
              {_findings_table_head(colour)}
              <tbody>{"".join(rows)}</tbody>
            </table>
          </div>
        </div>""")

    return f'<div style="font-family:\'Inter\',sans-serif">{"".join(sections)}</div>'


# ── Handler functions ──────────────────────────────────────────────────────────

def handle_ingest_iso(iso_files=None) -> str:
    """
    Validate the ISO 27001:2022 OKF ontology graph.

    ISO no longer runs on uploaded PDFs — the knowledge base is the fixed,
    structured data/framework/iso27001_2022.json, loaded once into an
    ontology graph (okf/ontology.py). iso_files is accepted for backward
    compatibility with the existing button wiring but is ignored: there is
    nothing to upload on the ISO side anymore.
    """
    if iso_files:
        logger.info("OKF is active for ISO — ignoring uploaded ISO PDFs; nothing to upload here anymore.")

    try:
        result = ingest_iso_documents()
        if result["status"] == "failed":
            return _result_card(
                False, "Couldn't validate",
                "Check that the framework file is present and valid.",
            )
        return _result_card(
            True, "Framework Validated",
            "Ready to use in your audit.",
            count=result["node_count"],
        )
    except Exception as e:
        logger.error(f"OKF ontology validation error: {e}")
        return _result_card(False, "Couldn't validate", str(e))


def handle_ingest_iso_pdf(iso_pdf_files) -> str:
    """
    Ingest an ADDITIONAL ISO/framework document as a plain PDF — e.g. ISO
    27002, ISO 27017, an internal control framework. Entirely separate from
    the OKF ontology above (which stays the primary, always-on ISO
    27001:2022 source): this evidence gets layered alongside OKF's output
    at audit time, never replacing it. Uploading again here replaces
    whatever secondary PDF(s) were previously ingested.
    """
    if not iso_pdf_files:
        return _result_card(
            False, "No file chosen",
            "Choose a PDF to import first.",
        )

    paths = [f if isinstance(f, str) else f.name for f in iso_pdf_files]

    try:
        result = ingest_iso_pdf_documents(paths)
        if result["status"] == "failed":
            return _result_card(
                False, "Import failed",
                "Check that the PDF contains readable text.",
            )
        return _result_card(
            True, "Document Imported",
            "Ready to use in your audit.",
            count=result["chunk_count"],
        )
    except Exception as e:
        logger.error(f"Secondary ISO PDF ingestion error: {e}")
        return _result_card(False, "Import failed", str(e))


def handle_ingest_client(client_files) -> str:
    """Handle client policy document ingestion."""
    if not client_files:
        return _result_card(False, "No files chosen", "Choose one or more PDF files first.")

    paths = [f if isinstance(f, str) else f.name for f in client_files]

    try:
        result = ingest_client_documents(paths)
        return _result_card(
            True, "Documents Imported",
            "Ready to use in your audit.",
            count=result["chunk_count"],
        )
    except Exception as e:
        logger.error(f"Client ingestion error: {e}")
        return _result_card(False, "Import failed", str(e))


def handle_run_audit(
    query: str,
    clause_filter: str,
    selected_models: list[str],
    export_reports: bool,
    audit_mode: str,
    iso_source_choice: str,
    state: dict,
    chat_session: dict,
) -> tuple[str, str, str, dict, dict]:
    """
    Run the full audit pipeline and return UI components.

    audit_mode controls whether findings are merged (consensus) or shown
    per-model (all findings from all models separately).

    iso_source_choice is the human-readable Radio label from the UI —
    mapped here to the internal "okf" / "secondary" / "both" value that
    api.pipeline.run_audit()/run_audit_per_model() expect.

    Returns:
        (gauge_html, summary_html, dashboard_html, updated_state, updated_chat_session)
    """
    if not query.strip():
        empty = render_score_gauge(0)
        return empty, "", "<p>Please enter an audit query.</p>", state, chat_session

    models = selected_models if selected_models else OLLAMA_MODELS
    use_per_model = (audit_mode == "Per-Model (show all)")

    iso_source_map = {
        "ISO 27001:2022 (OKF) only":        "okf",
        "Additional framework PDF only":    "secondary",
        "Both (OKF + additional PDF)":      "both",
    }
    iso_source = iso_source_map.get(iso_source_choice, "both")

    try:
        if use_per_model:
            result = run_audit_per_model(
                query=query,
                clause_filter=clause_filter,
                models=models,
                export=export_reports,
                iso_source=iso_source,
            )
        else:
            result = run_audit(
                query=query,
                clause_filter=clause_filter,
                models=models,
                export=export_reports,
                iso_source=iso_source,
            )

        findings = result["findings"]
        summary  = result["summary"]

        # ── Terminal-only correction visibility ─────────────────────────────
        # These notes (clause relabeling / evidence-mismatch flags from
        # consensus/engine.py's reconcile_clause_id_with_evidence) are
        # deliberately kept OUT of "gap"/"recommendation" so the dashboard
        # and exported reports stay clean. Print them server-side here so
        # they're still visible to you when running via the Gradio UI,
        # same as the CLI path in main.py.
        corrections = [f for f in findings if f.get("_correction_note")]
        if corrections:
            print(f"\n{'='*60}")
            print(f"CLAUSE CORRECTIONS ({len(corrections)} finding(s) flagged)")
            print(f"{'='*60}")
            for f in corrections:
                print(f"  [{f.get('clause_id')}] {f['_correction_note']}")
            print(f"{'='*60}\n")

        state["findings"]      = findings
        state["summary"]       = summary
        state["model_results"] = result["model_results"]
        state["report_paths"]  = result["report_paths"]
        state["query"]         = query
        state["audit_mode"]    = audit_mode

        # ── Sync chatbot context with fresh audit results ──────────────────────
        chat_session = sync_session_from_state(state, chat_session)

        gauge_html   = render_score_gauge(summary.get("overall_score", 0))
        summary_html = render_summary_cards(summary)

        if use_per_model:
            dashboard = render_dashboard_per_model(findings, summary)
        else:
            dashboard = render_dashboard(findings, summary)

        return gauge_html, summary_html, dashboard, state, chat_session

    except Exception as e:
        logger.error(f"Audit pipeline error: {e}", exc_info=True)
        gauge = render_score_gauge(0)
        return gauge, "", f"<p style='color:{DANGER}'>Audit failed: {str(e)}</p>", state, chat_session


def handle_review_action(
    finding_index: int,
    action: str,
    comment: str,
    state: dict,
) -> tuple[str, dict]:
    """Apply a human review decision to a finding."""
    findings = state.get("findings", [])

    if not findings or finding_index < 0 or finding_index >= len(findings):
        return "Invalid finding index.", state

    findings[finding_index]["_review"] = {
        "action":    action,
        "comment":   comment,
        "timestamp": datetime.now().isoformat(),
    }
    state["findings"] = findings
    return f"Finding {finding_index + 1} marked as: {action}", state


def handle_export(state: dict) -> str:
    """Return paths of exported reports."""
    paths = state.get("report_paths", {})
    if not paths:
        return "No reports generated. Run an audit first."
    lines = [f"**{k.upper()}**: `{v}`" for k, v in paths.items() if v]
    return "\n\n".join(lines) if lines else "No reports to show."


def load_history() -> list[str]:
    """List recent audit history files."""
    files = sorted(Path(HISTORY_DIR).glob("audit_*.json"), reverse=True)[:20]
    return [f.name for f in files]


def load_history_entry(filename: str) -> tuple[str, str, str]:
    """Load a historical audit run and render it."""
    path = Path(HISTORY_DIR) / filename
    if not path.exists():
        return render_score_gauge(0), "", "<p>File not found.</p>"
    try:
        with open(path) as f:
            data = json.load(f)

        summary  = data.get("summary", {})
        findings = data.get("findings", [])

        for finding in findings:
            if "_confidence" not in finding:
                finding["_confidence"] = {
                    "score": finding.get("confidence_score", 0.5),
                    "label": finding.get("confidence_label", "Medium"),
                }

        gauge        = render_score_gauge(summary.get("overall_score", 0))
        summary_html = render_summary_cards(summary)
        dashboard    = render_dashboard(findings, summary)
        return gauge, summary_html, dashboard

    except Exception as e:
        return render_score_gauge(0), "", f"<p>Failed to load: {e}</p>"


# ── Chatbot handlers ───────────────────────────────────────────────────────────

def handle_chat_message(
    user_message: str,
    chat_history: list[list[str | None]],
    chat_session: dict,
):
    """
    Process one user message, streaming the assistant's reply back token by
    token so the chat UI updates live instead of freezing until the full
    (potentially slow, for large local models) response is ready.

    Args:
        user_message : text typed by the user
        chat_history : Gradio chatbot history [[user, assistant], ...]
        chat_session : serialised ChatSession from gr.State

    Yields:
        (updated_chat_history, cleared_input, updated_chat_session)
    """
    if not user_message.strip():
        yield chat_history, "", chat_session
        return

    # Show the user's message immediately, with an empty assistant bubble
    # that fills in as tokens stream back — this is what actually fixes the
    # "feels slow" complaint: a 70B-class local model can take a while to
    # finish, but the UI should never sit frozen while it does.
    base_history = chat_history + [
        {"role": "user",      "content": user_message},
        {"role": "assistant", "content": ""},
    ]

    for partial_reply, chat_session in chat_stream(user_message, chat_session):
        chat_history = base_history[:-1] + [
            {"role": "assistant", "content": partial_reply or "…"}
        ]
        yield chat_history, "", chat_session


def handle_load_report_for_chat(
    filename: str,
    chat_history: list[list[str | None]],
    chat_session: dict,
) -> tuple[str, list[list[str | None]], str, dict]:
    """Load a past audit JSON into the chat session."""
    status, chat_session = load_history_into_session(filename, chat_session)
    session_status       = get_session_status(chat_session)

    if "loaded" in status.lower() or status.strip().startswith(("Loaded", "loaded")):
        chat_history = chat_history + [
            {
                "role": "assistant",
                "content": (
                    f"**Report loaded:** `{filename}`\n\n"
                    f"You can now ask me questions about this audit. "
                    f"Try: *'What were the top non-compliant clauses?'* or "
                    f"*'Give me remediation steps for the critical findings.'*"
                ),
            }
        ]

    return status, chat_history, session_status, chat_session


def handle_clear_chat(
    chat_session: dict,
) -> tuple[list, str, dict]:
    """Clear conversation history but keep audit context."""
    from chat.chatbot import ChatSession
    session = ChatSession.from_dict(chat_session)
    session.clear()
    status = get_session_status(session.to_dict())
    welcome = [{"role": "assistant", "content": "Conversation cleared. Audit context is still loaded — ask away!"}]
    return welcome, status, session.to_dict()


def handle_sync_chat_from_audit(
    state: dict,
    chat_session: dict,
    chat_history: list,
) -> tuple[list, str, dict]:
    """
    Called by a button to manually sync chatbot context from the current audit.
    Also appends a confirmation message to the chat.
    """
    chat_session   = sync_session_from_state(state, chat_session)
    session_status = get_session_status(chat_session)

    query    = state.get("query", "N/A")
    findings = state.get("findings", [])
    summary  = state.get("summary", {})
    score    = summary.get("overall_score", 0)

    if findings:
        confirm_msg = (
            f"**Audit context refreshed.**\n\n"
            f"**Query:** {query}\n"
            f"**Score:** {score:.1f} / 100\n"
            f"**Findings:** {len(findings)}\n\n"
            f"Ask me anything about this audit!"
        )
    else:
        confirm_msg = (
            "No audit data found in current session. "
            "Please run an audit first (Run Audit tab) or load a report from the panel below."
        )

    chat_history = chat_history + [{"role": "assistant", "content": confirm_msg}]
    return chat_history, session_status, chat_session


def _make_suggested_questions_html() -> str:
    """Render clickable suggested question chips as HTML.

    Uses a data-suggested-question attribute rather than an onclick="..."
    attribute — Gradio's HTML sanitizer strips inline event-handler
    attributes from gr.HTML() content, so onclick here would silently never
    fire. The click is instead handled by the delegated listener registered
    in SUGGESTED_QUESTION_DELEGATION_JS (see that constant for details).
    """
    import html as _html

    questions = [
        "What are the top non-compliant clauses?",
        "List all critical priority findings",
        "Summarise the overall compliance score",
        "Which clauses have low confidence findings?",
        "Give me remediation steps for the highest-risk gaps",
        "How many findings passed the hallucination guard?",
    ]
    buttons = "".join([
        f'<button data-suggested-question="{_html.escape(q, quote=True)}"'
        f' style="background:{SURFACE_3};border:1px solid {BORDER};color:{TEXT};padding:6px 12px;'
        f'border-radius:16px;font-size:11.5px;cursor:pointer;margin:3px;white-space:nowrap;'
        f'font-weight:500">'
        f'{q}</button>'
        for q in questions
    ])
    return (
        f'<div style="padding:6px 0;line-height:2.1">'
        f'<p style="font-size:11px;color:{TEXT_DIM};margin:0 0 6px;font-weight:600;'
        f'text-transform:uppercase;letter-spacing:.03em">Try asking</p>'
        f'{buttons}</div>'
    )


# ── Gradio UI definition ───────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    """Build and return the complete Gradio UI."""

    with gr.Blocks(title=GRADIO_TITLE, css=CUSTOM_CSS) as app:

        # ── Shared state ──────────────────────────────────────────────────────
        state        = gr.State({})          # main audit state
        chat_session = gr.State({})          # chatbot session (ChatSession.to_dict())

        # Tab 3 outputs — declared here so Tab 2's run_btn can write to them.
        # Rendered as invisible placeholders; the real visible components
        # are re-declared inside Tab 3 and linked via .then() after run_btn.
        dashboard_out        = gr.HTML(value="", label="", visible=False)
        dash_filter_model    = gr.State("All Models")
        dash_filter_status   = gr.State("All")
        dash_filter_priority = gr.State("All")
        dash_filter_conf     = gr.State("All")
        dash_sort            = gr.State("Clause (normative first)")

        # ── Header ────────────────────────────────────────────────────────────
        gr.HTML(f"""
        <div class="auditlens-header">
          <div class="logo-mark">
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>
              <path d="m9 12 2 2 4-4"/>
            </svg>
          </div>
          <div>
            <h1 style="font-size:1.7rem;font-weight:800;color:{TEXT};margin:0;letter-spacing:-0.02em">
              AuditLens
            </h1>
            <p style="color:{TEXT_DIM};margin:2px 0 0;font-size:13px">
              AI-Powered Compliance Audit Platform
            </p>
          </div>
        </div>
        """)

        with gr.Tabs():

            # ── Tab 1: Document Manager ───────────────────────────────────────
            with gr.TabItem("Setup"):
                gr.HTML(f"""
                <div style="margin: 4px 0 20px">
                  <div style="font-size:11px;font-weight:700;color:{ACCENT_2};
                              text-transform:uppercase;letter-spacing:.08em;margin-bottom:6px">
                    Setup
                  </div>
                  <h2 style="font-size:22px;font-weight:700;color:{TEXT};margin:0 0 4px;
                             letter-spacing:-0.01em">
                    Prepare Your Audit
                  </h2>
                  <p style="font-size:13.5px;color:{TEXT_DIM};margin:0">
                    Load your framework and upload documents to get started.
                  </p>
                </div>
                """)

                with gr.Row(equal_height=True):
                    with gr.Column():
                        with gr.Group(elem_classes=["doc-card"]):
                            gr.HTML(f"""
                            <div class="doc-card-header">
                              <div class="doc-card-icon" style="background:{ACCENT_GRAD}">
                                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M8 3H7a2 2 0 0 0-2 2v5a2 2 0 0 1-2 2 2 2 0 0 1 2 2v5c0 1.1.9 2 2 2h1"/><path d="M16 21h1a2 2 0 0 0 2-2v-5c0-1.1.9-2 2-2a2 2 0 0 1-2-2V5a2 2 0 0 0-2-2h-1"/></svg>
                              </div>
                              <div>
                                <div class="doc-card-title">JSON Framework</div>
                                <div class="doc-card-sub">Built-in</div>
                              </div>
                            </div>
                            """)
                            with gr.Column(elem_classes=["doc-card-body"]):
                                gr.HTML(
                                    '<p class="doc-card-desc">Already loaded.<br>'
                                    'Click &ldquo;Load Standard&rdquo; to validate.</p>'
                                )
                            iso_btn    = gr.Button("Load Standard", variant="primary")
                            iso_status = gr.HTML(_idle_card("Ready to validate"))

                    with gr.Column():
                        with gr.Group(elem_classes=["doc-card"]):
                            gr.HTML(f"""
                            <div class="doc-card-header">
                              <div class="doc-card-icon" style="background:{ACCENT_GRAD}">
                                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/></svg>
                              </div>
                              <div>
                                <div class="doc-card-title">Insert ISO Document</div>
                              </div>
                            </div>
                            """)
                            with gr.Column(elem_classes=["doc-card-body"]):
                                gr.HTML(
                                    '<p class="doc-card-desc">Upload ISO document.</p>'
                                )
                                iso_pdf_files = gr.File(
                                    label="Choose PDF",
                                    file_count="multiple",
                                    file_types=[".pdf"],
                                )
                            iso_pdf_btn    = gr.Button("Import Document", variant="primary")
                            iso_pdf_status = gr.HTML(_idle_card("Not added yet"))

                    with gr.Column():
                        with gr.Group(elem_classes=["doc-card"]):
                            gr.HTML(f"""
                            <div class="doc-card-header">
                              <div class="doc-card-icon" style="background:{ACCENT_GRAD}">
                                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 20h16a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13c0 1.1.9 2 2 2Z"/></svg>
                              </div>
                              <div>
                                <div class="doc-card-title">Insert Client Documents</div>
                              </div>
                            </div>
                            """)
                            with gr.Column(elem_classes=["doc-card-body"]):
                                gr.HTML(
                                    '<p class="doc-card-desc">Upload your organization\'s '
                                    'policies and supporting documents.</p>'
                                )
                                client_files = gr.File(
                                    label="Choose PDF Files",
                                    file_count="multiple",
                                    file_types=[".pdf"],
                                )
                            client_btn    = gr.Button("Import Documents", variant="primary")
                            client_status = gr.HTML(_idle_card("Ready to upload"))

                iso_btn.click(
                    fn=handle_ingest_iso,
                    inputs=[],
                    outputs=[iso_status],
                )
                iso_pdf_btn.click(
                    fn=handle_ingest_iso_pdf,
                    inputs=[iso_pdf_files],
                    outputs=[iso_pdf_status],
                )
                client_btn.click(
                    fn=handle_ingest_client,
                    inputs=[client_files],
                    outputs=[client_status],
                )

            # ── Tab 2: Run Audit ──────────────────────────────────────────────
            with gr.TabItem("Audit"):
                gr.Markdown("### Configure and run compliance analysis")

                with gr.Row():
                    with gr.Column(scale=1):
                        query_input = gr.Textbox(
                            label="Audit Query / Topic",
                            placeholder="e.g. Access Control, Incident Response, 9.1",
                            lines=2,
                        )
                        clause_input = gr.Textbox(
                            label="Clause Filter (optional)",
                            placeholder="e.g. A.8.1 or 9.1",
                        )
                        model_select = gr.CheckboxGroup(
                            choices=OLLAMA_MODELS,
                            value=OLLAMA_MODELS,
                            label="LLM Models",
                        )
                        export_checkbox = gr.Checkbox(
                            label="Export Excel / Word / JSON reports",
                            value=True,
                        )
                        audit_mode_radio = gr.Radio(
                            choices=["Consensus (merged)", "Per-Model (show all)"],
                            value="Per-Model (show all)",
                            label="Dashboard Mode",
                            info=(
                                "Consensus: one merged finding per clause (conservative). "
                                "Per-Model: every model's findings shown separately."
                            ),
                        )
                        iso_source_radio = gr.Radio(
                            choices=[
                                "ISO 27001:2022 (OKF) only",
                                "Additional framework PDF only",
                                "Both (OKF + additional PDF)",
                            ],
                            value="ISO 27001:2022 (OKF) only",
                            label="ISO Evidence Source",
                            info=(
                                "Which ISO framework(s) to map client evidence against. "
                                "'Additional framework PDF' requires ingesting one first "
                                "in the Document Manager tab."
                            ),
                        )
                        run_btn = gr.Button("Run Audit", variant="primary", size="lg")

                    with gr.Column(scale=2):
                        gauge_out   = gr.HTML(render_score_gauge(0))
                        summary_out = gr.HTML()

            # ── Tab 3: Findings Dashboard ─────────────────────────────────────
            with gr.TabItem("Results"):

                # ── Sort key helper ───────────────────────────────────────────
                def _clause_sort_key(clause_id: str) -> tuple:
                    cid = str(clause_id).strip().upper()
                    if cid.startswith("A."):
                        parts = cid[2:].split(".")
                        nums = []
                        for p in parts:
                            try: nums.append(int(p))
                            except: nums.append(0)
                        while len(nums) < 3: nums.append(0)
                        return (1, nums[0], nums[1], nums[2])
                    else:
                        parts = cid.split(".")
                        nums = []
                        for p in parts:
                            try: nums.append(int(p))
                            except: nums.append(0)
                        while len(nums) < 3: nums.append(0)
                        return (0, nums[0], nums[1], nums[2])

                # ── Filter + render function ──────────────────────────────────
                def apply_dashboard_filters(s, f_model, f_status, f_priority, f_conf, f_sort):
                    findings   = s.get("findings", [])
                    summary    = s.get("summary", {})
                    audit_mode = s.get("audit_mode", "Consensus (merged)")

                    if not findings:
                        return (
                            f"<p style='color:{TEXT_DIM};text-align:center;padding:60px;font-size:14px'>"
                            "No findings yet. Run an audit first.</p>"
                        )

                    vis = findings
                    if f_model and f_model != "All Models":
                        vis = [f for f in vis if f.get("_source_model","") == f_model]
                    if f_status and f_status != "All":
                        vis = [f for f in vis if f.get("status","").lower() == f_status.lower()]
                    if f_priority and f_priority != "All":
                        vis = [f for f in vis if f.get("priority","").lower() == f_priority.lower()]
                    if f_conf and f_conf != "All":
                        vis = [f for f in vis if f.get("_confidence",{}).get("label","") == f_conf]

                    PRIORITY_RANK = {"critical":4,"high":3,"medium":2,"low":1}
                    STATUS_RANK   = {"non-compliant":3,"partial":2,"compliant":1}
                    if f_sort == "Clause":
                        vis = sorted(vis, key=lambda f: _clause_sort_key(f.get("clause_id","")))
                    elif f_sort == "Priority":
                        vis = sorted(vis, key=lambda f: PRIORITY_RANK.get(f.get("priority","").lower(),0), reverse=True)
                    elif f_sort == "Status":
                        vis = sorted(vis, key=lambda f: STATUS_RANK.get(f.get("status","").lower(),0), reverse=True)
                    elif f_sort == "Confidence":
                        vis = sorted(vis, key=lambda f: f.get("_confidence",{}).get("score",0), reverse=True)
                    elif f_sort == "Timeline":
                        vis = sorted(vis, key=lambda f: f.get("timeline",999))

                    if audit_mode == "Per-Model (show all)":
                        return render_dashboard_per_model(vis, summary)
                    return render_dashboard(vis, summary)

                # ── Column-header filter bar (inline, fused to table top) ─────
                gr.HTML(f"""
                <div style="
                  background:{SURFACE_2};
                  color:{TEXT};
                  padding:10px 16px 0 16px;
                  border-radius:10px 10px 0 0;
                  display:grid;
                  grid-template-columns: 1.2fr 1.4fr 1fr 1fr 1fr 1fr 1fr;
                  gap:10px;
                  align-items:end;
                  font-family:'Inter',sans-serif;
                ">
                  <div style="font-size:11px;font-weight:700;letter-spacing:.05em;
                              color:{TEXT_DIM};padding-bottom:4px">CLIENT SECTION</div>
                  <div style="font-size:11px;font-weight:700;letter-spacing:.05em;
                              color:{TEXT_DIM};padding-bottom:4px">ISO CLAUSES</div>
                  <div style="font-size:11px;font-weight:700;letter-spacing:.05em;
                              color:{TEXT_DIM};padding-bottom:4px">STATUS</div>
                  <div style="font-size:11px;font-weight:700;letter-spacing:.05em;
                              color:{TEXT_DIM};padding-bottom:4px">PRIORITY</div>
                  <div style="font-size:11px;font-weight:700;letter-spacing:.05em;
                              color:{TEXT_DIM};padding-bottom:4px">CONFIDENCE</div>
                  <div style="font-size:11px;font-weight:700;letter-spacing:.05em;
                              color:{TEXT_DIM};padding-bottom:4px">MODEL</div>
                  <div style="font-size:11px;font-weight:700;letter-spacing:.05em;
                              color:{TEXT_DIM};padding-bottom:4px">SORT BY</div>
                </div>
                """)

                # Dropdowns in a matching 7-column grid — visually flush with
                # the header band above, no extra label text
                with gr.Row(elem_id="dash-filter-row"):
                    t3_filter_status = gr.Dropdown(
                        choices=["All", "Compliant", "Partial", "Non-Compliant"],
                        value="All",
                        show_label=False,
                        container=False,
                        scale=1,
                        interactive=True,
                        elem_classes=["dash-filter"],
                    )
                    t3_filter_priority = gr.Dropdown(
                        choices=["All", "Critical", "High", "Medium", "Low"],
                        value="All",
                        show_label=False,
                        container=False,
                        scale=1,
                        interactive=True,
                        elem_classes=["dash-filter"],
                    )
                    t3_filter_conf = gr.Dropdown(
                        choices=["All", "High", "Medium", "Low"],
                        value="All",
                        show_label=False,
                        container=False,
                        scale=1,
                        interactive=True,
                        elem_classes=["dash-filter"],
                    )
                    t3_filter_model = gr.Dropdown(
                        choices=["All Models"],
                        value="All Models",
                        show_label=False,
                        container=False,
                        scale=1,
                        interactive=True,
                        elem_classes=["dash-filter"],
                    )
                    t3_sort = gr.Dropdown(
                        choices=["Clause", "Priority", "Status", "Confidence", "Timeline"],
                        value="Clause",
                        show_label=False,
                        container=False,
                        scale=1,
                        interactive=True,
                        elem_classes=["dash-filter"],
                    )
                    t3_refresh_btn = gr.Button(
                        "Refresh",
                        scale=0,
                        size="sm",
                        min_width=72,
                        elem_classes=["dash-filter"],
                    )

                # ── The actual findings table ─────────────────────────────────
                t3_dashboard = gr.HTML(
                    value=(
                        f"<p style='color:{TEXT_DIM};text-align:center;padding:60px;font-size:14px'>"
                        "No findings yet. Run an audit first.</p>"
                    ),
                    label="",
                    elem_id="findings-table",
                )

                # ── Wire filters → table ──────────────────────────────────────
                filter_inputs_t3 = [
                    state,
                    t3_filter_model, t3_filter_status,
                    t3_filter_priority, t3_filter_conf,
                    t3_sort,
                ]

                for ctrl in [t3_filter_model, t3_filter_status,
                             t3_filter_priority, t3_filter_conf, t3_sort]:
                    ctrl.change(
                        fn=apply_dashboard_filters,
                        inputs=filter_inputs_t3,
                        outputs=[t3_dashboard],
                    )

                t3_refresh_btn.click(
                    fn=apply_dashboard_filters,
                    inputs=filter_inputs_t3,
                    outputs=[t3_dashboard],
                )

                # ── After run_audit completes, push results into Tab 3 ────────
                # run_btn writes to dashboard_out (hidden State-like HTML),
                # then .then() re-renders into t3_dashboard and refreshes
                # the model dropdown with actual model names.
                def _push_to_tab3(s):
                    """Re-render dashboard into Tab 3 after a fresh audit run."""
                    return apply_dashboard_filters(
                        s, "All Models", "All", "All", "All", "Clause"
                    )

                def _update_model_dropdown(s):
                    findings = s.get("findings", [])
                    models   = sorted({
                        f.get("_source_model","Unknown")
                        for f in findings if f.get("_source_model")
                    })
                    return gr.Dropdown(choices=["All Models"] + models, value="All Models")

                # These .then() chains fire after run_btn.click completes
                run_btn.click(
                    fn=handle_run_audit,
                    inputs=[
                        query_input, clause_input, model_select,
                        export_checkbox, audit_mode_radio, iso_source_radio,
                        state, chat_session,
                    ],
                    outputs=[gauge_out, summary_out, dashboard_out, state, chat_session],
                ).then(
                    fn=_push_to_tab3,
                    inputs=[state],
                    outputs=[t3_dashboard],
                ).then(
                    fn=_update_model_dropdown,
                    inputs=[state],
                    outputs=[t3_filter_model],
                )

            # ── Tab 4: Human Review ───────────────────────────────────────────
            with gr.TabItem("Review"):
                gr.Markdown("### Review individual findings")
                gr.Markdown(
                    "Enter a finding number (1-indexed) and mark it "
                    "as Approved, Flagged, or Rejected."
                )

                with gr.Row():
                    finding_idx = gr.Number(
                        label="Finding Number (1-indexed)",
                        value=1,
                        minimum=1,
                        precision=0,
                    )
                    review_action = gr.Radio(
                        choices=["Approved", "Flagged", "Rejected"],
                        label="Decision",
                        value="Approved",
                    )

                review_comment = gr.Textbox(
                    label="Reviewer Comment (optional)",
                    placeholder="Add notes here...",
                    lines=2,
                )
                review_btn    = gr.Button("Submit Review", variant="primary")
                review_status = gr.Textbox(label="Review Status", interactive=False)

                def _review(idx, action, comment, s):
                    msg, updated = handle_review_action(int(idx) - 1, action, comment, s)
                    return msg, updated

                review_btn.click(
                    fn=_review,
                    inputs=[finding_idx, review_action, review_comment, state],
                    outputs=[review_status, state],
                )

            # ── Tab 5: Export & History ───────────────────────────────────────
            with gr.TabItem("Reports"):
                gr.Markdown("### Download reports and reload past audits")

                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Current Run Reports")
                        export_btn    = gr.Button("Show Report Paths")
                        export_status = gr.Markdown()

                        export_btn.click(
                            fn=handle_export,
                            inputs=[state],
                            outputs=[export_status],
                        )

                    with gr.Column():
                        gr.Markdown("#### Reload Past Audit")
                        history_dropdown = gr.Dropdown(
                            choices=load_history(),
                            label="Select a past audit",
                            interactive=True,
                        )
                        refresh_history_btn = gr.Button("Refresh List")
                        load_history_btn    = gr.Button("Load Selected Audit", variant="primary")

                        hist_gauge     = gr.HTML(render_score_gauge(0))
                        hist_summary   = gr.HTML()
                        hist_dashboard = gr.HTML()

                        refresh_history_btn.click(
                            fn=lambda: gr.update(choices=load_history()),
                            outputs=[history_dropdown],
                        )

                        load_history_btn.click(
                            fn=load_history_entry,
                            inputs=[history_dropdown],
                            outputs=[hist_gauge, hist_summary, hist_dashboard],
                        )

        # ── Floating AI Assistant panel ───────────────────────────────────────
        # Lives outside gr.Tabs() entirely so it's reachable from any tab.
        # Hidden by default (CSS display:none); the floating toggle button
        # below flips the 'aiq-open' class via pure front-end JS — no
        # server round-trip needed just to open/close the widget.
        with gr.Column(elem_id="aiq-chat-panel"):

            with gr.Row(elem_id="aiq-chat-header"):
                gr.HTML(f"""
                <div>
                  <div style="font-size:14px;font-weight:700;color:{TEXT}">AuditLens Assistant</div>
                  <div style="font-size:11px;color:{TEXT_DIM}">Ask about findings, gaps, scores</div>
                </div>
                """)
                chat_close_btn = gr.Button("✕", elem_id="aiq-chat-close-btn", size="sm")

            chat_status_bar = gr.HTML(value='<div class="status-bar">Initialising...</div>', label="")

            sync_btn = gr.Button("Sync with Current Audit", variant="secondary", size="sm")

            chatbot = gr.Chatbot(
                value=[
                    {
                        "role": "assistant",
                        "content": (
                            "Hello! I'm your AuditLens assistant.\n\n"
                            "I can answer questions about your current audit findings, "
                            "compliance score, clause gaps, recommended remediation steps, "
                            "and confidence levels — or compare two past audit reports.\n\n"
                            "Run an audit, or load a past report below, then ask away."
                        ),
                    }
                ],
                label="",
                height=340,
                elem_id="auditlens-chatbot",
            )

            gr.HTML(_make_suggested_questions_html())

            with gr.Row():
                chat_input = gr.Textbox(
                    placeholder="Ask about findings, gaps, recommendations, scores...",
                    lines=2,
                    show_label=False,
                    container=False,
                    scale=5,
                    elem_id="chat-input",
                )
                send_btn = gr.Button("Send", variant="primary", scale=1, min_width=70)

            clear_btn = gr.Button("Clear conversation", variant="stop", size="sm")

            with gr.Accordion("Load Past Report", open=False):
                gr.Markdown(
                    "Load one report to ask questions about it. "
                    "Load two reports to compare them side-by-side."
                )
                chat_report_dropdown = gr.Dropdown(
                    choices=list_history_files(),
                    label="Select report",
                    interactive=True,
                )
                refresh_chat_history_btn = gr.Button("Refresh list", size="sm")
                load_report_btn = gr.Button("Load into Chat", variant="primary")
                load_report_status = gr.Textbox(
                    label="Load Status",
                    interactive=False,
                    lines=1,
                )

        # Floating toggle button — always visible, fixed to the viewport.
        # A real gr.Button (not raw HTML) so the click is captured by
        # Gradio's own framework-level event binding — see the long comment
        # above CHAT_TOGGLE_JS for why this replaced the earlier <div> hack.
        chat_toggle_btn = gr.Button("💬", elem_id="aiq-chat-toggle-btn")

        # ── Event wiring ──────────────────────────────────────────────────────

        # Open/close the floating panel — fn=None means NO server round-trip,
        # the whole interaction is handled by the JS snippet client-side.
        chat_toggle_btn.click(fn=None, inputs=None, outputs=None, js=CHAT_TOGGLE_JS)
        chat_close_btn.click(fn=None, inputs=None, outputs=None, js=CHAT_CLOSE_JS)

        # Register the suggested-question chip listener once the page has
        # actually mounted (a normal Gradio .load() event, not the
        # Blocks-constructor-level js= that turned out not to fire reliably).
        app.load(fn=None, inputs=None, outputs=None, js=SUGGESTED_QUESTION_DELEGATION_JS)

        # Sync current audit into chat on button click
        sync_btn.click(
            fn=handle_sync_chat_from_audit,
            inputs=[state, chat_session, chatbot],
            outputs=[chatbot, chat_status_bar, chat_session],
        )

        # Send message on button
        send_btn.click(
            fn=handle_chat_message,
            inputs=[chat_input, chatbot, chat_session],
            outputs=[chatbot, chat_input, chat_session],
            queue=True,
        )

        # Send message on Enter key
        chat_input.submit(
            fn=handle_chat_message,
            inputs=[chat_input, chatbot, chat_session],
            outputs=[chatbot, chat_input, chat_session],
            queue=True,
        )

        # Clear conversation
        clear_btn.click(
            fn=handle_clear_chat,
            inputs=[chat_session],
            outputs=[chatbot, chat_status_bar, chat_session],
        )

        # Refresh history file list
        refresh_chat_history_btn.click(
            fn=lambda: gr.update(choices=list_history_files()),
            outputs=[chat_report_dropdown],
        )

        # Load a report into chat session
        load_report_btn.click(
            fn=handle_load_report_for_chat,
            inputs=[chat_report_dropdown, chatbot, chat_session],
            outputs=[
                load_report_status,
                chatbot,
                chat_status_bar,
                chat_session,
            ],
        )

        # Auto-update status bar when app loads
        app.load(
            fn=get_session_status,
            inputs=[chat_session],
            outputs=[chat_status_bar],
        )

    return app


# ── Entry point ────────────────────────────────────────────────────────────────

def launch():
    """Launch the AuditLens Gradio UI."""
    app = build_ui()
    app.launch(
        server_port=GRADIO_PORT,
        server_name="0.0.0.0",
        share=False,
        show_error=True,
        theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate"),
    )


if __name__ == "__main__":
    launch()